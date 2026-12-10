"""Core11 DINOv3 CT-RATE evaluation with exact Organct volume pooling.

Work is sharded by study, never by organ.  Every rank reads each assigned H5
volume once and evaluates all eleven conditioned views before moving on.  The
output is one resumable HDF5 feature shard per rank and split.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import random
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from dinov3.configs import DinoV3SetupArgs
from dinov3.configs.config import get_cfg_from_args
from dinov3.data.organ_concepts import ORGANCT_V1_CONCEPTS
from dinov3.models import build_model_from_cfg
from dinov3.train.organct_ssl_meta_arch import MaskDecoder, OrganConditioner

from .ctrate_h5_downstream import (
    DEFAULT_EPOCHS,
    MultiTaskClassifier,
    _checkpoint_identity,
    classification_metrics,
    load_h5_examples,
    render_hu_frames,
    sample_slice_indices,
)
from .heads import CT_RATE_MATCHED_ORGANS, ORGAN_LABELS, ORGAN_ORDER


logger = logging.getLogger("organct.core11_h5_downstream")
POOLING_METHOD = "mask_patch_area_weighted_all_slices"
SHARD_FORMAT = "organct-core11-weighted-all-slices-h5-v1"

# Training calls the merged concept "lungs"; the released v1 API calls it
# "lung".  Keep the public order so existing disease routing remains exact.
CONCEPT_TO_PUBLIC = {"lungs": "lung"}
CORE11_ORGAN_NAMES = tuple(
    CONCEPT_TO_PUBLIC.get(concept.name, concept.name)
    for concept in ORGANCT_V1_CONCEPTS
)
if CORE11_ORGAN_NAMES != ORGAN_ORDER:
    raise RuntimeError(
        f"core11/public organ orders differ: {CORE11_ORGAN_NAMES} != {ORGAN_ORDER}"
    )


def _distributed_context() -> tuple[int, int, int, bool]:
    """Initialize extraction ranks with a timeout suitable for multi-day work."""

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    initialized_here = False
    if world_size > 1 and not dist.is_initialized():
        # Only barrier() is used. OL_DIST_BACKEND=gloo avoids NCCL's NVML init (needed while the lung
        # driver userspace/kernel versions mismatch, 2026-10-10); default stays nccl.
        dist.init_process_group(os.environ.get("OL_DIST_BACKEND", "nccl"), timeout=timedelta(hours=24))
        initialized_here = True
    return rank, world_size, local_rank, initialized_here


def pool_patch_tokens(
    patch_tokens: torch.Tensor,
    mask_logits: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the exact additive numerator/denominator used by Organct v1."""

    if patch_tokens.ndim != 3:
        raise ValueError("patch_tokens must be [slices, patches, dim]")
    if mask_logits.ndim != 4 or mask_logits.shape[1] != 1:
        raise ValueError("mask_logits must be [slices, 1, height, width]")
    slices, patches, _ = patch_tokens.shape
    if mask_logits.shape[0] != slices:
        raise ValueError("patch token and mask-logit batch sizes differ")
    patch_side = math.isqrt(patches)
    if patch_side * patch_side != patches:
        raise ValueError(f"patch count {patches} is not a square grid")
    weights = F.adaptive_avg_pool2d(
        torch.sigmoid(mask_logits.float()), (patch_side, patch_side)
    ).reshape(slices, patches)
    numerator = (patch_tokens.float() * weights.unsqueeze(-1)).sum((0, 1))
    denominator = weights.sum().clamp_min(eps)
    return numerator, denominator


def _autocast(device: torch.device, amp: str):
    if device.type != "cuda" or amp == "none":
        return nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def build_core11_eval_model(
    config_path: Path,
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.ModuleDict, dict[str, Any]]:
    """Load the consolidated EMA backbone, conditioner, and mask decoder."""

    cfg = get_cfg_from_args(
        DinoV3SetupArgs(config_file=str(config_path), output_dir=None),
        strict=False,
    )
    num_organs = int(cfg.organct.num_organs)
    if num_organs != len(CORE11_ORGAN_NAMES):
        raise ValueError(
            f"config has {num_organs} organs, expected {len(CORE11_ORGAN_NAMES)}"
        )
    backbone, embed_dim = build_model_from_cfg(cfg, only_teacher=True)
    backbone.to_empty(device=device)
    conditioner = OrganConditioner(
        num_organs,
        embed_dim,
        alpha_init=float(cfg.organct.get("conditioner_alpha_init", 0.13)),
    ).to(device)
    decoder = MaskDecoder(embed_dim).to(device)
    model = nn.ModuleDict(
        {
            "backbone": backbone,
            "organ_conditioner": conditioner,
            "mask_decoder": decoder,
        }
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or "teacher" not in checkpoint:
        raise ValueError(f"not a consolidated teacher checkpoint: {checkpoint_path}")
    message = model.load_state_dict(checkpoint["teacher"], strict=False)
    unexpected = [
        key
        for key in message.unexpected_keys
        if not key.startswith(("dino_head.", "ibot_head."))
    ]
    if message.missing_keys or unexpected:
        raise ValueError(
            "checkpoint/model mismatch: "
            f"missing={message.missing_keys[:12]}, unexpected={unexpected[:12]}"
        )
    model.eval().requires_grad_(False)
    info = {
        "iteration": int(checkpoint.get("iteration", -1)),
        "checkpoint_label": str(checkpoint.get("checkpoint_label", "")),
        "feature_dim": int(embed_dim),
        "conditioner_alpha": float(conditioner.alpha.detach().cpu()),
        "ignored_checkpoint_keys": list(message.unexpected_keys),
    }
    del checkpoint
    return model, info


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _create_or_validate_shard(
    path: Path,
    *,
    examples: Sequence,
    diseases: Sequence[str],
    contract: Mapping[str, Any],
    rank: int,
    world_size: int,
    feature_dim: int,
    frames_per_volume: int,
    join_stats: Mapping[str, int],
) -> h5py.File:
    path.parent.mkdir(parents=True, exist_ok=True)
    expected_ids = [example.study_id for example in examples]
    if path.exists():
        handle = h5py.File(path, "r+")
        checks = {
            "format": SHARD_FORMAT,
            "contract_json": _json(contract),
            "disease_names_json": _json(list(diseases)),
            "organ_names_json": _json(list(CORE11_ORGAN_NAMES)),
            "rank": rank,
            "world_size": world_size,
        }
        actual = {key: handle.attrs.get(key) for key in checks}
        if any(actual[key] != value for key, value in checks.items()):
            handle.close()
            raise ValueError(f"resume contract mismatch in {path}: {actual}")
        stored_ids = handle["study_ids"].asstr()[()].tolist()
        if stored_ids != expected_ids:
            handle.close()
            raise ValueError(f"resume study assignment differs in {path}")
        return handle

    handle = h5py.File(path, "w")
    count = len(examples)
    handle.attrs.update(
        {
            "format": SHARD_FORMAT,
            "contract_json": _json(contract),
            "disease_names_json": _json(list(diseases)),
            "organ_names_json": _json(list(CORE11_ORGAN_NAMES)),
            "join_stats_json": _json(dict(join_stats)),
            "rank": rank,
            "world_size": world_size,
            "status": "in_progress",
        }
    )
    string_dtype = h5py.string_dtype(encoding="utf-8")
    handle.create_dataset("study_ids", data=expected_ids, dtype=string_dtype)
    handle.create_dataset(
        "volume_names",
        data=[example.volume_name for example in examples],
        dtype=string_dtype,
    )
    handle.create_dataset(
        "source_h5_paths",
        data=[example.h5_path for example in examples],
        dtype=string_dtype,
    )
    handle.create_dataset(
        "labels",
        data=np.asarray([example.labels for example in examples], dtype=np.float32),
        dtype=np.float32,
    )
    handle.create_dataset(
        "features",
        shape=(count, len(CORE11_ORGAN_NAMES), feature_dim),
        dtype=np.float32,
        chunks=(1, len(CORE11_ORGAN_NAMES), feature_dim),
    )
    handle.create_dataset(
        "soft_mask_mass",
        shape=(count, len(CORE11_ORGAN_NAMES)),
        dtype=np.float32,
    )
    handle.create_dataset(
        "mean_soft_mask_area",
        shape=(count, len(CORE11_ORGAN_NAMES)),
        dtype=np.float32,
    )
    handle.create_dataset(
        "slice_indices",
        shape=(count, frames_per_volume),
        dtype=np.int32,
    )
    handle.create_dataset("completed", shape=(count,), dtype=np.uint8)
    handle.flush()
    return handle


def _read_axial_frames(example, frames_per_volume: int) -> tuple[torch.Tensor, np.ndarray]:
    start, stop = example.occupied_ranges["axial"]
    indices = sample_slice_indices(start, stop, frames_per_volume)
    with h5py.File(example.h5_path, "r", swmr=True) as source:
        if "hu_axial" not in source:
            raise KeyError(f"{example.h5_path}: missing hu_axial")
        dataset = source["hu_axial"]
        if dataset.ndim != 3 or dataset.dtype != np.int16:
            raise ValueError(f"{example.h5_path}: hu_axial must be 3-D int16")
        unique, inverse = np.unique(indices, return_inverse=True)
        hu = np.asarray(dataset[unique, :, :])[inverse]
    return torch.from_numpy(np.ascontiguousarray(hu)), indices


@torch.inference_mode()
def embed_core11_studies(
    model: nn.ModuleDict,
    hu: torch.Tensor,
    *,
    device: torch.device,
    input_size: int,
    input_mode: str,
    frame_batch_size: int,
    amp: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Embed multiple volumes and preserve a separate pooling sum per study."""

    if frame_batch_size <= 0:
        raise ValueError("frame_batch_size must be positive")
    if hu.ndim != 4 or hu.shape[0] <= 0 or hu.shape[1] <= 0:
        raise ValueError("hu must be [studies, slices, height, width]")
    num_studies, slices_per_study = hu.shape[:2]
    flat_hu = hu.flatten(0, 1)
    study_ids = torch.arange(num_studies, device=device).repeat_interleave(
        slices_per_study
    )
    feature_dim = int(model["backbone"].embed_dim)
    numerators = torch.zeros(
        num_studies,
        len(CORE11_ORGAN_NAMES),
        feature_dim,
        device=device,
        dtype=torch.float32,
    )
    denominators = torch.zeros(
        num_studies,
        len(CORE11_ORGAN_NAMES),
        device=device,
        dtype=torch.float32,
    )
    patches_per_slice: int | None = None
    for start in range(0, len(flat_hu), frame_batch_size):
        stop = min(start + frame_batch_size, len(flat_hu))
        selected = flat_hu[start:stop].to(device, non_blocking=True)
        selected_studies = study_ids[start:stop]
        images = render_hu_frames(
            selected, input_size=input_size, input_mode=input_mode
        )
        for organ_id in range(len(CORE11_ORGAN_NAMES)):
            organ_ids = torch.full(
                (len(images),), organ_id, dtype=torch.long, device=device
            )
            with _autocast(device, amp):
                offsets = model["organ_conditioner"](organ_ids)
                output = model["backbone"].forward_features(
                    images, organ_offsets=offsets
                )
                patch_tokens = output["x_norm_patchtokens"]
                mask_logits = model["mask_decoder"](patch_tokens)
            patches_per_slice = int(patch_tokens.shape[1])
            patch_side = math.isqrt(patches_per_slice)
            weights = F.adaptive_avg_pool2d(
                torch.sigmoid(mask_logits.float()),
                (patch_side, patch_side),
            ).reshape(len(images), patches_per_slice)
            frame_numerators = (
                patch_tokens.float() * weights.unsqueeze(-1)
            ).sum(dim=1)
            frame_denominators = weights.sum(dim=1)
            numerators[:, organ_id].index_add_(
                0, selected_studies, frame_numerators
            )
            denominators[:, organ_id].index_add_(
                0, selected_studies, frame_denominators
            )
    if patches_per_slice is None:
        raise ValueError("cannot embed an empty frame tensor")
    if not torch.isfinite(numerators).all() or not torch.isfinite(denominators).all():
        raise FloatingPointError("non-finite weighted pooling accumulator")
    embeddings = numerators / denominators.clamp_min(1e-6).unsqueeze(-1)
    mean_areas = denominators / float(slices_per_study * patches_per_slice)
    return embeddings.cpu(), denominators.cpu(), mean_areas.cpu()


def embed_core11_frames(
    model: nn.ModuleDict,
    hu: torch.Tensor,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward-compatible one-study wrapper."""

    embeddings, masses, areas = embed_core11_studies(
        model, hu.unsqueeze(0), **kwargs
    )
    return embeddings[0], masses[0], areas[0]


def _embed_with_oom_backoff(
    model: nn.ModuleDict,
    hu: torch.Tensor,
    *,
    requested_batch_size: int,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    batch_size = min(requested_batch_size, int(hu.shape[0] * hu.shape[1]))
    while True:
        try:
            result = embed_core11_studies(
                model, hu, frame_batch_size=batch_size, **kwargs
            )
            return (*result, batch_size)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size = max(1, batch_size // 2)
            logger.warning(
                "CUDA OOM; retrying current study group with frame_batch_size=%d",
                batch_size,
            )
            torch.cuda.empty_cache()


def extract_core11_embeddings(
    *,
    config_path: Path,
    checkpoint_path: Path,
    checkpoint_iteration: int,
    h5_root: Path,
    train_manifest: Path,
    test_manifest: Path,
    train_label_csv: Path,
    test_label_csv: Path,
    output_dir: Path,
    frames_per_volume: int = 64,
    input_size: int = 512,
    input_mode: str = "grayscale",
    frame_batch_size: int = 256,
    study_batch_size: int = 8,
    amp: str = "bf16",
    max_cases_per_split: int | None = None,
) -> dict[str, Any]:
    """Distributed, resumable, study-sharded core11 embedding extraction."""

    if frames_per_volume <= 0:
        raise ValueError("frames_per_volume must be positive")
    if study_batch_size <= 0:
        raise ValueError("study_batch_size must be positive")
    if amp not in {"none", "bf16", "fp16"}:
        raise ValueError("amp must be none, bf16, or fp16")
    rank, world_size, local_rank, initialized_here = _distributed_context()
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
    elif amp != "none":
        amp = "none"
    torch.set_float32_matmul_precision("high")
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model, load_info = build_core11_eval_model(config_path, checkpoint_path, device)
    if load_info["iteration"] not in {-1, int(checkpoint_iteration)}:
        raise ValueError(
            f"checkpoint records iteration {load_info['iteration']}, requested {checkpoint_iteration}"
        )
    contract = {
        "format": SHARD_FORMAT,
        "pooling": POOLING_METHOD,
        "checkpoint_iteration": int(checkpoint_iteration),
        "checkpoint": _checkpoint_identity(checkpoint_path),
        "config_path": str(config_path.expanduser().resolve()),
        "input_size": int(input_size),
        "input_mode": input_mode,
        "planes": ["axial"],
        "frames_per_volume": int(frames_per_volume),
        "slice_range": "manifest_occupied_axial",
        "slice_sampling": "round_linspace_endpoints",
        "mask_weighting": "sigmoid_then_adaptive_avg_pool_to_patch_grid",
        "normalization": "imagenet",
    }
    result: dict[str, Any] = {"rank": rank, "world_size": world_size}
    for split, manifest, labels in (
        ("train", train_manifest, train_label_csv),
        ("test", test_manifest, test_label_csv),
    ):
        diseases, examples, join_stats = load_h5_examples(
            manifest_csv=manifest,
            label_csv=labels,
            h5_root=h5_root,
            planes=("axial",),
        )
        if max_cases_per_split is not None:
            examples = examples[: int(max_cases_per_split)]
        local_examples = examples[rank::world_size]
        shard_path = output_dir / f"{split}_rank{rank:02d}.h5"
        with _create_or_validate_shard(
            shard_path,
            examples=local_examples,
            diseases=diseases,
            contract=contract,
            rank=rank,
            world_size=world_size,
            feature_dim=int(load_info["feature_dim"]),
            frames_per_volume=frames_per_volume,
            join_stats=join_stats,
        ) as shard:
            completed = shard["completed"]
            effective_sizes: list[int] = []
            pending = [
                index
                for index in range(len(local_examples))
                if int(completed[index]) == 0
            ]
            for group_start in range(0, len(pending), study_batch_size):
                group_indices = pending[group_start : group_start + study_batch_size]
                group_examples = [local_examples[index] for index in group_indices]
                frame_rows = []
                slice_rows = []
                for example in group_examples:
                    hu, indices = _read_axial_frames(example, frames_per_volume)
                    frame_rows.append(hu)
                    slice_rows.append(indices)
                group_hu = torch.stack(frame_rows)
                embeddings, masses, areas, effective_size = _embed_with_oom_backoff(
                    model,
                    group_hu,
                    requested_batch_size=frame_batch_size,
                    device=device,
                    input_size=input_size,
                    input_mode=input_mode,
                    amp=amp,
                )
                for row, local_index in enumerate(group_indices):
                    shard["features"][local_index] = embeddings[row].numpy()
                    shard["soft_mask_mass"][local_index] = masses[row].numpy()
                    shard["mean_soft_mask_area"][local_index] = areas[row].numpy()
                    shard["slice_indices"][local_index] = slice_rows[row].astype(
                        np.int32
                    )
                shard.flush()
                completed[group_indices] = 1
                shard.flush()
                effective_sizes.append(effective_size)
                done = int(np.asarray(completed).sum())
                if (
                    done <= study_batch_size
                    or done % 40 < study_batch_size
                    or done == len(local_examples)
                ):
                    logger.info(
                        "%s rank=%d progress=%d/%d studies=%s..%s study_bs=%d frame_bs=%d",
                        split,
                        rank,
                        done,
                        len(local_examples),
                        group_examples[0].study_id,
                        group_examples[-1].study_id,
                        len(group_examples),
                        effective_size,
                    )
            if int(np.asarray(completed).sum()) == len(local_examples):
                shard.attrs["status"] = "complete"
                if effective_sizes:
                    shard.attrs["last_effective_frame_batch_size"] = effective_sizes[-1]
                shard.flush()
        result[split] = {"local_examples": len(local_examples), "shard": str(shard_path)}
        if dist.is_initialized():
            dist.barrier()

    if rank == 0:
        manifest_payload = {
            "contract": contract,
            "world_size": world_size,
            "organ_names": list(CORE11_ORGAN_NAMES),
            "shards": {
                split: [
                    str(output_dir / f"{split}_rank{shard_rank:02d}.h5")
                    for shard_rank in range(world_size)
                ]
                for split in ("train", "test")
            },
        }
        for paths in manifest_payload["shards"].values():
            for value in paths:
                with h5py.File(value, "r") as handle:
                    if handle.attrs.get("status") != "complete" or not np.all(handle["completed"][()] == 1):
                        raise RuntimeError(f"incomplete feature shard: {value}")
        temporary = output_dir / "embedding_manifest.json.tmp"
        temporary.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output_dir / "embedding_manifest.json")
    if dist.is_initialized():
        dist.barrier()
    if initialized_here:
        dist.destroy_process_group()
    return result


def load_core11_split(
    embedding_dir: Path, split: str
) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str], dict[str, Any]]:
    manifest = json.loads(
        (embedding_dir / "embedding_manifest.json").read_text(encoding="utf-8")
    )
    rows: list[tuple[str, np.ndarray, np.ndarray]] = []
    diseases: list[str] | None = None
    contract: dict[str, Any] | None = None
    organ_names = list(manifest["organ_names"])
    for shard_path in manifest["shards"][split]:
        with h5py.File(shard_path, "r") as handle:
            if handle.attrs.get("status") != "complete" or not np.all(handle["completed"][()] == 1):
                raise ValueError(f"incomplete feature shard: {shard_path}")
            shard_diseases = json.loads(handle.attrs["disease_names_json"])
            shard_contract = json.loads(handle.attrs["contract_json"])
            diseases = shard_diseases if diseases is None else diseases
            contract = shard_contract if contract is None else contract
            if diseases != shard_diseases or contract != shard_contract:
                raise ValueError("feature shard contracts or disease orders differ")
            ids = handle["study_ids"].asstr()[()].tolist()
            features = handle["features"][()]
            labels = handle["labels"][()]
            rows.extend(zip(ids, features, labels, strict=True))
    rows.sort(key=lambda row: row[0])
    ids = [row[0] for row in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"empty or duplicate {split} study IDs")
    return (
        torch.from_numpy(np.stack([row[1] for row in rows])).float(),
        torch.from_numpy(np.stack([row[2] for row in rows])).float(),
        ids,
        diseases or [],
        {**(contract or {}), "organ_names": organ_names},
    )


def _train_one_organ(
    *,
    organ: str,
    organ_id: int,
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    diseases: Sequence[str],
    output_root: Path,
    checkpoint_iteration: int,
    embedding_contract: Mapping[str, Any],
    device: torch.device,
    batch_size: int,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(train_features[:, organ_id], train_labels),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    test_loader = DataLoader(
        TensorDataset(test_features[:, organ_id], test_labels),
        batch_size=max(batch_size, 256),
        shuffle=False,
    )
    classifier = MultiTaskClassifier(
        int(train_features.shape[-1]), hidden_dim, dropout, diseases
    ).to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = DEFAULT_EPOCHS * len(train_loader)
    warmup_steps = len(train_loader)

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    history = []
    for epoch in range(DEFAULT_EPOCHS):
        classifier.train()
        loss_sum = 0.0
        count = 0
        for features, labels in train_loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(classifier(features), labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.detach()) * len(features)
            count += len(features)
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / count, "lr": optimizer.param_groups[0]["lr"]})

    classifier.eval()
    probabilities = []
    labels_all = []
    with torch.inference_mode():
        for features, labels in test_loader:
            probabilities.append(torch.sigmoid(classifier(features.to(device))).float().cpu().numpy())
            labels_all.append(labels.numpy())
    probability_array = np.concatenate(probabilities)
    label_array = np.concatenate(labels_all).astype(np.int64)
    rows, summary = classification_metrics(
        labels=label_array,
        probabilities=probability_array,
        disease_names=diseases,
        threshold=0.5,
    )
    for row in rows:
        row["organ"] = organ
    organ_dir = output_root / f"head_{organ}"
    organ_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = ["organ", *[key for key in rows[0] if key != "organ"]]
    with (organ_dir / "test_metrics_by_disease.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "stage": "core11_fixed_5_epoch_no_validation_selection",
        "organ_name": organ,
        "organ_label": ORGAN_LABELS[organ],
        "feature_dim": int(train_features.shape[-1]),
        "disease_names": list(diseases),
        "pooling": POOLING_METHOD,
        "frames_per_volume": 64,
        "checkpoint_iteration": int(checkpoint_iteration),
        "embedding_contract": dict(embedding_contract),
        "epochs": DEFAULT_EPOCHS,
        "warmup_epochs": 1,
        "test_evaluations": 1,
        "selection_policy": "none",
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "seed": seed,
    }
    args = {
        "classifier_hidden_dim": hidden_dim,
        "dropout": dropout,
        "batch_size": batch_size,
        "epochs": DEFAULT_EPOCHS,
        "warmup_epochs": 1,
        "lr": lr,
        "weight_decay": weight_decay,
        "seed": seed,
    }
    torch.save(
        {
            "classifier": classifier.cpu().state_dict(),
            "args": args,
            "metadata": metadata,
            "summary": summary,
            "history": history,
            "valid_rows": rows,
        },
        organ_dir / "multitask_classifier.pt",
    )
    (organ_dir / "summary.json").write_text(
        json.dumps({"metadata": metadata, "summary": summary, "history": history}, indent=2) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(
        organ_dir / "test_predictions.npz",
        probabilities=probability_array,
        labels=label_array,
    )
    return rows, summary


def train_core11_heads(
    *,
    embedding_dir: Path,
    output_dir: Path,
    checkpoint_iteration: int,
    checkpoint_path: Path | None = None,
    batch_size: int = 16,
    hidden_dim: int = 512,
    dropout: float = 0.0,
    lr: float = 2e-3,
    weight_decay: float = 0.05,
    seed: int = 17,
    device: str = "auto",
) -> dict[str, Any]:
    """Train all 11 v1-style multitask heads for exactly five epochs each."""

    torch_device = torch.device(
        "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    )
    train_features, train_labels, train_ids, diseases, contract = load_core11_split(embedding_dir, "train")
    test_features, test_labels, test_ids, test_diseases, test_contract = load_core11_split(embedding_dir, "test")
    if diseases != test_diseases or contract != test_contract:
        raise ValueError("train/test feature contracts differ")
    if tuple(contract["organ_names"]) != CORE11_ORGAN_NAMES:
        raise ValueError("feature organ order differs from core11 public order")
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    for organ_id, organ in enumerate(CORE11_ORGAN_NAMES):
        logger.info("training fixed five-epoch head for organ=%s", organ)
        rows, _ = _train_one_organ(
            organ=organ,
            organ_id=organ_id,
            train_features=train_features,
            train_labels=train_labels,
            test_features=test_features,
            test_labels=test_labels,
            diseases=diseases,
            output_root=output_dir,
            checkpoint_iteration=checkpoint_iteration,
            embedding_contract=contract,
            device=torch_device,
            batch_size=batch_size,
            hidden_dim=hidden_dim,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
        )
        all_rows.extend(rows)
    by_pair = {(row["organ"], row["disease"]): row for row in all_rows}
    matched_rows = [
        by_pair[(organ, disease)]
        for disease, organ in CT_RATE_MATCHED_ORGANS.items()
        if disease in diseases
    ]
    if len(matched_rows) != len(CT_RATE_MATCHED_ORGANS):
        missing = sorted(set(CT_RATE_MATCHED_ORGANS) - {row["disease"] for row in matched_rows})
        raise ValueError(f"label CSV lacks matched diseases: {missing}")
    macro_metrics = ("loss", "accuracy", "precision", "recall", "f1", "auroc", "auprc")
    summary = {
        f"macro_{metric}": float(np.nanmean([float(row[metric]) for row in matched_rows]))
        for metric in macro_metrics
    }
    summary.update(
        {
            "checkpoint_iteration": int(checkpoint_iteration),
            "matched_diseases": len(matched_rows),
            "excluded_unmapped_diseases": sorted(set(diseases) - set(CT_RATE_MATCHED_ORGANS)),
            "train_examples": len(train_ids),
            "test_examples": len(test_ids),
            "threshold": 0.5,
        }
    )
    for filename, rows in (("metrics_by_organ_disease.csv", all_rows), ("matched_metrics_by_disease.csv", matched_rows)):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    result = {
        "protocol": "11_organ_fixed_5_epoch_no_validation_selection",
        "summary": summary,
        "teacher_checkpoint": (
            str(checkpoint_path.expanduser().resolve())
            if checkpoint_path is not None
            else None
        ),
        "organ_head_directories": [
            str(output_dir / f"head_{organ}") for organ in CORE11_ORGAN_NAMES
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
