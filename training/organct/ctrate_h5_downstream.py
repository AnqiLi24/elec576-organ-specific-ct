"""Frozen-backbone CT-RATE evaluation from the Stage 1 tri-plane HDF5 cache.

The protocol intentionally has no validation-based model selection.  A
multitask MLP is trained for exactly five epochs on the official CT-RATE train
labels, then evaluated once on the official validation labels as the held-out
test set.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import h5py
import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset, TensorDataset

logger = logging.getLogger("organct.ctrate_h5_downstream")

PLANE_ORDER = ("axial", "coronal", "sagittal")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HU_WINDOWS = {
    "grayscale": ((-1000.0, 1000.0),),
    "lung_soft_wide": (
        (-1000.0, 400.0),
        (-160.0, 240.0),
        (-1000.0, 1500.0),
    ),
    "lung_soft_bone": (
        (-1000.0, 400.0),
        (-160.0, 240.0),
        (-500.0, 1500.0),
    ),
}
INPUT_MODES = tuple(HU_WINDOWS)
DEFAULT_HU_WINDOW = HU_WINDOWS["grayscale"][0]
DEFAULT_EPOCHS = 5


@dataclass(frozen=True)
class H5VolumeExample:
    study_id: str
    volume_name: str
    h5_path: str
    labels: tuple[int, ...]
    occupied_ranges: dict[str, tuple[int, int]]


def volume_stem(name: str) -> str:
    return Path(name).name.removesuffix(".nii.gz").removesuffix(".nii")


def _read_labels(
    label_csv: Path,
) -> tuple[list[str], dict[str, tuple[str, tuple[int, ...]]]]:
    with label_csv.expanduser().resolve().open(
        newline="", encoding="utf-8"
    ) as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or reader.fieldnames[0] != "VolumeName":
            raise ValueError("label CSV must start with VolumeName")
        diseases = list(reader.fieldnames[1:])
        rows: dict[str, tuple[str, tuple[int, ...]]] = {}
        for row in reader:
            volume_name = (row.get("VolumeName") or "").strip()
            if not volume_name:
                continue
            values = tuple((row.get(name) or "").strip() for name in diseases)
            if any(value not in {"0", "1", "0.0", "1.0"} for value in values):
                continue
            stem = volume_stem(volume_name)
            if stem in rows:
                raise ValueError(f"duplicate label volume {stem}")
            rows[stem] = (
                volume_name,
                tuple(int(float(value)) for value in values),
            )
    if not diseases or not rows:
        raise ValueError(f"no usable labels in {label_csv}")
    return diseases, rows


def load_h5_examples(
    *,
    manifest_csv: Path,
    label_csv: Path,
    h5_root: Path,
    planes: Sequence[str],
) -> tuple[list[str], list[H5VolumeExample], dict[str, int]]:
    """Join labels to the strict Stage 1 HDF5 manifest by study ID."""

    planes = normalize_planes(planes)
    diseases, labels = _read_labels(label_csv)
    examples: list[H5VolumeExample] = []
    seen: set[str] = set()
    with manifest_csv.expanduser().resolve().open(
        newline="", encoding="utf-8"
    ) as handle:
        reader = csv.DictReader(handle)
        required = {
            "study_id",
            "hu_path",
            *{f"{plane}_start" for plane in planes},
            *{f"{plane}_stop" for plane in planes},
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"manifest is missing columns {sorted(missing)}")
        for row in reader:
            study_id = (row.get("study_id") or "").strip()
            if not study_id or study_id in seen or study_id not in labels:
                continue
            h5_path = Path(row["hu_path"])
            if not h5_path.is_absolute():
                h5_path = h5_root.expanduser().resolve() / h5_path
            if not h5_path.is_file():
                raise FileNotFoundError(h5_path)
            occupied_ranges: dict[str, tuple[int, int]] = {}
            for plane in planes:
                start = int(row[f"{plane}_start"])
                stop = int(row[f"{plane}_stop"])
                if not 0 <= start < stop:
                    raise ValueError(
                        f"{study_id}: invalid {plane} range [{start}, {stop})"
                    )
                occupied_ranges[plane] = (start, stop)
            volume_name, targets = labels[study_id]
            examples.append(
                H5VolumeExample(
                    study_id=study_id,
                    volume_name=volume_name,
                    h5_path=str(h5_path),
                    labels=targets,
                    occupied_ranges=occupied_ranges,
                )
            )
            seen.add(study_id)
    examples.sort(key=lambda example: example.study_id)
    if not examples:
        raise ValueError("manifest/label join produced no examples")
    stats = {
        "label_rows": len(labels),
        "manifest_labeled_rows": len(examples),
        "strict_cache_exclusions": len(labels) - len(examples),
    }
    return diseases, examples, stats


def normalize_planes(planes: Sequence[str]) -> tuple[str, ...]:
    selected = tuple(dict.fromkeys(str(plane) for plane in planes))
    if not selected:
        raise ValueError("at least one plane is required")
    unknown = set(selected) - set(PLANE_ORDER)
    if unknown:
        raise ValueError(f"unknown planes {sorted(unknown)}")
    return selected


def allocate_frames(
    frames_per_volume: int,
    planes: Sequence[str],
) -> dict[str, int]:
    planes = normalize_planes(planes)
    if frames_per_volume < len(planes):
        raise ValueError("frames_per_volume must be at least the plane count")
    base, remainder = divmod(int(frames_per_volume), len(planes))
    return {
        plane: base + int(index < remainder)
        for index, plane in enumerate(planes)
    }


def sample_slice_indices(start: int, stop: int, count: int) -> np.ndarray:
    if not 0 <= start < stop or count <= 0:
        raise ValueError("invalid deterministic slice sampling request")
    if count == 1:
        return np.asarray([(start + stop - 1) // 2], dtype=np.int64)
    indices = np.rint(np.linspace(start, stop - 1, num=count)).astype(np.int64)
    return np.clip(indices, start, stop - 1)


class H5VolumeFrameDataset(Dataset):
    """Read deterministic raw-HU frames from slice-first tri-plane HDF5."""

    def __init__(
        self,
        examples: Sequence[H5VolumeExample],
        *,
        frames_per_volume: int = 64,
        planes: Sequence[str] = PLANE_ORDER,
    ) -> None:
        self.examples = list(examples)
        self.planes = normalize_planes(planes)
        self.frames_per_volume = int(frames_per_volume)
        self.allocation = allocate_frames(self.frames_per_volume, self.planes)

    def __len__(self) -> int:
        return len(self.examples)

    @staticmethod
    def _read_selected(dataset: h5py.Dataset, indices: np.ndarray) -> np.ndarray:
        unique, inverse = np.unique(indices, return_inverse=True)
        selected = np.asarray(dataset[unique, :, :])
        return selected[inverse]

    def __getitem__(self, index: int) -> dict[str, object]:
        example = self.examples[index]
        parts: list[np.ndarray] = []
        plane_ids: list[int] = []
        slice_indices: list[int] = []
        with h5py.File(example.h5_path, "r", swmr=True) as handle:
            for plane in self.planes:
                dataset_name = f"hu_{plane}"
                if dataset_name not in handle:
                    raise KeyError(f"{example.h5_path}: missing {dataset_name}")
                dataset = handle[dataset_name]
                if dataset.ndim != 3 or dataset.dtype != np.int16:
                    raise ValueError(
                        f"{example.h5_path}:{dataset_name} must be 3-D int16"
                    )
                start, stop = example.occupied_ranges[plane]
                if stop > dataset.shape[0]:
                    raise ValueError(
                        f"{example.study_id}: {plane} stop {stop} exceeds "
                        f"{dataset.shape[0]}"
                    )
                indices = sample_slice_indices(
                    start, stop, self.allocation[plane]
                )
                parts.append(self._read_selected(dataset, indices))
                plane_ids.extend([PLANE_ORDER.index(plane)] * len(indices))
                slice_indices.extend(indices.tolist())
        hu = np.concatenate(parts, axis=0)
        if hu.shape[0] != self.frames_per_volume:
            raise RuntimeError("frame allocation did not match requested total")
        return {
            "hu": torch.from_numpy(np.ascontiguousarray(hu)),
            "labels": torch.tensor(example.labels, dtype=torch.float32),
            "study_id": example.study_id,
            "volume_name": example.volume_name,
            "plane_ids": torch.tensor(plane_ids, dtype=torch.int64),
            "slice_indices": torch.tensor(slice_indices, dtype=torch.int64),
        }


def render_hu_frames(
    hu: torch.Tensor,
    *,
    input_size: int,
    input_mode: str = "grayscale",
    hu_window: tuple[float, float] | None = None,
) -> torch.Tensor:
    """Apply a deterministic Stage 1 HU-window input contract."""

    if hu.ndim != 3:
        raise ValueError(f"expected [frames,H,W] HU tensor, got {tuple(hu.shape)}")
    if input_size <= 0 or input_size % 16:
        raise ValueError("input_size must be a positive multiple of patch size 16")
    if hu_window is not None:
        if input_mode != "grayscale":
            raise ValueError("hu_window override is supported only for grayscale")
        windows = (tuple(float(value) for value in hu_window),)
    else:
        try:
            windows = HU_WINDOWS[input_mode]
        except KeyError as error:
            raise ValueError(f"unsupported input_mode {input_mode!r}") from error
    for low, high in windows:
        if not low < high:
            raise ValueError(f"invalid HU window {(low, high)}")
    image = hu.float()[:, None]
    lows = image.new_tensor([window[0] for window in windows])[None, :, None, None]
    highs = image.new_tensor([window[1] for window in windows])[None, :, None, None]
    image = ((image - lows) / (highs - lows)).clamp(0, 1)
    if len(windows) == 1:
        image = image.expand(-1, 3, -1, -1)
    if image.shape[-2:] != (input_size, input_size):
        image = F.interpolate(
            image,
            size=(input_size, input_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    mean = image.new_tensor(IMAGENET_MEAN)[None, :, None, None]
    std = image.new_tensor(IMAGENET_STD)[None, :, None, None]
    return (image - mean) / std


def _validate_backbone_state(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    output = {str(key): value for key, value in state.items()}
    required = {"cls_token", "storage_tokens", "patch_embed.proj.weight", "norm.weight"}
    missing = sorted(required - set(output))
    if missing:
        raise ValueError(f"backbone state is missing {missing}")
    blocks = {
        int(key.split(".")[1])
        for key in output
        if key.startswith("blocks.") and key.split(".")[1].isdigit()
    }
    if blocks != set(range(24)):
        raise ValueError(f"expected ViT-L blocks 0..23, got {sorted(blocks)}")
    return output


def load_backbone_state(path: Path) -> dict[str, torch.Tensor]:
    """Load HF safetensors or a compact/full consolidated EMA checkpoint."""

    path = path.expanduser().resolve()
    if path.suffix == ".safetensors":
        from dinov3.checkpointer.hf_dinov3 import (
            load_hf_dinov3_vit_safetensors,
        )

        return _validate_backbone_state(
            load_hf_dinov3_vit_safetensors(path)
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise TypeError("checkpoint must contain a mapping")
    state = payload.get("teacher", payload)
    if not isinstance(state, Mapping):
        raise TypeError("checkpoint teacher must be a state dictionary")
    prefixes = (
        "backbone.",
        "module.backbone.",
        "teacher.backbone.",
        "model_ema.backbone.",
    )
    output: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        matched = False
        for prefix in prefixes:
            if str(key).startswith(prefix):
                output[str(key)[len(prefix) :]] = value
                matched = True
                break
        if not matched and str(key) in {
            "cls_token",
            "storage_tokens",
            "mask_token",
            "norm.weight",
            "norm.bias",
        }:
            output[str(key)] = value
        elif not matched and (
            str(key).startswith("blocks.")
            or str(key).startswith("patch_embed.")
            or str(key).startswith("rope_embed.")
        ):
            output[str(key)] = value
    return _validate_backbone_state(output)


def export_ema_backbone_from_dcp(
    *,
    checkpoint_dir: Path,
    output: Path,
    iteration: int | None = None,
) -> dict[str, object]:
    """Selectively consolidate only the EMA backbone from a DCP directory."""

    checkpoint_dir = checkpoint_dir.expanduser().resolve()
    reader = dcp.FileSystemReader(checkpoint_dir)
    metadata = reader.read_metadata()
    prefix = "model.model_ema.backbone."
    selected = {
        key[len("model.") :]: torch.empty(
            tuple(tensor_metadata.size),
            dtype=tensor_metadata.properties.dtype,
        )
        for key, tensor_metadata in metadata.state_dict_metadata.items()
        if key.startswith(prefix)
    }
    if not selected:
        raise ValueError(f"{checkpoint_dir}: no EMA backbone tensors")
    target = {"model": selected}
    dcp.load(target, checkpoint_id=checkpoint_dir)
    backbone = _validate_backbone_state(
        {
            key.removeprefix("model_ema.backbone."): value.cpu()
            for key, value in target["model"].items()
        }
    )
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(
        {
            "teacher": backbone,
            "metadata": {
                "format": "organct-dinov3-ema-backbone-v1",
                "source_dcp": str(checkpoint_dir),
                "iteration": (
                    int(iteration)
                    if iteration is not None
                    else int(checkpoint_dir.name)
                ),
            },
        },
        temporary,
    )
    temporary.replace(output)
    result = {
        "output": str(output),
        "source_dcp": str(checkpoint_dir),
        "iteration": int(iteration if iteration is not None else checkpoint_dir.name),
        "tensor_count": len(backbone),
    }
    output.with_suffix(output.suffix + ".json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def build_frozen_backbone(
    *,
    config_path: Path,
    checkpoint_path: Path,
    input_size: int,
    device: torch.device,
) -> nn.Module:
    from dinov3.models import build_model

    default = OmegaConf.load(
        Path(__file__).resolve().parents[1]
        / "dinov3"
        / "configs"
        / "ssl_default_config.yaml"
    )
    cfg = OmegaConf.merge(default, OmegaConf.load(config_path))
    backbone, _ = build_model(
        cfg.student,
        only_teacher=True,
        img_size=input_size,
        device=device,
    )
    backbone.init_weights()
    state = load_backbone_state(checkpoint_path)
    incompatible = backbone.load_state_dict(state, strict=False)
    allowed_missing_suffixes = (
        "rope_embed.periods",
        "attn.qkv.bias_mask",
    )
    missing = [
        key
        for key in incompatible.missing_keys
        if not key.endswith(allowed_missing_suffixes)
    ]
    if missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"incomplete backbone load: missing={missing}, "
            f"unexpected={incompatible.unexpected_keys}"
        )
    backbone.to(device=device)
    backbone.requires_grad_(False)
    backbone.eval()
    return backbone


def _atomic_torch_save(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, temporary)
    temporary.replace(path)


def _distributed_context() -> tuple[int, int, int, bool]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    initialized_here = False
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
        initialized_here = True
    return rank, world_size, local_rank, initialized_here


def _checkpoint_identity(path: Path) -> dict[str, object]:
    path = path.expanduser().resolve()
    stat = path.stat()
    return {
        "path": str(path),
        "size": stat.st_size if path.is_file() else None,
        "mtime_ns": stat.st_mtime_ns,
    }


def extract_embeddings(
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
    planes: Sequence[str] = PLANE_ORDER,
    frames_per_volume: int = 64,
    input_size: int = 256,
    input_mode: str = "grayscale",
    volume_batch_size: int = 16,
    frame_batch_size: int = 1024,
    num_workers: int = 2,
    amp: str = "bf16",
    max_cases_per_split: int | None = None,
) -> dict[str, object]:
    """Extract deterministic volume-mean CLS features on one or many ranks."""

    rank, world_size, local_rank, initialized_here = _distributed_context()
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    planes = normalize_planes(planes)
    if input_mode not in HU_WINDOWS:
        raise ValueError(f"unsupported input_mode {input_mode!r}")
    hu_windows = HU_WINDOWS[input_mode]
    if volume_batch_size <= 0:
        raise ValueError("volume_batch_size must be positive")
    if frame_batch_size <= 0:
        raise ValueError("frame_batch_size must be positive")
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    backbone = build_frozen_backbone(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        input_size=input_size,
        device=device,
    )
    contract = {
        "format": "organct-ctrate-h5-cls-mean-v2",
        "checkpoint_iteration": int(checkpoint_iteration),
        "checkpoint": _checkpoint_identity(checkpoint_path),
        "input_size": int(input_size),
        "input_mode": input_mode,
        "frames_per_volume": int(frames_per_volume),
        "planes": list(planes),
        "frame_range": "occupied",
        "hu_windows": [list(window) for window in hu_windows],
        "normalization": "imagenet",
    }
    split_payloads: dict[str, dict[str, object]] = {}
    for split_name, manifest, labels in (
        ("train", train_manifest, train_label_csv),
        ("test", test_manifest, test_label_csv),
    ):
        diseases, examples, join_stats = load_h5_examples(
            manifest_csv=manifest,
            label_csv=labels,
            h5_root=h5_root,
            planes=planes,
        )
        if max_cases_per_split is not None:
            examples = examples[: int(max_cases_per_split)]
        rank_examples = examples[rank::world_size]
        dataset = H5VolumeFrameDataset(
            rank_examples,
            frames_per_volume=frames_per_volume,
            planes=planes,
        )
        loader = DataLoader(
            dataset,
            batch_size=volume_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=num_workers > 0,
        )
        feature_rows: list[torch.Tensor] = []
        label_rows: list[torch.Tensor] = []
        study_ids: list[str] = []
        plane_ids: list[torch.Tensor] = []
        slice_indices: list[torch.Tensor] = []
        autocast_dtype = torch.bfloat16 if amp == "bf16" else torch.float16
        if device.type == "cuda" and amp != "none":
            backbone.to(dtype=autocast_dtype)
        with torch.inference_mode():
            for step, batch in enumerate(loader, start=1):
                hu = batch["hu"]
                batch_volumes, batch_frames = hu.shape[:2]
                hu = hu.flatten(0, 1)
                frame_features: list[torch.Tensor] = []
                for start in range(0, hu.shape[0], frame_batch_size):
                    selected = hu[start : start + frame_batch_size].to(
                        device, non_blocking=True
                    )
                    images = render_hu_frames(
                        selected,
                        input_size=input_size,
                        input_mode=input_mode,
                    )
                    context = (
                        torch.autocast(
                            device_type="cuda",
                            dtype=autocast_dtype,
                        )
                        if device.type == "cuda" and amp != "none"
                        else torch.autocast(
                            device_type=device.type,
                            enabled=False,
                        )
                    )
                    with context:
                        cls = backbone.forward_features(images)[
                            "x_norm_clstoken"
                        ]
                    frame_features.append(cls.float().cpu())
                volume_features = (
                    torch.cat(frame_features, dim=0)
                    .reshape(batch_volumes, batch_frames, -1)
                    .mean(dim=1)
                )
                feature_rows.extend(volume_features.unbind(0))
                label_rows.extend(batch["labels"].float().cpu().unbind(0))
                study_ids.extend(str(value) for value in batch["study_id"])
                plane_ids.extend(batch["plane_ids"].cpu().unbind(0))
                slice_indices.extend(batch["slice_indices"].cpu().unbind(0))
                if step == 1 or step % 100 == 0 or step == len(loader):
                    completed = min(step * volume_batch_size, len(dataset))
                    logger.info(
                        "%s rank=%d progress=%d/%d",
                        split_name,
                        rank,
                        completed,
                        len(dataset),
                    )
        shard = {
            "contract": contract,
            "split": split_name,
            "rank": rank,
            "world_size": world_size,
            "disease_names": diseases,
            "features": (
                torch.stack(feature_rows)
                if feature_rows
                else torch.empty((0, int(backbone.embed_dim)))
            ),
            "labels": (
                torch.stack(label_rows)
                if label_rows
                else torch.empty((0, len(diseases)))
            ),
            "study_ids": study_ids,
            "plane_ids": (
                torch.stack(plane_ids)
                if plane_ids
                else torch.empty((0, frames_per_volume), dtype=torch.int64)
            ),
            "slice_indices": (
                torch.stack(slice_indices)
                if slice_indices
                else torch.empty((0, frames_per_volume), dtype=torch.int64)
            ),
            "join_stats": join_stats,
        }
        shard_path = output_dir / f"{split_name}_rank{rank:02d}.pt"
        _atomic_torch_save(shard, shard_path)
        split_payloads[split_name] = {
            "local_examples": len(dataset),
            "shard": str(shard_path),
            "join_stats": join_stats,
        }
        if dist.is_initialized():
            dist.barrier()
    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if rank == 0:
        manifest_payload = {
            "contract": contract,
            "world_size": world_size,
            "shards": {
                split: [
                    str(output_dir / f"{split}_rank{shard_rank:02d}.pt")
                    for shard_rank in range(world_size)
                ]
                for split in ("train", "test")
            },
        }
        (output_dir / "embedding_manifest.json").write_text(
            json.dumps(manifest_payload, indent=2) + "\n",
            encoding="utf-8",
        )
    if dist.is_initialized():
        dist.barrier()
    if initialized_here:
        dist.destroy_process_group()
    return {"rank": rank, "world_size": world_size, **split_payloads}


class OneLayerMLPClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


class MultiTaskClassifier(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        dropout: float,
        disease_names: Sequence[str],
    ) -> None:
        super().__init__()
        self.disease_names = list(disease_names)
        self.heads = nn.ModuleList(
            [
                OneLayerMLPClassifier(in_dim, hidden_dim, dropout)
                for _ in disease_names
            ]
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.stack([head(features) for head in self.heads], dim=1)


def _load_feature_split(
    embedding_dir: Path,
    split: str,
) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str], dict]:
    manifest = json.loads(
        (embedding_dir / "embedding_manifest.json").read_text(encoding="utf-8")
    )
    shards = [
        torch.load(path, map_location="cpu", weights_only=False)
        for path in manifest["shards"][split]
    ]
    contracts = [shard["contract"] for shard in shards]
    if any(contract != contracts[0] for contract in contracts[1:]):
        raise ValueError("feature shard contracts differ")
    diseases = list(shards[0]["disease_names"])
    if any(list(shard["disease_names"]) != diseases for shard in shards[1:]):
        raise ValueError("feature shard disease orders differ")
    rows = []
    for shard in shards:
        rows.extend(
            zip(
                shard["study_ids"],
                shard["features"],
                shard["labels"],
                strict=True,
            )
        )
    rows.sort(key=lambda row: row[0])
    study_ids = [str(row[0]) for row in rows]
    if not study_ids:
        raise ValueError(f"no examples found in {split} feature shards")
    if len(study_ids) != len(set(study_ids)):
        raise ValueError(f"duplicate {split} feature study IDs")
    features = torch.stack([row[1] for row in rows]).float()
    labels = torch.stack([row[2] for row in rows]).float()
    return features, labels, study_ids, diseases, contracts[0]


def _binary_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and scores[order[end]] == scores[order[start]]:
            end += 1
        ranks[order[start:end]] = ((start + 1) + end) / 2.0
        start = end
    positive_rank_sum = float(ranks[labels == 1].sum())
    return (
        positive_rank_sum - positives * (positives + 1) / 2.0
    ) / (positives * negatives)


def _binary_average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    positives = int(labels.sum())
    if not positives or positives == len(labels):
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    sorted_scores = scores[order]
    true_positives = np.cumsum(sorted_labels)
    false_positives = np.cumsum(1 - sorted_labels)
    threshold_ends = np.r_[
        np.flatnonzero(np.diff(sorted_scores)),
        len(sorted_scores) - 1,
    ]
    precision = true_positives[threshold_ends] / (
        true_positives[threshold_ends] + false_positives[threshold_ends]
    )
    recall = true_positives[threshold_ends] / positives
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def classification_metrics(
    *,
    labels: np.ndarray,
    probabilities: np.ndarray,
    disease_names: Sequence[str],
    threshold: float = 0.5,
) -> tuple[list[dict[str, object]], dict[str, float]]:
    if labels.shape != probabilities.shape or labels.ndim != 2:
        raise ValueError("labels/probabilities must be matching 2-D arrays")
    if labels.shape[1] != len(disease_names):
        raise ValueError("disease_names does not match the task dimension")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities contain non-finite values")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("probabilities must lie in [0, 1]")
    rows: list[dict[str, object]] = []
    totals = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for index, disease in enumerate(disease_names):
        target = labels[:, index].astype(np.int64)
        score = probabilities[:, index].astype(np.float64)
        prediction = (score >= threshold).astype(np.int64)
        tp = int(((prediction == 1) & (target == 1)).sum())
        fp = int(((prediction == 1) & (target == 0)).sum())
        fn = int(((prediction == 0) & (target == 1)).sum())
        tn = int(((prediction == 0) & (target == 0)).sum())
        for key, value in (("tp", tp), ("fp", fp), ("fn", fn), ("tn", tn)):
            totals[key] += value
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        clipped = np.clip(score, 1e-7, 1.0 - 1e-7)
        loss = float(
            -(
                target * np.log(clipped)
                + (1 - target) * np.log(1.0 - clipped)
            ).mean()
        )
        rows.append(
            {
                "disease": disease,
                "loss": loss,
                "num_examples": len(target),
                "num_positive": int(target.sum()),
                "positive_rate": float(target.mean()),
                "predicted_positive_rate": float(prediction.mean()),
                "threshold": float(threshold),
                "accuracy": float((prediction == target).mean()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "auroc": _binary_auroc(target, score),
                "auprc": _binary_average_precision(target, score),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
    summary: dict[str, float] = {}
    for metric in (
        "loss",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc",
        "auprc",
    ):
        values = np.asarray([float(row[metric]) for row in rows])
        summary[f"macro_{metric}"] = float(np.nanmean(values))
    tp, fp, fn, tn = (totals[key] for key in ("tp", "fp", "fn", "tn"))
    micro_precision = tp / (tp + fp) if tp + fp else 0.0
    micro_recall = tp / (tp + fn) if tp + fn else 0.0
    summary.update(
        {
            "micro_accuracy": (tp + tn) / max(1, tp + fp + fn + tn),
            "micro_precision": micro_precision,
            "micro_recall": micro_recall,
            "micro_f1": (
                2
                * micro_precision
                * micro_recall
                / (micro_precision + micro_recall)
                if micro_precision + micro_recall
                else 0.0
            ),
        }
    )
    return rows, summary


def train_fixed_five_epoch_head(
    *,
    embedding_dir: Path,
    output_dir: Path,
    checkpoint_iteration: int,
    batch_size: int = 16,
    hidden_dim: int = 512,
    dropout: float = 0.0,
    lr: float = 2e-3,
    weight_decay: float = 0.05,
    seed: int = 17,
    device: str = "auto",
) -> dict[str, object]:
    """Train for five epochs and evaluate the held-out split exactly once."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch_device = torch.device(
        "cuda" if device == "auto" and torch.cuda.is_available() else (
            "cpu" if device == "auto" else device
        )
    )
    train_features, train_labels, train_ids, diseases, contract = (
        _load_feature_split(embedding_dir, "train")
    )
    test_features, test_labels, test_ids, test_diseases, test_contract = (
        _load_feature_split(embedding_dir, "test")
    )
    if diseases != test_diseases or contract != test_contract:
        raise ValueError("train/test feature contracts differ")
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    test_loader = DataLoader(
        TensorDataset(test_features, test_labels),
        batch_size=max(batch_size, 256),
        shuffle=False,
    )
    classifier = MultiTaskClassifier(
        int(train_features.shape[1]),
        hidden_dim,
        dropout,
        diseases,
    ).to(torch_device)
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    total_steps = DEFAULT_EPOCHS * len(train_loader)
    warmup_steps = len(train_loader)

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    history: list[dict[str, float | int]] = []
    step = 0
    for epoch in range(DEFAULT_EPOCHS):
        classifier.train()
        loss_sum = 0.0
        examples = 0
        for features, labels in train_loader:
            features = features.to(torch_device, non_blocking=True)
            labels = labels.to(torch_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = classifier(features)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.detach()) * len(features)
            examples += len(features)
            step += 1
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": loss_sum / max(1, examples),
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
    classifier.eval()
    probability_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for features, labels in test_loader:
            logits = classifier(features.to(torch_device))
            probability_parts.append(
                torch.sigmoid(logits).float().cpu().numpy()
            )
            label_parts.append(labels.numpy())
    rows, summary = classification_metrics(
        labels=np.concatenate(label_parts).astype(np.int64),
        probabilities=np.concatenate(probability_parts),
        disease_names=diseases,
        threshold=0.5,
    )
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "test_metrics_by_disease.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "protocol": "fixed_5_epoch_no_validation_selection",
        "selection_policy": "none",
        "train_split": "official_train",
        "test_split": "official_validation",
        "test_evaluations": 1,
        "checkpoint_iteration": int(checkpoint_iteration),
        "embedding_contract": contract,
        "epochs": DEFAULT_EPOCHS,
        "warmup_epochs": 1,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "seed": seed,
        "train_examples": len(train_ids),
        "test_examples": len(test_ids),
        "feature_dim": int(train_features.shape[1]),
        "disease_names": diseases,
    }
    result = {"metadata": metadata, "summary": summary, "history": history}
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "train_history.jsonl").open("w", encoding="utf-8") as handle:
        for record in history:
            handle.write(json.dumps(record) + "\n")
    _atomic_torch_save(
        {
            "classifier": classifier.cpu().state_dict(),
            "metadata": metadata,
            "summary": summary,
        },
        output_dir / "multitask_classifier.pt",
    )
    return result


def summarize_checkpoint_results(
    *,
    result_dirs: Sequence[Path],
    output_csv: Path,
) -> list[dict[str, object]]:
    rows = []
    for directory in result_dirs:
        payload = json.loads(
            (directory / "summary.json").read_text(encoding="utf-8")
        )
        metadata = payload["metadata"]
        rows.append(
            {
                "checkpoint_iteration": metadata["checkpoint_iteration"],
                "input_size": metadata["embedding_contract"]["input_size"],
                "input_mode": metadata["embedding_contract"].get(
                    "input_mode", "grayscale"
                ),
                "planes": ",".join(metadata["embedding_contract"]["planes"]),
                "frames_per_volume": metadata["embedding_contract"][
                    "frames_per_volume"
                ],
                **payload["summary"],
            }
        )
    rows.sort(key=lambda row: int(row["checkpoint_iteration"]))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
