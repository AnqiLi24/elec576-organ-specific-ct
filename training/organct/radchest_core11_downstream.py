"""Study-sharded DINOv3 core11 embedding extraction for RAD-ChestCT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.distributed as dist

from .core11_h5_downstream import (
    CORE11_ORGAN_NAMES,
    POOLING_METHOD,
    SHARD_FORMAT,
    _checkpoint_identity,
    _create_or_validate_shard,
    _distributed_context,
    _embed_with_oom_backoff,
    _read_axial_frames,
    build_core11_eval_model,
)
from .ctrate_h5_downstream import load_h5_examples


@torch.inference_mode()
def extract_radchest_core11_embeddings(
    *,
    config_path: Path,
    checkpoint_path: Path,
    checkpoint_iteration: int,
    h5_root: Path,
    train_manifest: Path,
    valid_manifest: Path,
    test_manifest: Path,
    train_label_csv: Path,
    valid_label_csv: Path,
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
    """Extract all 11 queries per study with strict train/valid/test separation."""

    if frames_per_volume <= 0 or study_batch_size <= 0:
        raise ValueError("frames_per_volume and study_batch_size must be positive")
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
        "dataset": "radchest",
        "cache_profile": "semantic_lps_1mm_512_axial_hu",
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
        "semantic_orientation": "segmentation_audited_lps",
        "axial_pixel_directions": ["A_to_P", "R_to_L"],
    }
    split_inputs = (
        ("train", train_manifest, train_label_csv),
        ("valid", valid_manifest, valid_label_csv),
        ("test", test_manifest, test_label_csv),
    )
    result: dict[str, Any] = {"rank": rank, "world_size": world_size}
    for split, manifest, labels in split_inputs:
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
            pending = [
                index
                for index in range(len(local_examples))
                if int(shard["completed"][index]) == 0
            ]
            effective_sizes: list[int] = []
            for group_start in range(0, len(pending), study_batch_size):
                group_indices = pending[group_start : group_start + study_batch_size]
                group_examples = [local_examples[index] for index in group_indices]
                frame_rows, slice_rows = [], []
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
                    shard["slice_indices"][local_index] = slice_rows[row].astype(np.int32)
                shard.flush()
                shard["completed"][group_indices] = 1
                shard.flush()
                effective_sizes.append(effective_size)
                done = int(np.asarray(shard["completed"]).sum())
                if done <= study_batch_size or done % 40 < study_batch_size or done == len(local_examples):
                    print(
                        f"{split} rank={rank} progress={done}/{len(local_examples)} "
                        f"study_bs={len(group_examples)} frame_bs={effective_size}",
                        flush=True,
                    )
            if int(np.asarray(shard["completed"]).sum()) == len(local_examples):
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
                for split, _, _ in split_inputs
            },
        }
        for paths in manifest_payload["shards"].values():
            for value in paths:
                with h5py.File(value, "r") as handle:
                    if handle.attrs.get("status") != "complete" or not np.all(
                        handle["completed"][()] == 1
                    ):
                        raise RuntimeError(f"incomplete feature shard: {value}")
        temporary = output_dir / "embedding_manifest.json.tmp"
        temporary.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output_dir / "embedding_manifest.json")
    if dist.is_initialized():
        dist.barrier()
    if initialized_here:
        dist.destroy_process_group()
    return result
