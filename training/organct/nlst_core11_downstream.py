"""Resumable study-sharded core11 embedding extraction for NLST H5 volumes."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.distributed as dist

from .core11_h5_downstream import (
    CORE11_ORGAN_NAMES,
    POOLING_METHOD,
    _checkpoint_identity,
    _distributed_context,
    _embed_with_oom_backoff,
    build_core11_eval_model,
)
from .ctrate_h5_downstream import sample_slice_indices


SHARD_FORMAT = "organct-nlst-core11-weighted-all-slices-h5-v1"


@dataclass(frozen=True)
class NlstH5Example:
    study_id: str
    patient_id: str
    h5_path: str
    axial_start: int
    axial_stop: int


def load_nlst_h5_examples(manifest_path: Path, h5_root: Path) -> list[NlstH5Example]:
    examples: list[NlstH5Example] = []
    seen: set[str] = set()
    with manifest_path.expanduser().resolve().open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"study_id", "patient_id", "hu_path", "axial_start", "axial_stop", "qc_pass"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"NLST manifest is missing {sorted(missing)}")
        for row in reader:
            study_id = (row.get("study_id") or "").strip()
            patient_id = (row.get("patient_id") or "").strip()
            if not study_id or study_id in seen or not patient_id:
                raise ValueError(f"empty or duplicate NLST study ID {study_id!r}")
            if (row.get("qc_pass") or "").strip().lower() != "true":
                raise ValueError(f"NLST manifest contains failed QC: {study_id}")
            path = Path(row["hu_path"])
            if not path.is_absolute():
                path = h5_root.expanduser().resolve() / path
            if not path.is_file():
                raise FileNotFoundError(path)
            start, stop = int(row["axial_start"]), int(row["axial_stop"])
            if not 0 <= start < stop <= 512:
                raise ValueError(f"{study_id}: invalid axial range [{start},{stop})")
            examples.append(NlstH5Example(study_id, patient_id, str(path), start, stop))
            seen.add(study_id)
    examples.sort(key=lambda example: example.study_id)
    if not examples:
        raise ValueError("empty NLST H5 manifest")
    return examples


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _create_or_validate_shard(
    path: Path, *, examples: list[NlstH5Example], contract: dict[str, Any],
    rank: int, world_size: int, feature_dim: int, frames_per_volume: int,
) -> h5py.File:
    expected_ids = [example.study_id for example in examples]
    if path.exists():
        handle = h5py.File(path, "r+")
        expected_attrs = {
            "format": SHARD_FORMAT, "contract_json": _json(contract),
            "organ_names_json": _json(list(CORE11_ORGAN_NAMES)),
            "rank": rank, "world_size": world_size,
        }
        actual = {key: handle.attrs.get(key) for key in expected_attrs}
        if any(actual[key] != value for key, value in expected_attrs.items()):
            handle.close()
            raise ValueError(f"NLST resume contract mismatch in {path}: {actual}")
        if handle["study_ids"].asstr()[()].tolist() != expected_ids:
            handle.close()
            raise ValueError(f"NLST study assignment changed in {path}")
        return handle

    path.parent.mkdir(parents=True, exist_ok=True)
    handle = h5py.File(path, "w", libver="latest")
    count = len(examples)
    handle.attrs.update({
        "format": SHARD_FORMAT, "contract_json": _json(contract),
        "organ_names_json": _json(list(CORE11_ORGAN_NAMES)),
        "rank": rank, "world_size": world_size, "status": "in_progress",
    })
    strings = h5py.string_dtype(encoding="utf-8")
    handle.create_dataset("study_ids", data=expected_ids, dtype=strings)
    handle.create_dataset("patient_ids", data=[x.patient_id for x in examples], dtype=strings)
    handle.create_dataset("source_h5_paths", data=[x.h5_path for x in examples], dtype=strings)
    handle.create_dataset(
        "features", shape=(count, len(CORE11_ORGAN_NAMES), feature_dim),
        dtype=np.float32, chunks=(1, len(CORE11_ORGAN_NAMES), feature_dim),
    )
    handle.create_dataset(
        "soft_mask_mass", shape=(count, len(CORE11_ORGAN_NAMES)), dtype=np.float32
    )
    handle.create_dataset(
        "mean_soft_mask_area", shape=(count, len(CORE11_ORGAN_NAMES)), dtype=np.float32
    )
    handle.create_dataset("slice_indices", shape=(count, frames_per_volume), dtype=np.int32)
    handle.create_dataset("completed", shape=(count,), dtype=np.uint8)
    handle.flush()
    return handle


def _read_frames(example: NlstH5Example, count: int) -> tuple[torch.Tensor, np.ndarray]:
    indices = sample_slice_indices(example.axial_start, example.axial_stop, count)
    with h5py.File(example.h5_path, "r", swmr=True) as source:
        dataset = source["hu_axial"]
        if dataset.shape != (512, 512, 512) or dataset.dtype != np.int16:
            raise ValueError(f"{example.h5_path}: invalid hu_axial contract")
        unique, inverse = np.unique(indices, return_inverse=True)
        hu = np.asarray(dataset[unique, :, :])[inverse]
    return torch.from_numpy(np.ascontiguousarray(hu)), indices


@torch.inference_mode()
def extract_nlst_core11_embeddings(
    *, config_path: Path, checkpoint_path: Path, checkpoint_iteration: int,
    h5_root: Path, manifest_path: Path, output_dir: Path,
    frames_per_volume: int = 64, input_size: int = 512,
    input_mode: str = "grayscale", frame_batch_size: int = 256,
    study_batch_size: int = 8, amp: str = "bf16",
    max_cases: int | None = None,
) -> dict[str, Any]:
    if frames_per_volume <= 0 or study_batch_size <= 0:
        raise ValueError("frames_per_volume and study_batch_size must be positive")
    rank, world_size, local_rank, initialized_here = _distributed_context()
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)
    elif amp != "none":
        amp = "none"
    torch.set_float32_matmul_precision("high")
    model, load_info = build_core11_eval_model(config_path, checkpoint_path, device)
    if load_info["iteration"] not in {-1, int(checkpoint_iteration)}:
        raise ValueError("NLST checkpoint iteration mismatch")
    contract = {
        "format": SHARD_FORMAT, "dataset": "nlst",
        "cache_profile": "nlst_header_lps_1mm_512_axial_hu",
        "pooling": POOLING_METHOD, "checkpoint_iteration": int(checkpoint_iteration),
        "checkpoint": _checkpoint_identity(checkpoint_path),
        "config_path": str(config_path.expanduser().resolve()),
        "input_size": int(input_size), "input_mode": input_mode,
        "planes": ["axial"], "frames_per_volume": int(frames_per_volume),
        "slice_range": "manifest_occupied_axial",
        "slice_sampling": "round_linspace_endpoints",
        "mask_weighting": "sigmoid_then_adaptive_avg_pool_to_patch_grid",
        "normalization": "imagenet",
        "semantic_orientation": "dcm2niix_header_patient_space_to_lps",
        "axial_pixel_directions": ["A_to_P", "R_to_L"],
    }
    examples = load_nlst_h5_examples(manifest_path, h5_root)
    if max_cases is not None:
        examples = examples[: int(max_cases)]
    local_examples = examples[rank::world_size]
    output_dir = output_dir.expanduser().resolve()
    shard_path = output_dir / f"all_rank{rank:02d}.h5"
    with _create_or_validate_shard(
        shard_path, examples=local_examples, contract=contract, rank=rank,
        world_size=world_size, feature_dim=int(load_info["feature_dim"]),
        frames_per_volume=frames_per_volume,
    ) as shard:
        pending = [i for i in range(len(local_examples)) if int(shard["completed"][i]) == 0]
        effective_sizes: list[int] = []
        for group_start in range(0, len(pending), study_batch_size):
            group_indices = pending[group_start : group_start + study_batch_size]
            group_examples = [local_examples[i] for i in group_indices]
            frames, slice_rows = [], []
            for example in group_examples:
                hu, indices = _read_frames(example, frames_per_volume)
                frames.append(hu)
                slice_rows.append(indices)
            embeddings, masses, areas, effective = _embed_with_oom_backoff(
                model, torch.stack(frames), requested_batch_size=frame_batch_size,
                device=device, input_size=input_size, input_mode=input_mode, amp=amp,
            )
            for row, local_index in enumerate(group_indices):
                shard["features"][local_index] = embeddings[row].numpy()
                shard["soft_mask_mass"][local_index] = masses[row].numpy()
                shard["mean_soft_mask_area"][local_index] = areas[row].numpy()
                shard["slice_indices"][local_index] = slice_rows[row].astype(np.int32)
            shard.flush()
            shard["completed"][group_indices] = 1
            shard.flush()
            effective_sizes.append(effective)
            done = int(np.asarray(shard["completed"]).sum())
            if done <= study_batch_size or done % 40 < study_batch_size or done == len(local_examples):
                print(
                    f"NLST rank={rank} progress={done}/{len(local_examples)} "
                    f"study_bs={len(group_examples)} frame_bs={effective}", flush=True,
                )
        if int(np.asarray(shard["completed"]).sum()) == len(local_examples):
            shard.attrs["status"] = "complete"
            if effective_sizes:
                shard.attrs["last_effective_frame_batch_size"] = effective_sizes[-1]
            shard.flush()
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        payload = {
            "contract": contract, "world_size": world_size,
            "num_studies": len(examples), "organ_names": list(CORE11_ORGAN_NAMES),
            "shards": [str(output_dir / f"all_rank{i:02d}.h5") for i in range(world_size)],
        }
        for value in payload["shards"]:
            with h5py.File(value, "r") as handle:
                if handle.attrs.get("status") != "complete" or not np.all(handle["completed"][()] == 1):
                    raise RuntimeError(f"incomplete NLST feature shard: {value}")
        temporary = output_dir / "embedding_manifest.json.tmp"
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output_dir / "embedding_manifest.json")
    if dist.is_initialized():
        dist.barrier()
    if initialized_here:
        dist.destroy_process_group()
    return {"rank": rank, "world_size": world_size, "local_examples": len(local_examples), "shard": str(shard_path)}
