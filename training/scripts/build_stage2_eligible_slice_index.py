#!/usr/bin/env python3
"""Build a compact exact eligible-slice bitmap for organct Stage 2.

Each worker scans ``seg_axial`` once, derives all three anatomical axes, and
stores 512 eligibility bits for every seen concept/plane.  The merged index is
aligned to the training manifest and is intentionally small enough to mmap in
every data-loader worker.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dinov3.data.organ_concepts import get_stage2_concept_set


PLANES = ("axial", "coronal", "sagittal")
N_SLICES = 512
PACKED_SLICES = N_SLICES // 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--concept-set",
        choices=("core11", "expanded18", "organs28", "organs15", "organs15_fullbone", "organs17_clinical"),
        default="expanded18",
    )
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--log-every", type=int, default=25)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"study_id", "seg_path"}.issubset(rows[0]):
        raise ValueError(f"invalid manifest: {path}")
    return rows


def label_counts(volume: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if volume.shape != (N_SLICES, N_SLICES, N_SLICES):
        raise ValueError(f"expected 512^3 seg_axial, got {volume.shape}")
    flat = volume.reshape(-1)
    foreground = np.flatnonzero(flat)
    labels = flat[foreground].astype(np.int64, copy=False)
    coords = (
        foreground // (N_SLICES * N_SLICES),
        (foreground // N_SLICES) % N_SLICES,
        foreground % N_SLICES,
    )
    result = []
    for coord in coords:
        encoded = coord * 256 + labels
        result.append(np.bincount(encoded, minlength=N_SLICES * 256).reshape(N_SLICES, 256))
    return tuple(result)


def volume_index(volume: np.ndarray, concepts) -> tuple[np.ndarray, np.ndarray]:
    bits = np.zeros((len(concepts), len(PLANES), PACKED_SLICES), dtype=np.uint8)
    counts = np.zeros((len(concepts), len(PLANES)), dtype=np.uint16)
    for plane_id, raw_counts in enumerate(label_counts(volume)):
        for concept_id, concept in enumerate(concepts):
            areas = raw_counts[:, concept.raw_labels].sum(axis=1, dtype=np.int64)
            maximum = int(areas.max(initial=0))
            threshold = max(
                concept.min_slice_pixels,
                int(math.ceil(concept.min_relative_slice_area * maximum)),
            )
            eligible = areas >= threshold
            counts[concept_id, plane_id] = int(np.count_nonzero(eligible))
            bits[concept_id, plane_id] = np.packbits(eligible, bitorder="little")
    return bits, counts


def metadata(manifest: Path, concept_set: str, concepts) -> dict[str, object]:
    return {
        "version": "organct_stage2_eligible_slice_bitmap_v2",
        "concept_set": concept_set,
        "manifest": str(manifest.resolve()),
        "manifest_sha256": sha256(manifest),
        "planes": list(PLANES),
        "n_slices": N_SLICES,
        "bitorder": "little",
        "concepts": [
            {
                "id": index,
                "name": concept.name,
                "group": concept.group,
                "raw_labels": list(concept.raw_labels),
                "min_slice_pixels": concept.min_slice_pixels,
                "min_relative_slice_area": concept.min_relative_slice_area,
            }
            for index, concept in enumerate(concepts)
        ],
    }


def open_memmap(path: Path, *, dtype, shape: tuple[int, ...]):
    if path.exists():
        array = np.lib.format.open_memmap(path, mode="r+")
        if array.shape != shape or array.dtype != np.dtype(dtype):
            raise RuntimeError(
                f"incompatible resumable array {path}: "
                f"{array.shape}/{array.dtype} != {shape}/{np.dtype(dtype)}"
            )
        return array
    array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
    array[...] = 0
    array.flush()
    return array


def worker(args: argparse.Namespace) -> None:
    manifest = args.manifest or args.cache_root / "manifests" / "train.csv"
    concepts = get_stage2_concept_set(args.concept_set)
    rows = load_rows(manifest)
    selected = np.arange(args.rank, len(rows), args.world_size, dtype=np.int32)
    shard = args.output_dir / "shards" / f"rank_{args.rank:03d}"
    shard.mkdir(parents=True, exist_ok=True)
    meta = metadata(manifest, args.concept_set, concepts) | {"world_size": args.world_size}
    meta_path = shard / "metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise RuntimeError(f"incompatible existing shard {shard}")
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    indices_path = shard / "manifest_indices.npy"
    if indices_path.exists():
        existing_indices = np.load(indices_path)
        if not np.array_equal(existing_indices, selected):
            raise RuntimeError(f"incompatible manifest indices in {shard}")
    else:
        np.save(indices_path, selected)
    shape = (len(selected), len(concepts), len(PLANES))
    bits = open_memmap(
        shard / "eligible_bits.npy", dtype=np.uint8, shape=shape + (PACKED_SLICES,)
    )
    counts = open_memmap(shard / "eligible_counts.npy", dtype=np.uint16, shape=shape)
    status = open_memmap(shard / "status.npy", dtype=np.int8, shape=(len(selected),))
    started = time.monotonic()
    errors = 0
    for local_index, manifest_index in enumerate(selected):
        current_status = int(status[local_index])
        if current_status == 1 or (current_status == -1 and not args.retry_errors):
            continue
        row = rows[int(manifest_index)]
        path = Path(row["seg_path"])
        if not path.is_absolute():
            path = args.cache_root / path
        try:
            with h5py.File(path, "r") as handle:
                volume = handle["seg_axial"][()]
            bits[local_index], counts[local_index] = volume_index(volume, concepts)
            status[local_index] = 1
        except Exception as error:
            errors += 1
            status[local_index] = -1
            with (shard / "errors.jsonl").open("a") as handle:
                handle.write(json.dumps({"manifest_index": int(manifest_index), "study_id": row["study_id"], "path": str(path), "error": repr(error), "traceback": traceback.format_exc()}) + "\n")
        processed = int(np.count_nonzero(status != 0))
        if processed % args.log_every == 0:
            elapsed = time.monotonic() - started
            completed_now = int(np.count_nonzero(status == 1))
            print(
                f"rank={args.rank} progress={processed}/{len(selected)} "
                f"complete={completed_now} rate={60 * max(processed, 1) / max(elapsed, 1e-9):.2f}/min "
                f"errors_this_run={errors}",
                flush=True,
            )
            bits.flush(); counts.flush(); status.flush()
    bits.flush(); counts.flush(); status.flush()
    print(json.dumps({"rank": args.rank, "assigned": len(selected), "done": int(np.count_nonzero(status == 1)), "errors_total": int(np.count_nonzero(status == -1)), "errors_this_run": errors}, indent=2), flush=True)


def merge(args: argparse.Namespace) -> None:
    manifest = args.manifest or args.cache_root / "manifests" / "train.csv"
    concepts = get_stage2_concept_set(args.concept_set)
    rows = load_rows(manifest)
    shards = sorted((args.output_dir / "shards").glob("rank_*"))
    if not shards:
        raise FileNotFoundError("no sidecar shards")
    metas = [json.loads((path / "metadata.json").read_text()) for path in shards]
    if any(meta != metas[0] for meta in metas[1:]):
        raise RuntimeError("sidecar shard metadata disagree")
    if len(shards) != int(metas[0]["world_size"]):
        raise RuntimeError(f"found {len(shards)} shards, expected {metas[0]['world_size']}")
    output_shape = (len(rows), len(concepts), len(PLANES))
    merged_bits = np.lib.format.open_memmap(args.output_dir / "eligible_bits.npy", mode="w+", dtype=np.uint8, shape=output_shape + (PACKED_SLICES,))
    merged_counts = np.lib.format.open_memmap(args.output_dir / "eligible_counts.npy", mode="w+", dtype=np.uint16, shape=output_shape)
    seen = np.zeros(len(rows), dtype=bool)
    for shard in shards:
        indices = np.load(shard / "manifest_indices.npy", mmap_mode="r")
        status = np.load(shard / "status.npy", mmap_mode="r")
        if not np.all(status == 1):
            raise RuntimeError(f"incomplete shard {shard}: status counts {np.unique(status, return_counts=True)}")
        merged_bits[indices] = np.load(shard / "eligible_bits.npy", mmap_mode="r")
        merged_counts[indices] = np.load(shard / "eligible_counts.npy", mmap_mode="r")
        seen[indices] = True
    if not np.all(seen):
        raise RuntimeError(f"missing {np.count_nonzero(~seen)} manifest rows")
    merged_bits.flush(); merged_counts.flush()
    payload = metadata(manifest, args.concept_set, concepts) | {
        "volumes": len(rows),
        "shape": list(output_shape),
        "complete": True,
    }
    temporary = args.output_dir / "metadata.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output_dir / "metadata.json")
    print(json.dumps(payload, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    merge(args) if args.merge else worker(args)


if __name__ == "__main__":
    main()
