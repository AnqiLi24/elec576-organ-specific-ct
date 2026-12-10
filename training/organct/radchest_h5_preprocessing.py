"""RAD-ChestCT raw NIfTI to semantic-LPS axial HDF5 preprocessing.

The released RAD-ChestCT NPY cache is a 2 mm / 256-cube compatibility
artifact.  New DINOv3 checkpoints in this repository instead consume raw HU
on the same 1 mm / 512-pixel physical grid used for CT-RATE.  This module
builds that representation without materializing millions of slice files.

RAD-ChestCT NIfTI headers describe LPS axes, but the superior/inferior content
is reversed in the inspected source volumes.  TotalSegmentator v2 labels are
therefore used to audit all three semantic axes before resampling.  The audit
and every applied flip are retained in each HDF5 file.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import traceback
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import nibabel as nib
import numpy as np
import torch
import torch.distributed as dist

from .stage1_preprocessing import (
    DHW_AXIS_DIRECTIONS,
    LUNG_LABELS,
    LoadedCase,
    SourceCase,
    Stage1CacheConfig,
    _load_pair,
    _world_bounds_from_voxel_mask,
    adjust_center_for_containment,
    compute_occupied_ranges,
    effective_lung_margin_mm,
    resample_pair_gpu,
)


PREPROCESS_VERSION = "organct_radchest_axial_hu_seg_h5_512_1mm_semantic_lps_v1"
TARGET_AXCODES = ("L", "P", "S")
MANIFEST_FIELDS = (
    "study_id",
    "hu_path",
    "seg_path",
    "split",
    "volume_layout",
    "d",
    "h",
    "w",
    "axial_start",
    "axial_stop",
    "qc_pass",
    "preprocess_version",
    "source_image",
    "source_seg",
    "source_axcodes",
    "source_shape_xyz",
    "source_spacing_xyz",
    "output_spacing_mm",
    "semantic_flips_xyz",
    "semantic_axis_status_xyz",
)


def _read_split_ids(path: Path) -> list[str]:
    with path.expanduser().resolve().open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "VolumeName" not in reader.fieldnames:
            raise ValueError(f"{path}: missing VolumeName column")
        values = [(row.get("VolumeName") or "").strip() for row in reader]
    values = [value.removesuffix(".nii.gz").removesuffix(".nii") for value in values if value]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{path}: empty or duplicate study IDs")
    return values


def discover_radchest_cases(
    *,
    image_root: Path,
    seg_root: Path,
    split_csvs: Mapping[str, Path],
) -> tuple[list[SourceCase], dict[str, Any]]:
    """Join the official train/valid/test CSVs to raw CT and total masks."""

    image_root = image_root.expanduser().resolve()
    seg_root = seg_root.expanduser().resolve()
    cases: list[SourceCase] = []
    missing: list[dict[str, str]] = []
    split_counts: dict[str, int] = {}
    seen: set[str] = set()
    for split, csv_path in split_csvs.items():
        ids = _read_split_ids(csv_path)
        split_counts[split] = len(ids)
        for study_id in ids:
            if study_id in seen:
                raise ValueError(f"study {study_id} occurs in multiple splits")
            seen.add(study_id)
            image = image_root / f"{study_id}.nii.gz"
            segmentation = seg_root / study_id / f"{study_id}_total.nii.gz"
            if not image.is_file() or not segmentation.is_file():
                missing.append(
                    {
                        "split": split,
                        "study_id": study_id,
                        "image": str(image),
                        "seg": str(segmentation),
                    }
                )
                continue
            cases.append(
                SourceCase(
                    split=split,
                    relative_path=f"{study_id}.nii.gz",
                    image_path=image,
                    seg_path=segmentation,
                )
            )
    cases.sort(key=lambda case: (case.split, case.study_id))
    return cases, {
        "split_label_counts": split_counts,
        "matched": len(cases),
        "missing": missing,
    }


def _centroid(seg: np.ndarray, labels: Sequence[int]) -> np.ndarray | None:
    # A stride-four audit is far cheaper than repeatedly scanning the full
    # 0.6-mm label volume and is more than precise enough for axis voting.
    sampled = seg[::4, ::4, ::4]
    indices = np.where(np.isin(sampled, np.asarray(labels, dtype=sampled.dtype)))
    if len(indices[0]) == 0:
        return None
    return np.asarray([float(axis.mean() * 4.0) for axis in indices])


def semantic_orientation_audit(seg_lps_xyz: np.ndarray) -> dict[str, Any]:
    """Vote whether array index directions agree with declared LPS semantics."""

    centers = {
        "kidney_right": _centroid(seg_lps_xyz, (2,)),
        "kidney_left": _centroid(seg_lps_xyz, (3,)),
        "lung_left": _centroid(seg_lps_xyz, (10, 11)),
        "lung_right": _centroid(seg_lps_xyz, (12, 13, 14)),
        "lungs": _centroid(seg_lps_xyz, LUNG_LABELS),
        "liver": _centroid(seg_lps_xyz, (5,)),
        "spleen": _centroid(seg_lps_xyz, (1,)),
        "kidneys": _centroid(seg_lps_xyz, (2, 3)),
        "spine": _centroid(seg_lps_xyz, tuple(range(27, 51))),
        "sternum": _centroid(seg_lps_xyz, (116,)),
    }

    votes: dict[str, list[dict[str, Any]]] = {"x": [], "y": [], "z": []}

    def add(axis: str, name: str, first: str, second: str, dimension: int) -> None:
        a, b = centers[first], centers[second]
        if a is None or b is None:
            return
        # The named first structure is expected at the larger L/P/S index.
        votes[axis].append(
            {
                "relation": name,
                "agrees": bool(a[dimension] > b[dimension]),
                "delta_voxels": float(a[dimension] - b[dimension]),
            }
        )

    add("x", "left_kidney_gt_right_kidney", "kidney_left", "kidney_right", 0)
    add("x", "left_lung_gt_right_lung", "lung_left", "lung_right", 0)
    add("y", "spine_posterior_to_sternum", "spine", "sternum", 1)
    add("z", "lungs_superior_to_liver", "lungs", "liver", 2)
    add("z", "lungs_superior_to_spleen", "lungs", "spleen", 2)
    add("z", "lungs_superior_to_kidneys", "lungs", "kidneys", 2)

    flips: list[bool] = []
    statuses: list[str] = []
    for axis in ("x", "y", "z"):
        agreements = [bool(item["agrees"]) for item in votes[axis]]
        good = sum(agreements)
        bad = len(agreements) - good
        if not agreements:
            flips.append(False)
            statuses.append("unavailable_header_only")
        elif good > bad:
            flips.append(False)
            statuses.append("agrees")
        elif bad > good:
            flips.append(True)
            statuses.append("reversed")
        else:
            flips.append(False)
            statuses.append("ambiguous_no_flip")
    return {
        "votes": votes,
        "flips_xyz": flips,
        "axis_status_xyz": statuses,
    }


def _reorient_loaded_to_lps(loaded: LoadedCase) -> LoadedCase:
    source = nib.orientations.io_orientation(loaded.source_affine)
    target = nib.orientations.axcodes2ornt(TARGET_AXCODES)
    transform = nib.orientations.ornt_transform(source, target)
    hu = nib.orientations.apply_orientation(loaded.hu_xyz, transform)
    seg = nib.orientations.apply_orientation(loaded.seg_xyz, transform)
    affine = loaded.source_affine @ nib.orientations.inv_ornt_aff(
        transform, loaded.source_shape_xyz
    )
    if nib.aff2axcodes(affine) != TARGET_AXCODES:
        raise RuntimeError("failed to construct an LPS RAD-ChestCT source")
    return replace(
        loaded,
        hu_xyz=np.ascontiguousarray(hu),
        seg_xyz=np.ascontiguousarray(seg),
        source_affine=np.asarray(affine, dtype=np.float64),
        source_shape_xyz=tuple(int(value) for value in hu.shape),
        source_spacing_xyz=tuple(float(value) for value in nib.affines.voxel_sizes(affine)),
    )


def _apply_semantic_canonicalization(
    loaded: LoadedCase,
    config: Stage1CacheConfig,
) -> tuple[LoadedCase, dict[str, Any]]:
    loaded = _reorient_loaded_to_lps(loaded)
    audit = semantic_orientation_audit(loaded.seg_xyz)
    flip_axes = tuple(index for index, value in enumerate(audit["flips_xyz"]) if value)
    hu = np.flip(loaded.hu_xyz, axis=flip_axes) if flip_axes else loaded.hu_xyz
    seg = np.flip(loaded.seg_xyz, axis=flip_axes) if flip_axes else loaded.seg_xyz
    hu = np.ascontiguousarray(hu)
    seg = np.ascontiguousarray(seg)

    source_center_index = (np.asarray(hu.shape, dtype=np.float64) - 1.0) / 2.0
    source_center_world = nib.affines.apply_affine(loaded.source_affine, source_center_index)
    lung_mask = np.isin(seg, LUNG_LABELS)
    if np.any(lung_mask):
        lung_bounds = _world_bounds_from_voxel_mask(lung_mask, loaded.source_affine)
        target_center = adjust_center_for_containment(
            source_center_world,
            lung_bounds,
            field_of_view_mm=config.target_size * config.spacing_mm,
            margin_mm=config.lung_margin_mm,
        )
        effective_margin = effective_lung_margin_mm(
            lung_bounds,
            field_of_view_mm=config.target_size * config.spacing_mm,
            requested_margin_mm=config.lung_margin_mm,
        )
    else:
        lung_bounds = None
        target_center = source_center_world.copy()
        effective_margin = None
    shift = target_center - source_center_world
    canonical = replace(
        loaded,
        hu_xyz=hu,
        seg_xyz=seg,
        source_center_world=np.asarray(source_center_world),
        target_center_world=np.asarray(target_center),
        lung_bounds_world=lung_bounds,
        lung_margin_effective_mm=effective_margin,
        center_shift_mm=np.asarray(shift),
        center_mode=(
            "source_fov_center"
            if np.allclose(shift, 0, atol=1e-4)
            else "source_center_lung_guard"
        ),
    )
    return canonical, audit


def _cache_path(output_root: Path, case: SourceCase) -> Path:
    return output_root / "cases" / case.split / f"{case.study_id}.h5"


def _source_identity(case: SourceCase) -> dict[str, int | str]:
    image_stat, seg_stat = case.image_path.stat(), case.seg_path.stat()
    return {
        "source_image": str(case.image_path.resolve()),
        "source_seg": str(case.seg_path.resolve()),
        "source_image_size": int(image_stat.st_size),
        "source_image_mtime_ns": int(image_stat.st_mtime_ns),
        "source_seg_size": int(seg_stat.st_size),
        "source_seg_mtime_ns": int(seg_stat.st_mtime_ns),
    }


def _valid_cache(
    path: Path, case: SourceCase, config: Stage1CacheConfig
) -> tuple[bool, dict[str, Any] | None]:
    if not path.is_file():
        return False, None
    try:
        with h5py.File(path, "r") as handle:
            metadata = json.loads(str(handle.attrs["metadata_json"]))
            expected = {
                "preprocess_version": PREPROCESS_VERSION,
                "config": asdict(config),
                **_source_identity(case),
            }
            if any(metadata.get(key) != value for key, value in expected.items()):
                return False, None
            for name, dtype in (("hu_axial", np.int16), ("seg_axial", np.uint8)):
                dataset = handle[name]
                if (
                    dataset.shape != (config.target_size,) * 3
                    or dataset.dtype != np.dtype(dtype)
                    or dataset.chunks != (1, config.target_size, config.target_size)
                ):
                    return False, None
            return True, metadata
    except Exception:
        return False, None


def _write_cache(
    path: Path,
    hu_dhw: np.ndarray,
    seg_dhw: np.ndarray,
    metadata: Mapping[str, Any],
    config: Stage1CacheConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        with h5py.File(temporary, "w", libver="latest") as handle:
            options = {
                "chunks": (1, config.target_size, config.target_size),
                "compression": "lzf",
                "shuffle": True,
                "fletcher32": True,
            }
            handle.create_dataset("hu_axial", data=hu_dhw, **options)
            handle.create_dataset("seg_axial", data=seg_dhw, **options)
            handle.attrs["preprocess_version"] = PREPROCESS_VERSION
            handle.attrs["volume_layout"] = "DHW"
            handle.attrs["storage_layout"] = "AXIAL_SLICE_FIRST"
            handle.attrs["dhw_axis_directions"] = json.dumps(DHW_AXIS_DIRECTIONS)
            handle.attrs["metadata_json"] = json.dumps(metadata, separators=(",", ":"))
            handle.flush()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def process_radchest_case(
    case: SourceCase,
    *,
    output_root: Path,
    config: Stage1CacheConfig,
    device: torch.device,
    overwrite: bool = False,
) -> tuple[dict[str, Any], str]:
    path = _cache_path(output_root, case)
    if not overwrite:
        valid, metadata = _valid_cache(path, case, config)
        if valid and metadata is not None:
            return metadata, "cached"

    original = _load_pair(case, config)
    loaded, semantic = _apply_semantic_canonicalization(original, config)
    hu_dhw, seg_dhw, target_affine = resample_pair_gpu(loaded, config, device)
    ranges = compute_occupied_ranges(
        hu_dhw,
        threshold_hu=config.occupied_threshold_hu,
        min_fraction=config.occupied_min_fraction,
        margin_slices=config.occupied_margin_slices,
    )
    metadata: dict[str, Any] = {
        "preprocess_version": PREPROCESS_VERSION,
        "config": asdict(config),
        "study_id": case.study_id,
        "split": case.split,
        "cache_relative_path": str(path.relative_to(output_root)),
        **_source_identity(case),
        "source_axcodes": original.source_axcodes,
        "source_shape_xyz": list(original.source_shape_xyz),
        "source_spacing_xyz": list(original.source_spacing_xyz),
        "working_header_axcodes": "LPS",
        "semantic_orientation": semantic,
        "semantic_flips_xyz": list(semantic["flips_xyz"]),
        "semantic_axis_status_xyz": list(semantic["axis_status_xyz"]),
        "target_xyz_affine": target_affine.tolist(),
        "output_shape_dhw": list(hu_dhw.shape),
        "dhw_axis_directions": list(DHW_AXIS_DIRECTIONS),
        "occupied_ranges": {key: list(value) for key, value in ranges.items()},
        "center_shift_mm": loaded.center_shift_mm.tolist(),
        "center_mode": loaded.center_mode,
        "hu_min": int(hu_dhw.min()),
        "hu_max": int(hu_dhw.max()),
        "seg_label_count": int(np.unique(seg_dhw).size),
    }
    _write_cache(path, hu_dhw, seg_dhw, metadata, config)
    valid, checked = _valid_cache(path, case, config)
    if not valid or checked is None:
        raise RuntimeError(f"post-write validation failed: {path}")
    return checked, "written"


def _manifest_row(metadata: Mapping[str, Any]) -> dict[str, Any]:
    shape = metadata["output_shape_dhw"]
    axial = metadata["occupied_ranges"]["axial"]
    return {
        "study_id": metadata["study_id"],
        "hu_path": metadata["cache_relative_path"],
        "seg_path": metadata["cache_relative_path"],
        "split": metadata["split"],
        "volume_layout": "DHW",
        "d": shape[0],
        "h": shape[1],
        "w": shape[2],
        "axial_start": axial[0],
        "axial_stop": axial[1],
        "qc_pass": "true",
        "preprocess_version": metadata["preprocess_version"],
        "source_image": metadata["source_image"],
        "source_seg": metadata["source_seg"],
        "source_axcodes": metadata["source_axcodes"],
        "source_shape_xyz": json.dumps(metadata["source_shape_xyz"]),
        "source_spacing_xyz": json.dumps(metadata["source_spacing_xyz"]),
        "output_spacing_mm": metadata["config"]["spacing_mm"],
        "semantic_flips_xyz": json.dumps(metadata["semantic_flips_xyz"]),
        "semantic_axis_status_xyz": json.dumps(metadata["semantic_axis_status_xyz"]),
    }


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", mode="w", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def run_distributed_radchest_preprocessing(
    *,
    image_root: Path,
    seg_root: Path,
    train_csv: Path,
    valid_csv: Path,
    test_csv: Path,
    output_root: Path,
    config: Stage1CacheConfig,
    overwrite: bool = False,
    max_cases: int | None = None,
) -> dict[str, Any] | None:
    """Run one study shard per torchrun rank and write strict split manifests."""

    config.validate()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    initialized_here = False
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl")
        initialized_here = True
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(local_rank)

    output_root = output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    cases, discovery = discover_radchest_cases(
        image_root=image_root,
        seg_root=seg_root,
        split_csvs={"train": train_csv, "valid": valid_csv, "test": test_csv},
    )
    if discovery["missing"]:
        raise FileNotFoundError(
            f"RAD-ChestCT join has {len(discovery['missing'])} missing CT/seg pairs"
        )
    if max_cases is not None:
        cases = cases[: int(max_cases)]
    local_cases = cases[rank::world_size]
    records: list[dict[str, Any]] = []
    for index, case in enumerate(local_cases, 1):
        try:
            metadata, status = process_radchest_case(
                case,
                output_root=output_root,
                config=config,
                device=device,
                overwrite=overwrite,
            )
            records.append({"status": status, "metadata": metadata})
        except Exception as error:
            records.append(
                {
                    "status": "error",
                    "split": case.split,
                    "study_id": case.study_id,
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
            )
        if index == 1 or index % 20 == 0 or index == len(local_cases):
            errors = sum(item["status"] == "error" for item in records)
            print(
                f"rank={rank} progress={index}/{len(local_cases)} errors={errors}",
                flush=True,
            )

    part = output_root / "manifests" / "parts" / f"rank{rank:02d}.json"
    _atomic_json(part, records)
    if dist.is_initialized():
        dist.barrier()
    result: dict[str, Any] | None = None
    if rank == 0:
        all_records: list[dict[str, Any]] = []
        for shard_rank in range(world_size):
            all_records.extend(
                json.loads(
                    (output_root / "manifests" / "parts" / f"rank{shard_rank:02d}.json").read_text()
                )
            )
        successful = [item for item in all_records if item["status"] in {"written", "cached"}]
        rows = [_manifest_row(item["metadata"]) for item in successful]
        rows.sort(key=lambda row: (row["split"], row["study_id"]))
        manifests = output_root / "manifests"
        for split in ("train", "valid", "test"):
            destination = manifests / f"{split}.csv"
            with tempfile.NamedTemporaryFile(
                dir=manifests, prefix=f".{split}.", suffix=".tmp", mode="w", newline="", delete=False
            ) as handle:
                temporary = Path(handle.name)
                writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
                writer.writeheader()
                writer.writerows(row for row in rows if row["split"] == split)
            os.replace(temporary, destination)
        result = {
            "preprocess_version": PREPROCESS_VERSION,
            "total": len(cases),
            "written": sum(item["status"] == "written" for item in all_records),
            "cached": sum(item["status"] == "cached" for item in all_records),
            "errors": sum(item["status"] == "error" for item in all_records),
            "discovery": discovery,
            "config": asdict(config),
        }
        _atomic_json(manifests / "summary.json", result)
        error_rows = [item for item in all_records if item["status"] == "error"]
        _atomic_json(manifests / "errors.json", error_rows)
    if dist.is_initialized():
        dist.barrier()
    if initialized_here:
        dist.destroy_process_group()
    return result
