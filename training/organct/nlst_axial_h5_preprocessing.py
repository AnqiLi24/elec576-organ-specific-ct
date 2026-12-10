"""NLST native-HU to axial-only 1 mm / 512 mm Organct cache.

The cache freezes geometry and HU handling while retaining slice-level access.
It deliberately stores neither TotalSegmentator labels nor redundant planes.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import h5py
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from .stage1_preprocessing import (
    DHW_AXIS_DIRECTIONS,
    Stage1CacheConfig,
    _affine_audit,
    _index_to_norm,
    _norm_to_index,
    target_lps_affine,
)


PREPROCESS_VERSION = "organct_nlst_axial_hu_h5_512_1mm_header_lps_v1"
EXPECTED_SOURCE_AXCODES = "LAS"
MANIFEST_FIELDS = (
    "study_id", "patient_id", "hu_path", "split", "volume_layout",
    "d", "h", "w", "axial_start", "axial_stop", "qc_pass",
    "preprocess_version", "source_image", "source_axcodes",
    "source_shape_xyz", "source_spacing_xyz", "output_spacing_mm",
    "center_mode", "cache_file_size_bytes",
)


@dataclass(frozen=True)
class NlstCase:
    patient_id: str
    study_id: str
    relative_path: str
    image_path: Path


class ExcludedNlstCase(ValueError):
    """A source object that is not a usable volumetric chest CT."""

    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def discover_nlst_cases(image_root: Path) -> list[NlstCase]:
    image_root = image_root.expanduser().resolve()
    if not image_root.is_dir():
        raise NotADirectoryError(image_root)
    cases: list[NlstCase] = []
    seen: set[str] = set()
    for path in sorted(image_root.glob("*/*.nii.gz")):
        relative = path.relative_to(image_root)
        patient_id = relative.parent.name
        study_id = path.name[:-7]
        if not patient_id.isdigit() or study_id in seen:
            raise ValueError(f"invalid or duplicate NLST case: {relative}")
        if not study_id.startswith(f"{patient_id}_T"):
            raise ValueError(f"NLST patient/study mismatch: {relative}")
        seen.add(study_id)
        cases.append(
            NlstCase(
                patient_id=patient_id,
                study_id=study_id,
                relative_path=str(relative),
                image_path=path,
            )
        )
    if not cases:
        raise ValueError(f"no NLST NIfTI files below {image_root}")
    return cases


def write_inventory(
    image_root: Path, output_root: Path, *, max_cases: int = 0
) -> dict[str, Any]:
    image_root = image_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    cases = discover_nlst_cases(image_root)
    if max_cases > 0:
        cases = cases[:max_cases]
    payload = {
        "format": "organct_nlst_source_inventory_v1",
        "image_root": str(image_root),
        "total": len(cases),
        "cases": [
            {
                "patient_id": case.patient_id,
                "study_id": case.study_id,
                "relative_path": case.relative_path,
                "source_size": case.image_path.stat().st_size,
                "source_mtime_ns": case.image_path.stat().st_mtime_ns,
            }
            for case in cases
        ],
    }
    _atomic_json(output_root / "manifests" / "source_inventory.json", payload)
    return {key: value for key, value in payload.items() if key != "cases"}


def load_inventory(image_root: Path, output_root: Path) -> list[NlstCase]:
    image_root = image_root.expanduser().resolve()
    path = output_root.expanduser().resolve() / "manifests" / "source_inventory.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "organct_nlst_source_inventory_v1":
        raise ValueError(f"invalid NLST inventory format: {path}")
    if payload.get("image_root") != str(image_root):
        raise ValueError("NLST inventory image root differs")
    cases = []
    for row in payload["cases"]:
        source = image_root / row["relative_path"]
        cases.append(
            NlstCase(
                patient_id=row["patient_id"], study_id=row["study_id"],
                relative_path=row["relative_path"], image_path=source,
            )
        )
    if len(cases) != int(payload["total"]):
        raise ValueError("NLST inventory count mismatch")
    return cases


def _source_identity(case: NlstCase) -> dict[str, Any]:
    stat = case.image_path.stat()
    return {
        "source_image": str(case.image_path.resolve()),
        "source_image_size": int(stat.st_size),
        "source_image_mtime_ns": int(stat.st_mtime_ns),
    }


def _cache_path(output_root: Path, case: NlstCase) -> Path:
    return output_root / "cases" / case.patient_id / f"{case.study_id}.h5"


def _load_hu(case: NlstCase, config: Stage1CacheConfig):
    image = nib.load(case.image_path)
    original_shape = tuple(int(value) for value in image.shape)
    volume_selection = None
    if len(original_shape) == 4 and original_shape[-1] in (2, 3):
        # The legacy NLST pipeline documents this dcm2niix artifact and used
        # the first repeated volume. Keep the decision in per-case metadata.
        spatial_shape = original_shape[:3]
        volume_selection = "first_volume_from_fake_channel_dimension"
    elif len(original_shape) == 3:
        spatial_shape = original_shape
    else:
        raise ExcludedNlstCase(
            "unsupported_dimensionality",
            f"{case.study_id}: unsupported NIfTI shape {original_shape}",
        )
    # NLST contains 1-2 slice scouts/localizers. They are not volumetric CTs.
    if min(spatial_shape) < 16:
        raise ExcludedNlstCase(
            "scout_or_localizer",
            f"{case.study_id}: insufficient spatial depth in shape {original_shape}",
        )
    audit = _affine_audit(image, case.image_path)
    if audit["qform_sform_conflict"] and not config.allow_affine_conflict:
        qform, qcode = image.get_qform(coded=True)
        sform, scode = image.get_sform(coded=True)
        qcodes = nib.aff2axcodes(qform) if qcode else (None,) * 3
        scodes = nib.aff2axcodes(sform) if scode else (None,) * 3
        max_difference = float(np.max(np.abs(qform - sform)))
        translation_difference = float(
            np.max(np.abs(qform[:3, 3] - sform[:3, 3]))
        )
        small_rounding_conflict = bool(
            all(code is not None for code in qcodes + scodes)
            and qcodes == scodes
            and max_difference <= 0.1
            and translation_difference <= 0.1
        )
        if not small_rounding_conflict:
            raise ExcludedNlstCase(
                "material_qform_sform_conflict",
                f"{case.study_id}: material qform/sform disagreement "
                f"(max={max_difference:.6g}, translation={translation_difference:.6g})",
            )
        audit["qform_sform_resolution"] = {
            "decision": "accept_image_affine_small_rounding_difference",
            "qform_axcodes": "".join(str(code) for code in qcodes),
            "sform_axcodes": "".join(str(code) for code in scodes),
            "max_abs_difference": max_difference,
            "max_translation_difference_mm": translation_difference,
        }
    if volume_selection is None:
        hu = np.asanyarray(image.dataobj)
    else:
        hu = np.asanyarray(image.dataobj[..., 0])
    if not np.issubdtype(hu.dtype, np.number):
        raise ValueError(f"{case.study_id}: CT dtype is not numeric")
    if np.issubdtype(hu.dtype, np.floating) and not np.isfinite(hu).all():
        raise ValueError(f"{case.study_id}: CT contains non-finite values")
    affine = np.asarray(image.affine, dtype=np.float64)
    spacing = nib.affines.voxel_sizes(affine)
    if np.any(~np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError(f"{case.study_id}: invalid voxel spacing {spacing}")
    center_index = (np.asarray(spatial_shape, dtype=np.float64) - 1.0) / 2.0
    center_world = nib.affines.apply_affine(affine, center_index)
    rotation = affine[:3, :3] / spacing[None, :]
    max_alignment = np.max(np.abs(rotation), axis=0)
    return (
        np.asarray(hu), affine, tuple(int(x) for x in spatial_shape),
        tuple(float(x) for x in spacing), np.asarray(center_world),
        {
            **audit,
            "affine": affine.tolist(),
            "axis_aligned": bool(np.all(max_alignment >= 0.999)),
            "expected_source_axcodes": EXPECTED_SOURCE_AXCODES,
            "matches_expected_source_axcodes": audit["axcodes"] == EXPECTED_SOURCE_AXCODES,
            "source_original_shape": list(original_shape),
            "source_volume_selection": volume_selection,
        },
    )


def resample_hu_gpu(
    hu_xyz: np.ndarray,
    source_affine: np.ndarray,
    source_shape_xyz: tuple[int, int, int],
    center_world: np.ndarray,
    config: Stage1CacheConfig,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    size = config.target_size
    target_affine = target_lps_affine(center_world, size, config.spacing_mm)
    mapping = (
        _index_to_norm(source_shape_xyz)
        @ np.linalg.inv(source_affine)
        @ target_affine
        @ _norm_to_index((size, size, size))
    )
    theta = torch.tensor(mapping[:3], dtype=torch.float32, device=device)[None]
    grid = F.affine_grid(theta, (1, 1, size, size, size), align_corners=True)
    hu_zyx = np.ascontiguousarray(hu_xyz.transpose(2, 1, 0), dtype=np.float32)
    source = torch.from_numpy(hu_zyx).to(device=device)[None, None]
    padding = float(config.padding_hu)
    output = F.grid_sample(
        source - padding,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ) + padding
    hu_dhw = (
        output[0, 0].flip(0).round()
        .clamp(np.iinfo(np.int16).min, np.iinfo(np.int16).max)
        .to(torch.int16).cpu().numpy()
    )
    return np.ascontiguousarray(hu_dhw), target_affine


def axial_occupied_range(hu_dhw: np.ndarray, config: Stage1CacheConfig) -> tuple[int, int]:
    fractions = (hu_dhw > config.occupied_threshold_hu).mean(axis=(1, 2))
    occupied = np.flatnonzero(fractions >= config.occupied_min_fraction)
    if occupied.size == 0:
        return 0, int(hu_dhw.shape[0])
    return (
        max(0, int(occupied[0]) - config.occupied_margin_slices),
        min(int(hu_dhw.shape[0]), int(occupied[-1]) + 1 + config.occupied_margin_slices),
    )


def _valid_cache(path: Path, case: NlstCase, config: Stage1CacheConfig):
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
            dataset = handle["hu_axial"]
            if (
                dataset.shape != (config.target_size,) * 3
                or dataset.dtype != np.dtype(np.int16)
                or dataset.chunks != (1, config.target_size, config.target_size)
                or dataset.compression != "lzf"
            ):
                return False, None
            return True, metadata
    except Exception:
        return False, None


def _write_cache(
    path: Path, hu_dhw: np.ndarray, metadata: Mapping[str, Any], config: Stage1CacheConfig
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as temporary_handle:
        temporary = Path(temporary_handle.name)
    try:
        with h5py.File(temporary, "w", libver="latest") as handle:
            handle.create_dataset(
                "hu_axial", data=hu_dhw,
                chunks=(1, config.target_size, config.target_size),
                compression="lzf", shuffle=True, fletcher32=True,
            )
            handle.attrs["preprocess_version"] = PREPROCESS_VERSION
            handle.attrs["volume_layout"] = "DHW"
            handle.attrs["storage_layout"] = "AXIAL_SLICE_FIRST"
            handle.attrs["dhw_axis_directions"] = json.dumps(DHW_AXIS_DIRECTIONS)
            handle.attrs["metadata_json"] = json.dumps(metadata, separators=(",", ":"))
            handle.flush()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def process_case(
    case: NlstCase, *, output_root: Path, config: Stage1CacheConfig,
    device: torch.device, overwrite: bool = False,
) -> tuple[dict[str, Any], str, Path]:
    path = _cache_path(output_root, case)
    if not overwrite:
        valid, metadata = _valid_cache(path, case, config)
        if valid and metadata is not None:
            return metadata, "cached", path
    hu, affine, shape, spacing, center, audit = _load_hu(case, config)
    hu_dhw, target_affine = resample_hu_gpu(
        hu, affine, shape, center, config, device
    )
    axial_start, axial_stop = axial_occupied_range(hu_dhw, config)
    metadata = {
        "preprocess_version": PREPROCESS_VERSION,
        "config": asdict(config),
        "study_id": case.study_id,
        "patient_id": case.patient_id,
        "split": "all",
        "cache_relative_path": str(path.relative_to(output_root)),
        **_source_identity(case),
        "source_axcodes": audit["axcodes"],
        "source_shape_xyz": list(shape),
        "source_spacing_xyz": list(spacing),
        "source_geometry_audit": audit,
        "semantic_orientation": "dcm2niix_header_patient_space",
        "target_xyz_affine": target_affine.tolist(),
        "output_shape_dhw": list(hu_dhw.shape),
        "dhw_axis_directions": list(DHW_AXIS_DIRECTIONS),
        "occupied_ranges": {"axial": [axial_start, axial_stop]},
        "center_shift_mm": [0.0, 0.0, 0.0],
        "center_mode": "source_physical_fov_center_no_segmentation",
        "hu_min": int(hu_dhw.min()),
        "hu_max": int(hu_dhw.max()),
    }
    _write_cache(path, hu_dhw, metadata, config)
    valid, checked = _valid_cache(path, case, config)
    if not valid or checked is None:
        raise RuntimeError(f"post-write validation failed: {path}")
    return checked, "written", path


def manifest_row(metadata: Mapping[str, Any], cache_size: int) -> dict[str, Any]:
    shape = metadata["output_shape_dhw"]
    axial = metadata["occupied_ranges"]["axial"]
    return {
        "study_id": metadata["study_id"], "patient_id": metadata["patient_id"],
        "hu_path": metadata["cache_relative_path"], "split": "all",
        "volume_layout": "DHW", "d": shape[0], "h": shape[1], "w": shape[2],
        "axial_start": axial[0], "axial_stop": axial[1], "qc_pass": "true",
        "preprocess_version": PREPROCESS_VERSION,
        "source_image": metadata["source_image"],
        "source_axcodes": metadata["source_axcodes"],
        "source_shape_xyz": json.dumps(metadata["source_shape_xyz"]),
        "source_spacing_xyz": json.dumps(metadata["source_spacing_xyz"]),
        "output_spacing_mm": metadata["config"]["spacing_mm"],
        "center_mode": metadata["center_mode"],
        "cache_file_size_bytes": int(cache_size),
    }


def run_worker(
    *, worker_rank: int, worker_world_size: int, image_root: Path,
    output_root: Path, config: Stage1CacheConfig,
) -> dict[str, Any]:
    if not 0 <= worker_rank < worker_world_size:
        raise ValueError("invalid worker rank")
    inventory_cases = load_inventory(image_root, output_root)
    total_cases = len(inventory_cases)
    cases = inventory_cases[worker_rank::worker_world_size]
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
    records = []
    bytes_total = 0
    for index, case in enumerate(cases, 1):
        try:
            metadata, status, path = process_case(
                case, output_root=output_root, config=config, device=device
            )
            size = path.stat().st_size
            bytes_total += size
            records.append({
                "status": status,
                "row": manifest_row(metadata, size),
                "cache_file_size_bytes": size,
            })
        except Exception as error:
            if isinstance(error, ExcludedNlstCase):
                records.append({
                    "status": "excluded", "study_id": case.study_id,
                    "patient_id": case.patient_id,
                    "source_image": str(case.image_path),
                    "reason": error.reason, "detail": error.detail,
                })
            else:
                records.append({
                    "status": "error", "study_id": case.study_id,
                    "source_image": str(case.image_path), "error": repr(error),
                    "traceback": traceback.format_exc(),
                })
        if index == 1 or index % 10 == 0 or index == len(cases):
            completed = sum(x["status"] in {"written", "cached"} for x in records)
            excluded = sum(x["status"] == "excluded" for x in records)
            errors = index - completed - excluded
            mean_mib = bytes_total / max(completed, 1) / 2**20
            estimate_tib = mean_mib * total_cases / 2**20
            print(
                f"worker={worker_rank}/{worker_world_size} progress={index}/{len(cases)} "
                f"excluded={excluded} errors={errors} mean_mib={mean_mib:.2f} "
                f"estimate_tib={estimate_tib:.3f}",
                flush=True,
            )
    parts = output_root / "manifests" / f"parts_parallel_w{worker_world_size:03d}"
    part = parts / f"rank{worker_rank:03d}.json"
    _atomic_json(part, records)
    return {
        "worker_rank": worker_rank, "cases": len(cases),
        "written": sum(x["status"] == "written" for x in records),
        "cached": sum(x["status"] == "cached" for x in records),
        "excluded": sum(x["status"] == "excluded" for x in records),
        "errors": sum(x["status"] == "error" for x in records),
        "bytes": bytes_total, "part": str(part),
    }


def merge_workers(
    *, worker_world_size: int, image_root: Path, output_root: Path,
    config: Stage1CacheConfig,
) -> dict[str, Any]:
    cases = load_inventory(image_root, output_root)
    parts = output_root / "manifests" / f"parts_parallel_w{worker_world_size:03d}"
    records = []
    for rank in range(worker_world_size):
        path = parts / f"rank{rank:03d}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        records.extend(json.loads(path.read_text(encoding="utf-8")))
    if len(records) != len(cases):
        raise ValueError(f"{len(records)} records for {len(cases)} NLST cases")
    rows = [x["row"] for x in records if x["status"] in {"written", "cached"}]
    rows.sort(key=lambda row: row["study_id"])
    ids = [row["study_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate NLST output study IDs")
    manifests = output_root / "manifests"
    with tempfile.NamedTemporaryFile(
        dir=manifests, prefix=".all.", suffix=".tmp", mode="w",
        newline="", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, manifests / "all.csv")
    errors = [x for x in records if x["status"] == "error"]
    exclusions = [x for x in records if x["status"] == "excluded"]
    total_bytes = sum(int(x.get("cache_file_size_bytes", 0)) for x in records)
    result = {
        "preprocess_version": PREPROCESS_VERSION,
        "worker_world_size": worker_world_size,
        "total": len(cases), "written": sum(x["status"] == "written" for x in records),
        "cached": sum(x["status"] == "cached" for x in records),
        "usable": len(rows), "excluded": len(exclusions),
        "errors": len(errors), "cache_bytes": total_bytes,
        "cache_tib": total_bytes / 2**40, "config": asdict(config),
    }
    _atomic_json(manifests / "summary.json", result)
    _atomic_json(manifests / "errors.json", errors)
    _atomic_json(manifests / "exclusions.json", exclusions)
    return result


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
        mode="w", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, path)
