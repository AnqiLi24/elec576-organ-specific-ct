"""RAD-ChestCT H5 preprocessing with slice-thickness geometry repair."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import h5py
import nibabel as nib
import numpy as np
import torch

from .radchest_h5_preprocessing import (
    MANIFEST_FIELDS,
    _apply_semantic_canonicalization,
    _manifest_row,
    _source_identity,
)
from .stage1_preprocessing import (
    DHW_AXIS_DIRECTIONS,
    LUNG_LABELS,
    LoadedCase,
    SourceCase,
    Stage1CacheConfig,
    _affine_audit,
    _world_bounds_from_voxel_mask,
    adjust_center_for_containment,
    compute_occupied_ranges,
    effective_lung_margin_mm,
    resample_pair_gpu,
)


PREPROCESS_VERSION = "organct_radchest_axial_hu_seg_h5_512_1mm_semantic_lps_geometryfix_v2"
FALLBACK_Z_SPACING_MM = 0.625
SUSPICIOUS_Z_SPACING_MM = 1.0


def load_radchest_pair_geometry_fixed(
    case: SourceCase, config: Stage1CacheConfig
) -> tuple[LoadedCase, dict[str, Any]]:
    image = nib.load(case.image_path)
    segmentation = nib.load(case.seg_path)
    if len(image.shape) != 3 or image.shape != segmentation.shape:
        raise ValueError(f"{case.study_id}: CT/seg must be aligned 3-D arrays")
    image_audit = _affine_audit(image, case.image_path)
    seg_audit = _affine_audit(segmentation, case.seg_path)
    if (image_audit["qform_sform_conflict"] or seg_audit["qform_sform_conflict"]) and not config.allow_affine_conflict:
        raise ValueError(f"{case.study_id}: qform and sform disagree")
    if not np.allclose(image.affine, segmentation.affine, rtol=1e-5, atol=1e-4):
        raise ValueError(f"{case.study_id}: CT and seg affines differ")

    original_affine = np.asarray(image.affine, dtype=np.float64)
    original_spacing = np.asarray(nib.affines.voxel_sizes(original_affine), dtype=np.float64)
    effective_affine = original_affine.copy()
    override = bool(original_spacing[2] >= SUSPICIOUS_Z_SPACING_MM)
    if override:
        direction = effective_affine[:3, 2]
        norm = float(np.linalg.norm(direction))
        if norm <= 0:
            raise ValueError(f"{case.study_id}: invalid Z affine vector")
        effective_affine[:3, 2] = direction / norm * FALLBACK_Z_SPACING_MM
    effective_spacing = np.asarray(nib.affines.voxel_sizes(effective_affine), dtype=np.float64)

    hu = np.asanyarray(image.dataobj)
    seg = np.asanyarray(segmentation.dataobj)
    if np.issubdtype(hu.dtype, np.floating) and not np.isfinite(hu).all():
        raise ValueError(f"{case.study_id}: CT contains non-finite values")
    if not np.issubdtype(seg.dtype, np.integer):
        if not np.isfinite(seg).all() or not np.allclose(seg, np.rint(seg), atol=1e-4):
            raise ValueError(f"{case.study_id}: segmentation is not integer-valued")
        seg = np.rint(seg)
    if int(seg.min(initial=0)) < 0 or int(seg.max(initial=0)) > 255:
        raise ValueError(f"{case.study_id}: segmentation labels do not fit uint8")
    seg = np.asarray(seg, dtype=np.uint8)

    center_index = (np.asarray(image.shape, dtype=np.float64) - 1.0) / 2.0
    source_center = nib.affines.apply_affine(effective_affine, center_index)
    lung_mask = np.isin(seg, LUNG_LABELS)
    if np.any(lung_mask):
        lung_bounds = _world_bounds_from_voxel_mask(lung_mask, effective_affine)
        target_center = adjust_center_for_containment(
            source_center,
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
        target_center = source_center.copy()
        effective_margin = None
    shift = target_center - source_center
    image_stat, seg_stat = case.image_path.stat(), case.seg_path.stat()
    loaded = LoadedCase(
        case=case,
        hu_xyz=hu,
        seg_xyz=seg,
        source_affine=effective_affine,
        source_axcodes=str(image_audit["axcodes"]),
        source_shape_xyz=tuple(int(value) for value in image.shape),
        source_spacing_xyz=tuple(float(value) for value in effective_spacing),
        source_center_world=np.asarray(source_center),
        target_center_world=np.asarray(target_center),
        lung_bounds_world=lung_bounds,
        lung_margin_effective_mm=effective_margin,
        center_shift_mm=np.asarray(shift),
        center_mode=("source_fov_center" if np.allclose(shift, 0, atol=1e-4) else "source_center_lung_guard"),
        source_image_stat=(int(image_stat.st_size), int(image_stat.st_mtime_ns)),
        source_seg_stat=(int(seg_stat.st_size), int(seg_stat.st_mtime_ns)),
    )
    geometry = {
        "original_spacing_xyz_mm": original_spacing.tolist(),
        "effective_spacing_xyz_mm": effective_spacing.tolist(),
        "z_spacing_overridden": override,
        "z_spacing_override_reason": (
            "header_uses_slice_thickness_in_dense_reconstruction"
            if override
            else None
        ),
        "fallback_z_spacing_mm": FALLBACK_Z_SPACING_MM if override else None,
    }
    return loaded, geometry


def _cache_path(output_root: Path, case: SourceCase) -> Path:
    return output_root / "cases" / case.split / f"{case.study_id}.h5"


def _valid_cache(path: Path, case: SourceCase, config: Stage1CacheConfig):
    if not path.is_file():
        return False, None
    try:
        with h5py.File(path, "r") as handle:
            metadata = json.loads(str(handle.attrs["metadata_json"]))
            expected = {"preprocess_version": PREPROCESS_VERSION, "config": asdict(config), **_source_identity(case)}
            if any(metadata.get(key) != value for key, value in expected.items()):
                return False, None
            for name, dtype in (("hu_axial", np.int16), ("seg_axial", np.uint8)):
                dataset = handle[name]
                if dataset.shape != (config.target_size,) * 3 or dataset.dtype != np.dtype(dtype):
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
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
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


def process_radchest_case_geometry_fixed(
    case: SourceCase,
    *,
    output_root: Path,
    config: Stage1CacheConfig,
    device: torch.device,
    overwrite: bool = False,
):
    path = _cache_path(output_root, case)
    if not overwrite:
        valid, metadata = _valid_cache(path, case, config)
        if valid and metadata is not None:
            return metadata, "cached"
    original, geometry = load_radchest_pair_geometry_fixed(case, config)
    loaded, semantic = _apply_semantic_canonicalization(original, config)
    hu_dhw, seg_dhw, target_affine = resample_pair_gpu(loaded, config, device)
    ranges = compute_occupied_ranges(
        hu_dhw,
        threshold_hu=config.occupied_threshold_hu,
        min_fraction=config.occupied_min_fraction,
        margin_slices=config.occupied_margin_slices,
    )
    metadata = {
        "preprocess_version": PREPROCESS_VERSION,
        "config": asdict(config),
        "study_id": case.study_id,
        "split": case.split,
        "cache_relative_path": str(path.relative_to(output_root)),
        **_source_identity(case),
        "source_axcodes": original.source_axcodes,
        "source_shape_xyz": list(original.source_shape_xyz),
        "source_spacing_xyz": list(original.source_spacing_xyz),
        "source_geometry_audit": geometry,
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


def manifest_row(metadata: Mapping[str, Any]) -> dict[str, Any]:
    row = _manifest_row(metadata)
    row["preprocess_version"] = PREPROCESS_VERSION
    return row
