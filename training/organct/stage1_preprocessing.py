"""Stage 1 CT-RATE preprocessing into a tri-plane chunked HU cache.

The cache keeps raw, resampled int16 HU and the aligned TotalSegmentator label
map in one atomic HDF5 file per study.  It deliberately does not window,
normalize, or materialize 2-D slices; those choices remain online Stage 1
augmentations.
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import h5py
import nibabel as nib
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


PREPROCESS_VERSION = "organct_stage1_hu_seg_h5_512_1mm_triplane_v1"
CANONICAL_PREPROCESS_VERSION = "organct_stage1_hu_h5_512_1mm_v1"
TARGET_AXCODES = ("L", "P", "S")
DHW_AXIS_DIRECTIONS = ("S_to_I", "A_to_P", "R_to_L")
PLANE_DATASETS = {
    "axial": ("hu_axial", "seg_axial", (0, 1, 2)),
    "coronal": ("hu_coronal", "seg_coronal", (1, 0, 2)),
    "sagittal": ("hu_sagittal", "seg_sagittal", (2, 0, 1)),
}
LUNG_LABELS = (10, 11, 12, 13, 14)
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
    "coronal_start",
    "coronal_stop",
    "sagittal_start",
    "sagittal_stop",
    "qc_pass",
    "preprocess_version",
    "source_image",
    "source_seg",
    "source_axcodes",
    "source_shape_xyz",
    "source_spacing_xyz",
    "output_spacing_mm",
    "center_shift_mm",
    "center_mode",
    "lung_margin_effective_mm",
)


@dataclass(frozen=True)
class Stage1CacheConfig:
    target_size: int = 512
    spacing_mm: float = 1.0
    chunk_size: int = 32
    padding_hu: float = -1024.0
    lung_margin_mm: float = 24.0
    occupied_threshold_hu: float = -900.0
    occupied_min_fraction: float = 0.01
    occupied_margin_slices: int = 2
    allow_affine_conflict: bool = False

    def validate(self) -> None:
        if self.target_size <= 0:
            raise ValueError("target_size must be positive")
        if self.spacing_mm <= 0:
            raise ValueError("spacing_mm must be positive")
        if self.chunk_size <= 0 or self.target_size % self.chunk_size:
            raise ValueError("chunk_size must be positive and divide target_size")
        if not 0 <= self.occupied_min_fraction <= 1:
            raise ValueError("occupied_min_fraction must be in [0, 1]")
        if self.occupied_margin_slices < 0:
            raise ValueError("occupied_margin_slices must be non-negative")
        if 2 * self.lung_margin_mm >= self.target_size * self.spacing_mm:
            raise ValueError("lung_margin_mm leaves no usable target field of view")


@dataclass(frozen=True)
class SourceCase:
    split: str
    relative_path: str
    image_path: Path
    seg_path: Path

    @property
    def study_id(self) -> str:
        name = self.image_path.name
        return name[:-7] if name.endswith(".nii.gz") else self.image_path.stem


@dataclass
class LoadedCase:
    case: SourceCase
    hu_xyz: np.ndarray
    seg_xyz: np.ndarray
    source_affine: np.ndarray
    source_axcodes: str
    source_shape_xyz: tuple[int, int, int]
    source_spacing_xyz: tuple[float, float, float]
    source_center_world: np.ndarray
    target_center_world: np.ndarray
    lung_bounds_world: tuple[np.ndarray, np.ndarray] | None
    lung_margin_effective_mm: np.ndarray | None
    center_shift_mm: np.ndarray
    center_mode: str
    source_image_stat: tuple[int, int]
    source_seg_stat: tuple[int, int]


def _affine_audit(image: nib.spatialimages.SpatialImage, path: Path) -> dict[str, object]:
    affine = np.asarray(image.affine, dtype=np.float64)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError(f"{path}: affine must be a finite 4x4 matrix")
    try:
        determinant = float(np.linalg.det(affine[:3, :3]))
    except np.linalg.LinAlgError as error:
        raise ValueError(f"{path}: affine decomposition failed") from error
    if not np.isfinite(determinant) or abs(determinant) < 1e-8:
        raise ValueError(f"{path}: affine is singular")
    axcodes = nib.aff2axcodes(affine)
    if any(code is None for code in axcodes):
        raise ValueError(f"{path}: affine does not define three anatomical axes")
    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    conflict = bool(
        qcode
        and scode
        and not np.allclose(qform, sform, rtol=1e-5, atol=1e-4)
    )
    return {
        "affine": affine,
        "axcodes": "".join(str(code) for code in axcodes),
        "qform_code": int(qcode),
        "sform_code": int(scode),
        "qform_sform_conflict": conflict,
    }


def discover_cases(
    image_root: Path,
    seg_root: Path,
    split: str,
) -> tuple[list[SourceCase], dict[str, object]]:
    image_root = image_root.expanduser().resolve()
    seg_root = seg_root.expanduser().resolve()
    if not image_root.is_dir():
        raise NotADirectoryError(image_root)
    if not seg_root.is_dir():
        raise NotADirectoryError(seg_root)
    images = {
        str(path.relative_to(image_root)): path
        for path in image_root.rglob("*.nii.gz")
    }
    segmentations = {
        str(path.relative_to(seg_root)): path
        for path in seg_root.rglob("*.nii.gz")
    }
    matched = sorted(set(images) & set(segmentations))
    cases = [
        SourceCase(
            split=split,
            relative_path=relative,
            image_path=images[relative],
            seg_path=segmentations[relative],
        )
        for relative in matched
    ]
    audit = {
        "split": split,
        "image_root": str(image_root),
        "seg_root": str(seg_root),
        "image_count": len(images),
        "seg_count": len(segmentations),
        "matched_count": len(matched),
        "image_only": sorted(set(images) - set(segmentations)),
        "seg_only": sorted(set(segmentations) - set(images)),
    }
    return cases, audit


def balanced_partitions(
    cases: Sequence[SourceCase], world_size: int
) -> tuple[list[list[SourceCase]], list[int]]:
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    bins: list[list[SourceCase]] = [[] for _ in range(world_size)]
    costs = [0] * world_size
    sized = sorted(
        (
            case.image_path.stat().st_size + case.seg_path.stat().st_size,
            case.relative_path,
            case,
        )
        for case in cases
    )
    for size, _, case in reversed(sized):
        target = min(range(world_size), key=lambda index: (costs[index], index))
        bins[target].append(case)
        costs[target] += size
    for partition in bins:
        partition.sort(key=lambda case: (case.split, case.relative_path))
    return bins, costs


def balanced_shard(
    cases: Sequence[SourceCase], rank: int, world_size: int
) -> tuple[list[SourceCase], int]:
    bins, costs = balanced_partitions(cases, world_size)
    return bins[rank], costs[rank]


def _world_bounds_from_voxel_mask(mask: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    indices = np.where(mask)
    if len(indices[0]) == 0:
        raise ValueError("segmentation contains no lung labels 10..14")
    lower = np.array([int(axis.min()) for axis in indices], dtype=np.float64)
    upper = np.array([int(axis.max()) for axis in indices], dtype=np.float64)
    corners = np.array(list(itertools.product(*zip(lower, upper))), dtype=np.float64)
    world = nib.affines.apply_affine(affine, corners)
    return world.min(axis=0), world.max(axis=0)


def adjust_center_for_containment(
    source_center_world: Sequence[float],
    bounds_world: tuple[Sequence[float], Sequence[float]],
    *,
    field_of_view_mm: float,
    margin_mm: float,
) -> np.ndarray:
    center = np.asarray(source_center_world, dtype=np.float64).copy()
    lower = np.asarray(bounds_world[0], dtype=np.float64)
    upper = np.asarray(bounds_world[1], dtype=np.float64)
    extent = upper - lower
    if np.any(extent > field_of_view_mm + 1e-5):
        raise ValueError("lung bounds do not fit inside target field of view")
    # The requested margin is preferred, not a reason to reject an otherwise
    # usable study. For a very long but valid chest, relax it independently
    # per world axis to the largest symmetric margin that can fit.
    effective_margin = np.minimum(
        margin_mm,
        np.maximum(0.0, (field_of_view_mm - extent) / 2.0),
    )
    for axis in range(3):
        usable_half = field_of_view_mm / 2.0 - effective_margin[axis]
        if lower[axis] < center[axis] - usable_half:
            center[axis] = lower[axis] + usable_half
        if upper[axis] > center[axis] + usable_half:
            center[axis] = upper[axis] - usable_half
    return center


def effective_lung_margin_mm(
    bounds_world: tuple[Sequence[float], Sequence[float]],
    *,
    field_of_view_mm: float,
    requested_margin_mm: float,
) -> np.ndarray:
    lower = np.asarray(bounds_world[0], dtype=np.float64)
    upper = np.asarray(bounds_world[1], dtype=np.float64)
    extent = upper - lower
    if np.any(extent > field_of_view_mm + 1e-5):
        raise ValueError("lung bounds do not fit inside target field of view")
    return np.minimum(
        requested_margin_mm,
        np.maximum(0.0, (field_of_view_mm - extent) / 2.0),
    )


def target_lps_affine(
    center_world: Sequence[float], target_size: int, spacing_mm: float
) -> np.ndarray:
    basis = np.diag((-spacing_mm, -spacing_mm, spacing_mm))
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = basis
    center_index = np.full(3, (target_size - 1) / 2.0, dtype=np.float64)
    affine[:3, 3] = np.asarray(center_world, dtype=np.float64) - basis @ center_index
    if nib.aff2axcodes(affine) != TARGET_AXCODES:
        raise RuntimeError("internal error: target affine is not LPS")
    return affine


def _load_pair(case: SourceCase, config: Stage1CacheConfig) -> LoadedCase:
    image = nib.load(case.image_path)
    segmentation = nib.load(case.seg_path)
    if len(image.shape) != 3 or len(segmentation.shape) != 3:
        raise ValueError(f"{case.study_id}: CT and segmentation must be 3-D")
    image_audit = _affine_audit(image, case.image_path)
    seg_audit = _affine_audit(segmentation, case.seg_path)
    if (
        image_audit["qform_sform_conflict"]
        or seg_audit["qform_sform_conflict"]
    ) and not config.allow_affine_conflict:
        raise ValueError(f"{case.study_id}: qform and sform disagree")
    if image.shape != segmentation.shape:
        raise ValueError(
            f"{case.study_id}: CT shape {image.shape} != seg shape {segmentation.shape}"
        )
    source_affine = np.asarray(image.affine, dtype=np.float64)
    if not np.allclose(source_affine, segmentation.affine, rtol=1e-5, atol=1e-4):
        raise ValueError(f"{case.study_id}: CT and seg affines differ")

    hu_xyz = np.asanyarray(image.dataobj)
    seg_xyz = np.asanyarray(segmentation.dataobj)
    if not np.issubdtype(hu_xyz.dtype, np.number):
        raise ValueError(f"{case.study_id}: CT dtype {hu_xyz.dtype} is not numeric")
    if np.issubdtype(hu_xyz.dtype, np.floating) and not np.isfinite(hu_xyz).all():
        raise ValueError(f"{case.study_id}: CT contains non-finite values")
    if not np.issubdtype(seg_xyz.dtype, np.integer):
        if not np.isfinite(seg_xyz).all() or not np.allclose(seg_xyz, np.rint(seg_xyz), atol=1e-4):
            raise ValueError(f"{case.study_id}: segmentation is not integer-valued")
        seg_xyz = np.rint(seg_xyz)
    if int(seg_xyz.min(initial=0)) < 0 or int(seg_xyz.max(initial=0)) > 255:
        raise ValueError(f"{case.study_id}: segmentation labels do not fit uint8")
    seg_xyz = np.asarray(seg_xyz, dtype=np.uint8)

    source_center_index = (np.asarray(image.shape, dtype=np.float64) - 1.0) / 2.0
    source_center_world = nib.affines.apply_affine(source_affine, source_center_index)
    lung_mask = (seg_xyz >= min(LUNG_LABELS)) & (seg_xyz <= max(LUNG_LABELS))
    if np.any(lung_mask):
        lung_bounds = _world_bounds_from_voxel_mask(lung_mask, source_affine)
        target_center_world = adjust_center_for_containment(
            source_center_world,
            lung_bounds,
            field_of_view_mm=config.target_size * config.spacing_mm,
            margin_mm=config.lung_margin_mm,
        )
        lung_margin_effective = effective_lung_margin_mm(
            lung_bounds,
            field_of_view_mm=config.target_size * config.spacing_mm,
            requested_margin_mm=config.lung_margin_mm,
        )
    else:
        # Stage 1 is deliberately non-organ-specific. CT-RATE includes valid
        # head/head-neck studies whose TotalSegmentator maps contain brain and
        # skull but no lung lobes. Keep their native FOV center and record that
        # the optional lung-containment guard was unavailable.
        lung_bounds = None
        target_center_world = np.asarray(source_center_world).copy()
        lung_margin_effective = None
    shift = target_center_world - source_center_world
    if lung_bounds is None:
        center_mode = "source_fov_center_no_lung"
    else:
        center_mode = (
            "source_fov_center"
            if np.allclose(shift, 0, atol=1e-4)
            else "source_center_lung_guard"
        )
    image_stat = case.image_path.stat()
    seg_stat = case.seg_path.stat()
    return LoadedCase(
        case=case,
        hu_xyz=hu_xyz,
        seg_xyz=seg_xyz,
        source_affine=source_affine,
        source_axcodes=str(image_audit["axcodes"]),
        source_shape_xyz=tuple(int(value) for value in image.shape),
        source_spacing_xyz=tuple(
            float(value) for value in nib.affines.voxel_sizes(source_affine)
        ),
        source_center_world=np.asarray(source_center_world),
        target_center_world=np.asarray(target_center_world),
        lung_bounds_world=lung_bounds,
        lung_margin_effective_mm=(
            np.asarray(lung_margin_effective)
            if lung_margin_effective is not None
            else None
        ),
        center_shift_mm=np.asarray(shift),
        center_mode=center_mode,
        source_image_stat=(int(image_stat.st_size), int(image_stat.st_mtime_ns)),
        source_seg_stat=(int(seg_stat.st_size), int(seg_stat.st_mtime_ns)),
    )


def _norm_to_index(shape_xyz: Sequence[int]) -> np.ndarray:
    shape = np.asarray(shape_xyz, dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.diag((shape - 1.0) / 2.0)
    matrix[:3, 3] = (shape - 1.0) / 2.0
    return matrix


def _index_to_norm(shape_xyz: Sequence[int]) -> np.ndarray:
    shape = np.asarray(shape_xyz, dtype=np.float64)
    if np.any(shape <= 1):
        raise ValueError(f"cannot normalize degenerate source shape {tuple(shape_xyz)}")
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.diag(2.0 / (shape - 1.0))
    matrix[:3, 3] = -1.0
    return matrix


def resample_pair_gpu(
    loaded: LoadedCase,
    config: Stage1CacheConfig,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    size = config.target_size
    target_affine = target_lps_affine(
        loaded.target_center_world, size, config.spacing_mm
    )
    target_shape_xyz = (size, size, size)
    mapping = (
        _index_to_norm(loaded.source_shape_xyz)
        @ np.linalg.inv(loaded.source_affine)
        @ target_affine
        @ _norm_to_index(target_shape_xyz)
    )
    theta = torch.tensor(mapping[:3], dtype=torch.float32, device=device)[None]
    grid = F.affine_grid(theta, (1, 1, size, size, size), align_corners=True)

    hu_zyx = np.ascontiguousarray(loaded.hu_xyz.transpose(2, 1, 0), dtype=np.float32)
    hu_tensor = torch.from_numpy(hu_zyx).to(device=device, non_blocking=False)[None, None]
    padding = float(config.padding_hu)
    hu_resampled = F.grid_sample(
        hu_tensor - padding,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ) + padding
    # Flip target Z (I->S) into D (S->I). H and W remain A->P and R->L.
    hu_dhw = (
        hu_resampled[0, 0]
        .flip(0)
        .round()
        .clamp(np.iinfo(np.int16).min, np.iinfo(np.int16).max)
        .to(torch.int16)
        .cpu()
        .numpy()
    )
    del hu_tensor, hu_resampled

    seg_zyx = np.ascontiguousarray(loaded.seg_xyz.transpose(2, 1, 0), dtype=np.float32)
    seg_tensor = torch.from_numpy(seg_zyx).to(device=device, non_blocking=False)[None, None]
    seg_dhw = (
        F.grid_sample(
            seg_tensor,
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )[0, 0]
        .flip(0)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    return (
        np.ascontiguousarray(hu_dhw),
        np.ascontiguousarray(seg_dhw),
        target_affine,
    )


def compute_occupied_ranges(
    hu_dhw: np.ndarray,
    *,
    threshold_hu: float,
    min_fraction: float,
    margin_slices: int,
) -> dict[str, tuple[int, int]]:
    body = np.asarray(hu_dhw) > threshold_hu
    ranges: dict[str, tuple[int, int]] = {}
    for plane, axis in (("axial", 0), ("coronal", 1), ("sagittal", 2)):
        other_axes = tuple(index for index in range(3) if index != axis)
        fractions = body.mean(axis=other_axes)
        occupied = np.flatnonzero(fractions >= min_fraction)
        if occupied.size == 0:
            ranges[plane] = (0, int(body.shape[axis]))
            continue
        start = max(0, int(occupied[0]) - margin_slices)
        stop = min(int(body.shape[axis]), int(occupied[-1]) + 1 + margin_slices)
        ranges[plane] = (start, stop)
    return ranges


def output_path_for_case(output_root: Path, case: SourceCase) -> Path:
    relative = Path(case.relative_path)
    name = relative.name[:-7] + ".h5"
    return output_root / "cases" / case.split / relative.parent / name


def _metadata_matches_source(
    metadata: Mapping[str, object],
    case: SourceCase,
    config: Stage1CacheConfig,
    *,
    preprocess_version: str = PREPROCESS_VERSION,
) -> bool:
    image_stat = case.image_path.stat()
    seg_stat = case.seg_path.stat()
    return (
        metadata.get("preprocess_version") == preprocess_version
        and metadata.get("config") == asdict(config)
        and metadata.get("source_image") == str(case.image_path.resolve())
        and metadata.get("source_seg") == str(case.seg_path.resolve())
        and metadata.get("source_image_size") == int(image_stat.st_size)
        and metadata.get("source_image_mtime_ns") == int(image_stat.st_mtime_ns)
        and metadata.get("source_seg_size") == int(seg_stat.st_size)
        and metadata.get("source_seg_mtime_ns") == int(seg_stat.st_mtime_ns)
    )


def cache_is_valid(path: Path, case: SourceCase, config: Stage1CacheConfig) -> tuple[bool, dict[str, object] | None]:
    if not path.is_file():
        return False, None
    try:
        with h5py.File(path, "r") as handle:
            expected_keys = {
                dataset_name
                for hu_name, seg_name, _ in PLANE_DATASETS.values()
                for dataset_name in (hu_name, seg_name)
            }
            if set(handle.keys()) != expected_keys:
                return False, None
            metadata = json.loads(str(handle.attrs["metadata_json"]))
            if not _metadata_matches_source(metadata, case, config):
                return False, None
            expected = (config.target_size,) * 3
            expected_chunks = (1, config.target_size, config.target_size)
            for hu_name, seg_name, _ in PLANE_DATASETS.values():
                hu = handle[hu_name]
                seg = handle[seg_name]
                if (
                    hu.shape != expected
                    or seg.shape != expected
                    or hu.dtype != np.dtype(np.int16)
                    or seg.dtype != np.dtype(np.uint8)
                    or hu.chunks != expected_chunks
                    or seg.chunks != expected_chunks
                    or hu.compression != "lzf"
                    or seg.compression != "lzf"
                    or not hu.fletcher32
                    or not seg.fletcher32
                ):
                    return False, None
        return True, metadata
    except Exception:
        return False, None


def _load_reusable_canonical(
    path: Path,
    case: SourceCase,
    config: Stage1CacheConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]] | None:
    """Load a completed v1 cubic cache when its source identity still matches."""

    if not path.is_file():
        return None
    try:
        with h5py.File(path, "r") as handle:
            if set(handle.keys()) != {"hu", "seg"}:
                return None
            metadata = json.loads(str(handle.attrs["metadata_json"]))
            if not _metadata_matches_source(
                metadata,
                case,
                config,
                preprocess_version=CANONICAL_PREPROCESS_VERSION,
            ):
                return None
            expected = (config.target_size,) * 3
            hu = handle["hu"]
            seg = handle["seg"]
            if (
                hu.shape != expected
                or seg.shape != expected
                or hu.dtype != np.dtype(np.int16)
                or seg.dtype != np.dtype(np.uint8)
                or hu.chunks != (config.chunk_size,) * 3
                or seg.chunks != (config.chunk_size,) * 3
                or hu.compression != "lzf"
                or seg.compression != "lzf"
                or not hu.fletcher32
                or not seg.fletcher32
            ):
                return None
            return np.asarray(hu), np.asarray(seg), metadata
    except Exception:
        return None


def _atomic_write_h5(
    path: Path,
    hu_dhw: np.ndarray,
    seg_dhw: np.ndarray,
    metadata: Mapping[str, object],
    config: Stage1CacheConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with h5py.File(temporary_path, "w", libver="latest") as handle:
            options = {
                "chunks": (1, config.target_size, config.target_size),
                "compression": "lzf",
                "shuffle": True,
                "fletcher32": True,
            }
            for hu_name, seg_name, permutation in PLANE_DATASETS.values():
                handle.create_dataset(
                    hu_name,
                    data=hu_dhw.transpose(permutation),
                    **options,
                )
                handle.create_dataset(
                    seg_name,
                    data=seg_dhw.transpose(permutation),
                    **options,
                )
            handle.attrs["preprocess_version"] = PREPROCESS_VERSION
            handle.attrs["volume_layout"] = "DHW"
            handle.attrs["storage_layout"] = "TRIPLANE_SLICE_FIRST"
            handle.attrs["dhw_axis_directions"] = json.dumps(DHW_AXIS_DIRECTIONS)
            handle.attrs["metadata_json"] = json.dumps(metadata, separators=(",", ":"))
            handle.flush()
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _manifest_row(metadata: Mapping[str, object]) -> dict[str, object]:
    ranges = metadata["occupied_ranges"]
    shape = metadata["output_shape_dhw"]
    return {
        "study_id": metadata["study_id"],
        "hu_path": metadata["cache_relative_path"],
        "seg_path": metadata["cache_relative_path"],
        "split": metadata["split"],
        "volume_layout": "DHW",
        "d": shape[0],
        "h": shape[1],
        "w": shape[2],
        "axial_start": ranges["axial"][0],
        "axial_stop": ranges["axial"][1],
        "coronal_start": ranges["coronal"][0],
        "coronal_stop": ranges["coronal"][1],
        "sagittal_start": ranges["sagittal"][0],
        "sagittal_stop": ranges["sagittal"][1],
        "qc_pass": "true",
        "preprocess_version": metadata["preprocess_version"],
        "source_image": metadata["source_image"],
        "source_seg": metadata["source_seg"],
        "source_axcodes": metadata["source_axcodes"],
        "source_shape_xyz": json.dumps(metadata["source_shape_xyz"]),
        "source_spacing_xyz": json.dumps(metadata["source_spacing_xyz"]),
        "output_spacing_mm": metadata["config"]["spacing_mm"],
        "center_shift_mm": json.dumps(metadata["center_shift_mm"]),
        "center_mode": metadata["center_mode"],
        "lung_margin_effective_mm": json.dumps(
            metadata["lung_margin_effective_mm"]
        ),
    }


def process_case(
    case: SourceCase,
    output_root: Path,
    config: Stage1CacheConfig,
    device: torch.device,
    *,
    overwrite: bool,
    reuse_canonical_root: Path | None = None,
) -> tuple[dict[str, object], str]:
    output_path = output_path_for_case(output_root, case)
    if not overwrite:
        valid, metadata = cache_is_valid(output_path, case, config)
        if valid and metadata is not None:
            return metadata, "cached"

    if reuse_canonical_root is not None:
        reusable_path = output_path_for_case(reuse_canonical_root, case)
        reusable = _load_reusable_canonical(reusable_path, case, config)
        if reusable is not None:
            hu_dhw, seg_dhw, previous_metadata = reusable
            metadata = dict(previous_metadata)
            metadata.update(
                {
                    "preprocess_version": PREPROCESS_VERSION,
                    "cache_relative_path": str(output_path.relative_to(output_root)),
                    "storage_layout": "TRIPLANE_SLICE_FIRST",
                    "reused_canonical_path": str(reusable_path),
                    "reused_canonical_version": CANONICAL_PREPROCESS_VERSION,
                }
            )
            _atomic_write_h5(output_path, hu_dhw, seg_dhw, metadata, config)
            valid, checked = cache_is_valid(output_path, case, config)
            if not valid or checked is None:
                raise RuntimeError(
                    f"post-conversion cache validation failed: {output_path}"
                )
            return checked, "converted"

    loaded = _load_pair(case, config)
    hu_dhw, seg_dhw, target_affine = resample_pair_gpu(loaded, config, device)
    if hu_dhw.dtype != np.int16 or seg_dhw.dtype != np.uint8:
        raise RuntimeError("internal error: incorrect cache dtypes")
    if loaded.lung_bounds_world is not None and not np.any(
        (seg_dhw >= min(LUNG_LABELS)) & (seg_dhw <= max(LUNG_LABELS))
    ):
        raise ValueError(f"{case.study_id}: lung labels disappeared after resampling")
    ranges = compute_occupied_ranges(
        hu_dhw,
        threshold_hu=config.occupied_threshold_hu,
        min_fraction=config.occupied_min_fraction,
        margin_slices=config.occupied_margin_slices,
    )
    metadata: dict[str, object] = {
        "preprocess_version": PREPROCESS_VERSION,
        "config": asdict(config),
        "study_id": case.study_id,
        "split": case.split,
        "relative_path": case.relative_path,
        "cache_relative_path": str(output_path.relative_to(output_root)),
        "source_image": str(case.image_path.resolve()),
        "source_seg": str(case.seg_path.resolve()),
        "source_image_size": loaded.source_image_stat[0],
        "source_image_mtime_ns": loaded.source_image_stat[1],
        "source_seg_size": loaded.source_seg_stat[0],
        "source_seg_mtime_ns": loaded.source_seg_stat[1],
        "source_axcodes": loaded.source_axcodes,
        "source_shape_xyz": list(loaded.source_shape_xyz),
        "source_spacing_xyz": list(loaded.source_spacing_xyz),
        "source_affine": loaded.source_affine.tolist(),
        "source_center_world": loaded.source_center_world.tolist(),
        "target_center_world": loaded.target_center_world.tolist(),
        "center_shift_mm": loaded.center_shift_mm.tolist(),
        "center_mode": loaded.center_mode,
        "lung_bounds_world": (
            [
                loaded.lung_bounds_world[0].tolist(),
                loaded.lung_bounds_world[1].tolist(),
            ]
            if loaded.lung_bounds_world is not None
            else None
        ),
        "lung_margin_effective_mm": (
            loaded.lung_margin_effective_mm.tolist()
            if loaded.lung_margin_effective_mm is not None
            else None
        ),
        "target_xyz_affine": target_affine.tolist(),
        "output_shape_dhw": list(hu_dhw.shape),
        "volume_layout": "DHW",
        "storage_layout": "TRIPLANE_SLICE_FIRST",
        "dhw_axis_directions": list(DHW_AXIS_DIRECTIONS),
        "occupied_ranges": {key: list(value) for key, value in ranges.items()},
        "hu_min": int(hu_dhw.min()),
        "hu_max": int(hu_dhw.max()),
        "seg_label_count": int(np.unique(seg_dhw).size),
    }
    _atomic_write_h5(output_path, hu_dhw, seg_dhw, metadata, config)
    valid, checked = cache_is_valid(output_path, case, config)
    if not valid or checked is None:
        raise RuntimeError(f"post-write cache validation failed: {output_path}")
    return checked, "written"


def _atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", mode="w", encoding="utf-8", delete=False
    ) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def _read_manifest_rows(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_manifests(
    output_root: Path,
    rank_parts: Sequence[Mapping[str, object]],
    *,
    retry_base_summary: Mapping[str, object] | None = None,
) -> dict[str, object]:
    successful_statuses = {"cached", "converted", "written"}
    new_rows = [
        _manifest_row(item["metadata"])
        for item in rank_parts
        if item.get("status") in successful_statuses
    ]
    manifests = output_root / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    if retry_base_summary is None:
        rows = new_rows
    else:
        existing_rows = _read_manifest_rows(manifests / "all.csv")
        rows_by_key = {
            (str(row["split"]), str(row["study_id"])): row
            for row in existing_rows
        }
        for row in new_rows:
            rows_by_key[(str(row["split"]), str(row["study_id"]))] = row
        rows = list(rows_by_key.values())
    rows.sort(key=lambda row: (str(row["split"]), str(row["study_id"])))
    for split in ("train", "valid"):
        split_rows = [row for row in rows if row["split"] == split]
        with (manifests / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(split_rows)
    with (manifests / "all.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    failures = [item for item in rank_parts if item.get("status") == "error"]
    status_counts = {
        status: sum(item.get("status") == status for item in rank_parts)
        for status in ("written", "converted", "cached")
    }
    if retry_base_summary is None:
        summary = {
            "preprocess_version": PREPROCESS_VERSION,
            "total": len(rank_parts),
            **status_counts,
            "errors": len(failures),
            "train_rows": sum(row["split"] == "train" for row in rows),
            "valid_rows": sum(row["split"] == "valid" for row in rows),
            "failures": failures,
        }
    else:
        summary = {
            "preprocess_version": PREPROCESS_VERSION,
            "total": int(retry_base_summary["total"]),
            "written": int(retry_base_summary["written"])
            + status_counts["written"],
            "converted": int(retry_base_summary["converted"])
            + status_counts["converted"],
            "cached": int(retry_base_summary["cached"])
            + status_counts["cached"],
            "errors": len(failures),
            "train_rows": sum(row["split"] == "train" for row in rows),
            "valid_rows": sum(row["split"] == "valid" for row in rows),
            "failures": failures,
            "retry": {
                "selected": len(rank_parts),
                **status_counts,
                "errors": len(failures),
            },
        }
    _atomic_write_json(manifests / "summary.json", summary)
    return summary


def run_distributed_preprocessing(args) -> dict[str, object] | None:
    config = Stage1CacheConfig(
        target_size=args.target_size,
        spacing_mm=args.spacing_mm,
        chunk_size=args.chunk_size,
        padding_hu=args.padding_hu,
        lung_margin_mm=args.lung_margin_mm,
        occupied_threshold_hu=args.occupied_threshold_hu,
        occupied_min_fraction=args.occupied_min_fraction,
        occupied_margin_slices=args.occupied_margin_slices,
        allow_affine_conflict=args.allow_affine_conflict,
    )
    config.validate()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    reuse_canonical_root = (
        args.reuse_canonical_root.expanduser().resolve()
        if args.reuse_canonical_root is not None
        else None
    )

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not torch.cuda.is_available():
        raise RuntimeError("Stage 1 preprocessing requires CUDA")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(
            "nccl",
            timeout=timedelta(hours=24),
            device_id=device,
        )

    # NFS tree discovery and 100k source stat calls are intentionally done once
    # on rank 0. Broadcasting the deterministic partitions is far cheaper than
    # making every GPU rank repeat the metadata walk.
    payload: list[object] = [None]
    if rank == 0:
        train_cases, train_audit = discover_cases(
            args.train_image_root, args.train_seg_root, "train"
        )
        valid_cases, valid_audit = discover_cases(
            args.valid_image_root, args.valid_seg_root, "valid"
        )
        retry_base_summary = None
        if args.retry_failures_from is not None:
            retry_path = args.retry_failures_from.expanduser().resolve()
            with retry_path.open(encoding="utf-8") as handle:
                retry_base_summary = json.load(handle)
            if retry_base_summary.get("preprocess_version") != PREPROCESS_VERSION:
                raise ValueError(
                    "retry summary preprocess_version does not match current code"
                )
            retry_keys = {
                (str(item["split"]), str(item["relative_path"]))
                for item in retry_base_summary["failures"]
            }
            discovered = {
                (case.split, case.relative_path): case
                for case in train_cases + valid_cases
            }
            missing = retry_keys - set(discovered)
            if missing:
                raise RuntimeError(
                    f"{len(missing)} retry cases were not found in the source roots"
                )
            train_cases = [
                discovered[key]
                for key in sorted(retry_keys)
                if key[0] == "train"
            ]
            valid_cases = [
                discovered[key]
                for key in sorted(retry_keys)
                if key[0] == "valid"
            ]
        if args.max_cases_per_split is not None:
            if retry_base_summary is not None:
                raise ValueError(
                    "--max-cases-per-split cannot be combined with "
                    "--retry-failures-from"
                )
            train_cases = train_cases[: args.max_cases_per_split]
            valid_cases = valid_cases[: args.max_cases_per_split]
        all_cases = train_cases + valid_cases
        study_ids = [case.study_id for case in all_cases]
        if len(study_ids) != len(set(study_ids)):
            raise RuntimeError("duplicate study_id values discovered")
        partitions, partition_costs = balanced_partitions(all_cases, world_size)
        payload[0] = {
            "partitions": partitions,
            "partition_costs": partition_costs,
            "train_audit": train_audit,
            "valid_audit": valid_audit,
            "selected_cases": len(all_cases),
            "retry_base_summary": retry_base_summary,
        }
    if world_size > 1:
        dist.broadcast_object_list(payload, src=0, device=device)
    shared = payload[0]
    if not isinstance(shared, Mapping):
        raise RuntimeError("rank 0 did not broadcast preprocessing discovery")
    local_cases = list(shared["partitions"][rank])
    local_bytes = int(shared["partition_costs"][rank])
    train_audit = shared["train_audit"]
    valid_audit = shared["valid_audit"]
    selected_cases = int(shared["selected_cases"])
    retry_base_summary = shared["retry_base_summary"]
    print(
        f"rank={rank} device={device} cases={len(local_cases)} "
        f"compressed_input_gib={local_bytes / 2**30:.2f}",
        flush=True,
    )

    results: list[dict[str, object]] = []
    started = time.perf_counter()
    for index, case in enumerate(local_cases, start=1):
        case_started = time.perf_counter()
        try:
            metadata, status = process_case(
                case,
                output_root,
                config,
                device,
                overwrite=args.overwrite,
                reuse_canonical_root=reuse_canonical_root,
            )
            result = {"status": status, "metadata": metadata}
        except Exception as error:
            result = {
                "status": "error",
                "split": case.split,
                "study_id": case.study_id,
                "relative_path": case.relative_path,
                "source_image": str(case.image_path),
                "source_seg": str(case.seg_path),
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        results.append(result)
        if index % args.log_every == 0 or index == len(local_cases):
            elapsed = time.perf_counter() - started
            errors = sum(item["status"] == "error" for item in results)
            print(
                f"rank={rank} progress={index}/{len(local_cases)} "
                f"last_s={time.perf_counter() - case_started:.2f} "
                f"rate_cases_per_min={index / max(elapsed, 1e-6) * 60:.2f} errors={errors}",
                flush=True,
            )
    state_dir = output_root / (
        "_state_retry" if retry_base_summary is not None else "_state"
    )
    _atomic_write_json(state_dir / f"rank_{rank:03d}.json", results)

    if world_size > 1:
        dist.barrier()
    summary = None
    if rank == 0:
        all_results: list[dict[str, object]] = []
        for other_rank in range(world_size):
            with (state_dir / f"rank_{other_rank:03d}.json").open(encoding="utf-8") as handle:
                all_results.extend(json.load(handle))
        discovery = {
            "preprocess_version": PREPROCESS_VERSION,
            "config": asdict(config),
            "train": train_audit,
            "valid": valid_audit,
            "world_size": world_size,
            "selected_cases": selected_cases,
            "reuse_canonical_root": (
                str(reuse_canonical_root)
                if reuse_canonical_root is not None
                else None
            ),
        }
        discovery_name = (
            "retry_discovery.json"
            if retry_base_summary is not None
            else "discovery.json"
        )
        _atomic_write_json(output_root / "manifests" / discovery_name, discovery)
        if retry_base_summary is not None:
            before_retry = output_root / "manifests" / "summary.before_retry.json"
            if not before_retry.exists():
                _atomic_write_json(before_retry, retry_base_summary)
        summary = write_manifests(
            output_root,
            all_results,
            retry_base_summary=retry_base_summary,
        )
        print(json.dumps(summary, indent=2), flush=True)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    return summary
