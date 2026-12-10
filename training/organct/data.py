"""Dataset preparation helpers used by Organct training.

These are library functions rather than additional command-line entry points.
The public preprocessing CLI already emits the same slice tree and
``slices.csv`` for newly processed volumes.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .preprocessing import (
    CSV_FIELDS,
    DEFAULT_ORGAN_LABELS,
    infer_patient_id,
    write_slice_csv,
)


_SLICE_NAME = re.compile(
    r"^(?P<volume>.+)_(?P<axis>axial|coronal|sagittal)_(?P<index>\d+)\.npy$"
)


def _slice_identity(relative_path: Path) -> tuple[str, str, int]:
    if len(relative_path.parts) < 3:
        raise ValueError(
            f"expected axis/volume/file.npy, got {relative_path.as_posix()}"
        )
    axis, volume_id = relative_path.parts[0], relative_path.parts[1]
    match = _SLICE_NAME.match(relative_path.name)
    if match is None:
        raise ValueError(f"unexpected slice filename: {relative_path.name}")
    if match.group("axis") != axis or match.group("volume") != volume_id:
        raise ValueError(
            f"slice path and filename disagree: {relative_path.as_posix()}"
        )
    return axis, volume_id, int(match.group("index"))


def _load_2d(path: Path, kind: str) -> np.ndarray:
    array = np.squeeze(np.load(path, mmap_mode="r", allow_pickle=False))
    if array.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D {kind}, got {array.shape}")
    return np.asarray(array)


def iter_slice_organ_rows(
    image_root: Path | str,
    mask_root: Path | str,
    *,
    organ_labels: Sequence[int] = DEFAULT_ORGAN_LABELS,
    axes: Sequence[str] = ("axial", "coronal", "sagittal"),
    volume_ids: Sequence[str] | None = None,
    common_root: Path | str | None = None,
    min_organ_pixels: int = 1,
    image_black_value: float = -1.0,
    max_black_fraction: float = 0.999,
) -> Iterable[dict]:
    """Yield one training row per visible ``(slice, organ)`` pair.

    ``image_root`` and ``mask_root`` must contain matching paths of the form
    ``axis/volume_id/volume_id_axis_index.npy``. Invalid, constant, non-finite,
    or nearly all-padding images are rejected rather than silently included.
    """
    image_root = Path(image_root).expanduser().resolve()
    mask_root = Path(mask_root).expanduser().resolve()
    if min_organ_pixels <= 0:
        raise ValueError("min_organ_pixels must be positive")
    if not 0.0 <= max_black_fraction <= 1.0:
        raise ValueError("max_black_fraction must be between 0 and 1")
    labels = tuple(dict.fromkeys(int(label) for label in organ_labels))
    if not labels or any(label <= 0 for label in labels):
        raise ValueError("organ_labels must contain positive integer labels")
    root = (
        Path(common_root).expanduser().resolve()
        if common_root is not None
        else Path(os.path.commonpath([str(image_root), str(mask_root)]))
    )

    selected_axes = tuple(dict.fromkeys(str(axis) for axis in axes))
    if not selected_axes or any(
        axis not in {"axial", "coronal", "sagittal"} for axis in selected_axes
    ):
        raise ValueError("axes must contain axial, coronal, or sagittal")
    if volume_ids is None:
        image_paths = sorted(
            path
            for axis in selected_axes
            for path in (image_root / axis).rglob("*.npy")
            if (image_root / axis).is_dir()
        )
    else:
        image_paths = sorted(
            path
            for axis in selected_axes
            for volume_id in volume_ids
            for path in (image_root / axis / volume_id).glob("*.npy")
        )
    if not image_paths:
        raise FileNotFoundError(f"no .npy slices below {image_root}")
    for image_path in image_paths:
        relative = image_path.relative_to(image_root)
        mask_path = mask_root / relative
        if not mask_path.is_file():
            raise FileNotFoundError(f"missing matching mask: {mask_path}")
        axis, volume_id, slice_idx = _slice_identity(relative)
        image = _load_2d(image_path, "image")
        mask = _load_2d(mask_path, "mask")
        if image.shape != mask.shape:
            raise ValueError(
                f"{relative}: image/mask shape mismatch {image.shape} != {mask.shape}"
            )
        if not np.isfinite(image).all():
            raise ValueError(f"{relative}: image contains NaN or infinite values")
        if float(image.min()) == float(image.max()):
            continue
        black_fraction = float(np.mean(np.isclose(image, image_black_value, atol=1e-6)))
        if black_fraction >= max_black_fraction:
            continue

        base = {
            "patient_id": infer_patient_id(volume_id),
            "volume_id": volume_id,
            "axis": axis,
            "slice_idx": slice_idx,
            "image_path": image_path.relative_to(root).as_posix(),
            "mask_path": mask_path.relative_to(root).as_posix(),
        }
        for label in labels:
            if int(np.count_nonzero(mask == label)) >= min_organ_pixels:
                yield {**base, "selected_organ_label": label}


def generate_slice_organ_csv(
    image_root: Path | str,
    mask_root: Path | str,
    output_csv: Path | str,
    **kwargs,
) -> dict:
    """Write a deterministic CSV of visible slice/organ training pairs."""
    rows = list(iter_slice_organ_rows(image_root, mask_root, **kwargs))
    output_csv = Path(output_csv).expanduser().resolve()
    write_slice_csv(output_csv, rows)
    return {
        "output_csv": str(output_csv),
        "fieldnames": list(CSV_FIELDS),
        "rows": len(rows),
        "volumes": len({row["volume_id"] for row in rows}),
        "organs": sorted({int(row["selected_organ_label"]) for row in rows}),
    }
