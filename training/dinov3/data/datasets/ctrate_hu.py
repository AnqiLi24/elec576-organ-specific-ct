# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with the
# DINOv3 License Agreement. organct additions are documented in
# inst_new.md.

"""Volume-uniform CT-RATE dataset backed by prepared lossless HU caches."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import numpy as np
from torch.utils.data import Dataset


def _as_bool(value: bool | str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"expected a boolean, got {value!r}")


class CTRateHUCSV(Dataset):
    """Load one prepared HU volume per manifest row.

    Dataset indices identify volumes, not slices. Plane and slice selection are
    performed by the Stage 1 augmentation, so the number of slices in a volume
    cannot bias volume sampling.

    Required manifest columns are ``hu_path`` and ``study_id`` by default.
    Optional half-open occupied ranges are named ``axial_start``,
    ``axial_stop``, and likewise for coronal/sagittal. The prepared cache layout
    is configurable and defaults to ``DHW``.
    """

    PLANES = ("axial", "coronal", "sagittal")

    def __init__(
        self,
        *,
        csv_path: str,
        root: str,
        image_key: str = "hu_path",
        study_key: str = "study_id",
        split: str = "train",
        split_key: str = "split",
        qc_key: str = "",
        volume_layout: str = "DHW",
        require_int16: bool | str = False,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        transforms: Callable | None = None,
    ) -> None:
        self.csv_path = Path(csv_path).expanduser().resolve()
        self.root = Path(root).expanduser().resolve()
        self.image_key = image_key
        self.study_key = study_key
        self.split = split.strip()
        self.split_key = split_key
        self.qc_key = qc_key.strip()
        self.volume_layout = volume_layout.strip().upper()
        self.require_int16 = _as_bool(require_int16)
        self.transform = transform
        self.target_transform = target_transform
        self.transforms = transforms

        if sorted(self.volume_layout) != ["D", "H", "W"]:
            raise ValueError(
                "volume_layout must be a permutation of 'DHW', got "
                f"{self.volume_layout!r}"
            )
        if not self.csv_path.is_file():
            raise FileNotFoundError(self.csv_path)
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)

        with self.csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or ())
            required = {self.image_key, self.study_key}
            if self.split:
                required.add(self.split_key)
            if self.qc_key:
                required.add(self.qc_key)
            missing = sorted(required - fields)
            if missing:
                raise ValueError(f"{self.csv_path}: missing columns {missing}")

            self.records: list[dict[str, object]] = []
            for row in reader:
                if self.split and (row.get(self.split_key) or "").strip() != self.split:
                    continue
                if self.qc_key and not _as_bool((row.get(self.qc_key) or "").strip()):
                    continue
                study_id = (row.get(self.study_key) or "").strip()
                relative_path = (row.get(self.image_key) or "").strip()
                if not study_id or not relative_path:
                    continue
                ranges: dict[str, tuple[int, int]] = {}
                for plane in self.PLANES:
                    start_value = (row.get(f"{plane}_start") or "").strip()
                    stop_value = (row.get(f"{plane}_stop") or "").strip()
                    if bool(start_value) != bool(stop_value):
                        raise ValueError(
                            f"{study_id}: both {plane}_start and {plane}_stop are required"
                        )
                    if start_value:
                        ranges[plane] = (int(start_value), int(stop_value))
                self.records.append(
                    {
                        "study_id": study_id,
                        "relative_path": relative_path,
                        "valid_ranges": ranges,
                    }
                )
        if not self.records:
            raise ValueError(
                f"{self.csv_path}: no usable volumes for split {self.split!r}"
            )

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _load_array(path: Path) -> np.ndarray:
        if path.suffix == ".npy":
            return np.load(path, mmap_mode="r", allow_pickle=False)
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                if "hu" in archive.files:
                    return np.array(archive["hu"], copy=True)
                if len(archive.files) == 1:
                    return np.array(archive[archive.files[0]], copy=True)
                raise ValueError(
                    f"{path}: expected a 'hu' array or exactly one array, got {archive.files}"
                )
        raise ValueError(f"{path}: expected a .npy or .npz HU cache")

    def __getitem__(self, index: int):
        record = self.records[index]
        path = self.root / str(record["relative_path"])
        if not path.is_file():
            raise FileNotFoundError(path)

        common = {
            "volume_layout": "DHW",
            "valid_ranges": dict(record["valid_ranges"]),
            "study_id": str(record["study_id"]),
            "relative_path": str(record["relative_path"]),
            "require_int16": self.require_int16,
        }
        if path.suffix.lower() in {".h5", ".hdf5"}:
            if self.volume_layout != "DHW":
                raise ValueError("HDF5 Stage 1 caches must declare volume_layout=DHW")
            # Keep the HDF5 volume lazy. The augmentation selects a plane and
            # reads only the intersecting chunks instead of materializing the full cached cube.
            transform_input = {**common, "hu_h5_path": str(path)}
        else:
            volume = self._load_array(path)
            if volume.ndim != 3:
                raise ValueError(f"{path}: expected a 3-D HU volume, got {volume.shape}")
            if not np.issubdtype(volume.dtype, np.number):
                raise ValueError(f"{path}: HU cache must be numeric, got {volume.dtype}")
            if self.require_int16 and volume.dtype != np.int16:
                raise ValueError(f"{path}: expected int16 HU cache, got {volume.dtype}")

            # Canonicalize before plane extraction so every plane has a stable
            # orientation. Transpose remains a view for .npy memmaps.
            permutation = tuple(self.volume_layout.index(axis) for axis in "DHW")
            if permutation != (0, 1, 2):
                volume = volume.transpose(permutation)
            axis_for_plane = {"axial": 0, "coronal": 1, "sagittal": 2}
            for plane, (start, stop) in dict(record["valid_ranges"]).items():
                length = volume.shape[axis_for_plane[plane]]
                if not 0 <= start < stop <= length:
                    raise ValueError(
                        f"{path}: invalid {plane} range [{start}, {stop}) for length {length}"
                    )
            transform_input = {**common, "hu_volume": volume}

        target = str(record["study_id"])
        if self.transforms is not None:
            output, target = self.transforms(transform_input, target)
        else:
            output = self.transform(transform_input) if self.transform is not None else transform_input
            if self.target_transform is not None:
                target = self.target_transform(target)
        return output, target
