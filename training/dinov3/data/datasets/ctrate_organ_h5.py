"""Study-uniform, concept-balanced CT-RATE H5 dataset for Organct Stage 2."""

from __future__ import annotations

from collections import OrderedDict
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Callable

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from ..organ_concepts import get_stage2_concept_set


PLANES = ("axial", "coronal", "sagittal")
CLINICAL_STUDY_PATTERN = re.compile(r"_\d+$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clinical_study_id(volume_id: str) -> str:
    """Collapse reconstructions such as ``train_10100_a_1`` to one study."""

    return CLINICAL_STUDY_PATTERN.sub("", volume_id)


class CTRateOrganH5(Dataset):
    """Hierarchically sample concept -> study -> volume -> plane -> slice.

    The dataset length describes a deterministic 70:30 core/candidate concept
    slot table.  DINO's infinite shuffled sampler chooses slots, while all
    lower levels use each worker's torch RNG.  This avoids flattening hundreds
    of millions of eligible tuples and keeps clinical-study sampling uniform.
    """

    def __init__(
        self,
        concept_set: str = "expanded18",
        *,
        csv_path: str,
        root: str,
        sidecar_root: str,
        split: str = "train",
        plane_weights: str = "0.5,0.25,0.25",
        concept_sampling: str = "auto",
        handle_cache_size: int | str = 8,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        transforms: Callable | None = None,
    ) -> None:
        self.csv_path = Path(csv_path).expanduser().resolve()
        self.root = Path(root).expanduser().resolve()
        self.concept_set = str(concept_set)
        self.concepts = get_stage2_concept_set(self.concept_set)
        self.concept_sampling = str(concept_sampling)
        self.sidecar_root = Path(sidecar_root).expanduser().resolve()
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.transforms = transforms
        self.handle_cache_size = int(handle_cache_size)
        self._handles: OrderedDict[str, h5py.File] = OrderedDict()
        if self.handle_cache_size < 0:
            raise ValueError("handle_cache_size must be non-negative")

        weights = np.asarray([float(value) for value in plane_weights.split(",")], dtype=np.float64)
        if weights.shape != (3,) or np.any(weights < 0) or not np.any(weights > 0):
            raise ValueError("plane_weights must contain three non-negative values")
        self.plane_weights = weights / weights.sum()

        with self.csv_path.open(newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.DictReader(handle) if row.get("split") == split]
        if not rows:
            raise ValueError(f"no {split!r} rows in {self.csv_path}")
        self.rows = rows

        metadata_path = self.sidecar_root / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Stage2 sidecar is incomplete: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not metadata.get("complete"):
            raise RuntimeError(f"incomplete Stage2 sidecar: {metadata_path}")
        if metadata.get("manifest_sha256") != _sha256(self.csv_path):
            raise RuntimeError("Stage2 sidecar/manifest checksum mismatch")
        entries = metadata["concepts"]
        names = [entry["name"] for entry in entries]
        if len(names) != len(set(names)):
            raise RuntimeError("Stage2 sidecar contains duplicate concept names")
        sidecar_by_name = {name: index for index, name in enumerate(names)}
        missing = [concept.name for concept in self.concepts if concept.name not in sidecar_by_name]
        if missing:
            raise RuntimeError(f"Stage2 sidecar is missing concepts: {missing}")
        self.sidecar_concept_indices = np.asarray(
            [sidecar_by_name[concept.name] for concept in self.concepts], dtype=np.int16
        )
        # New sidecars freeze the raw-label merge contract. Keep accepting old
        # name-only test/legacy metadata, but never silently pair an organs28
        # concept with different TotalSegmentator labels.
        for concept, sidecar_index in zip(self.concepts, self.sidecar_concept_indices):
            raw_labels = entries[int(sidecar_index)].get("raw_labels")
            if raw_labels is not None and tuple(raw_labels) != concept.raw_labels:
                raise RuntimeError(
                    f"Stage2 raw-label mismatch for {concept.name}: "
                    f"{tuple(raw_labels)} != {concept.raw_labels}"
                )

        self.eligible_bits = np.load(self.sidecar_root / "eligible_bits.npy", mmap_mode="r")
        self.eligible_counts = np.load(self.sidecar_root / "eligible_counts.npy", mmap_mode="r")
        expected_shape = (len(rows), len(entries), 3)
        if self.eligible_counts.shape != expected_shape or self.eligible_bits.shape != expected_shape + (64,):
            raise RuntimeError(
                f"invalid Stage2 sidecar shapes: counts={self.eligible_counts.shape}, bits={self.eligible_bits.shape}"
            )

        study_to_volumes: dict[str, list[int]] = {}
        for volume_index, row in enumerate(rows):
            study_to_volumes.setdefault(clinical_study_id(row["study_id"]), []).append(volume_index)
        self.study_ids = tuple(study_to_volumes)
        self.study_volumes = tuple(np.asarray(indices, dtype=np.int32) for indices in study_to_volumes.values())
        eligible_studies: list[np.ndarray] = []
        for concept_id, concept in enumerate(self.concepts):
            sidecar_concept_id = int(self.sidecar_concept_indices[concept_id])
            indices = [
                study_index
                for study_index, volumes in enumerate(self.study_volumes)
                if np.any(self.eligible_counts[volumes, sidecar_concept_id] > 0)
            ]
            if not indices:
                raise RuntimeError(f"concept {concept.name} has no eligible studies")
            eligible_studies.append(np.asarray(indices, dtype=np.int32))
        self.eligible_studies = tuple(eligible_studies)

        sampling = self.concept_sampling
        if sampling == "auto":
            sampling = "legacy70_30" if self.concept_set == "expanded18" else "uniform"
        if sampling == "uniform":
            self.concept_slots = np.asarray(
                [index % len(self.concepts) for index in range(100 * len(self.concepts))],
                dtype=np.int16,
            )
        elif sampling == "legacy70_30":
            n_core = sum(concept.group == "core" for concept in self.concepts)
            n_candidate = len(self.concepts) - n_core
            if not n_core or not n_candidate:
                raise ValueError("legacy70_30 sampling requires both core and candidate concepts")
            self.concept_slots = np.asarray(
                [index % n_core for index in range(700)]
                + [n_core + index % n_candidate for index in range(300)], dtype=np.int16
            )
        else:
            raise ValueError("concept_sampling must be 'auto', 'uniform', or 'legacy70_30'")

    def __len__(self) -> int:
        return len(self.concept_slots)

    def _open(self, path: Path) -> h5py.File:
        key = str(path)
        if key in self._handles:
            handle = self._handles.pop(key)
            self._handles[key] = handle
            return handle
        handle = h5py.File(path, "r", swmr=True)
        if self.handle_cache_size:
            self._handles[key] = handle
            while len(self._handles) > self.handle_cache_size:
                _, old = self._handles.popitem(last=False)
                old.close()
        return handle

    @staticmethod
    def _choice(values: np.ndarray) -> int:
        return int(values[int(torch.randint(len(values), size=()).item())])

    def __getitem__(self, index: int):
        concept_id = int(self.concept_slots[index % len(self.concept_slots)])
        concept = self.concepts[concept_id]
        sidecar_concept_id = int(self.sidecar_concept_indices[concept_id])
        study_index = self._choice(self.eligible_studies[concept_id])
        study_volumes = self.study_volumes[study_index]
        eligible_volumes = study_volumes[
            np.any(self.eligible_counts[study_volumes, sidecar_concept_id] > 0, axis=1)
        ]
        volume_index = self._choice(eligible_volumes)
        plane_counts = np.asarray(
            self.eligible_counts[volume_index, sidecar_concept_id], dtype=np.int64
        )
        plane_probabilities = self.plane_weights * (plane_counts > 0)
        plane_probabilities /= plane_probabilities.sum()
        plane_id = int(torch.multinomial(torch.from_numpy(plane_probabilities), 1).item())
        packed = np.asarray(
            self.eligible_bits[volume_index, sidecar_concept_id, plane_id]
        )
        eligible = np.flatnonzero(np.unpackbits(packed, bitorder="little")[:512])
        if len(eligible) != int(plane_counts[plane_id]):
            raise RuntimeError("Stage2 sidecar bitmap/count disagreement")
        slice_index = self._choice(eligible)

        row = self.rows[volume_index]
        relative_path = row.get("hu_path") or row.get("seg_path")
        path = Path(relative_path)
        if not path.is_absolute():
            path = self.root / path
        handle = self._open(path)
        plane = PLANES[plane_id]
        hu = handle[f"hu_{plane}"][slice_index]
        segmentation = handle[f"seg_{plane}"][slice_index]
        if not self.handle_cache_size:
            handle.close()

        augmentation = self.transforms or self.transform
        if augmentation is None or not hasattr(augmentation, "augment_slice"):
            raise RuntimeError("CTRateOrganH5 requires OrganAwareCTDataAugmentation")
        output = augmentation.augment_slice(hu, segmentation, concept)
        present_raw_labels = {
            int(value) for value in np.unique(segmentation) if int(value) > 0
        }
        output["_absent_concept_ids"] = tuple(
            candidate_id
            for candidate_id, candidate in enumerate(self.concepts)
            if present_raw_labels.isdisjoint(candidate.raw_labels)
        )
        output["_plane_id"] = plane_id
        output["_source_metadata"] = {
            "concept_id": concept_id,
            "concept": concept.name,
            "group": concept.group,
            "clinical_study_id": self.study_ids[study_index],
            "volume_id": row["study_id"],
            "plane": plane,
            "slice_index": slice_index,
            "relative_path": relative_path,
        }
        output["_crop_metadata"] = output.pop("crop_metadata")
        crop_entries = output["_crop_metadata"]["global"] + output["_crop_metadata"]["local"]
        output["_crop_stats"] = {
            "crop_count": len(crop_entries),
            "retry_count": sum(int(entry["retries"]) for entry in crop_entries),
            "fallback_count": sum(int(entry["fallback"]) for entry in crop_entries),
            "point_fallback_count": sum(int(entry.get("point_fallback", 0)) for entry in crop_entries),
            "body_fraction_sum": sum(float(entry["body_fraction"]) for entry in crop_entries),
            "global_body_fraction_sum": sum(float(entry["body_fraction"]) for entry in output["_crop_metadata"]["global"]),
            "local_body_fraction_sum": sum(float(entry["body_fraction"]) for entry in output["_crop_metadata"]["local"]),
            "target_fraction_sum": sum(float(entry["target_fraction"]) for entry in crop_entries),
            "global_target_fraction_sum": sum(
                float(entry["target_fraction"]) for entry in output["_crop_metadata"]["global"]
            ),
            "local_target_fraction_sum": sum(
                float(entry["target_fraction"]) for entry in output["_crop_metadata"]["local"]
            ),
            "global_bbox_coverage_sum": sum(
                float(entry["bbox_coverage"]) for entry in output["_crop_metadata"]["global"]
            ),
            "body_below_1pct_count": sum(float(entry["body_fraction"]) < 0.01 for entry in crop_entries),
            "body_below_5pct_count": sum(float(entry["body_fraction"]) < 0.05 for entry in crop_entries),
            "padding_rejection_count": 0,
            "all_padding_count": 0,
            "slice_padding_rejection_count": 0,
            "slice_body_rejection_count": 0,
            "slice_body_fraction": float((torch.as_tensor(hu) > augmentation.body_threshold_hu).float().mean()),
            "slice_plane_rejection_count": 0,
        }
        return output, concept_id

    def __del__(self) -> None:
        for handle in getattr(self, "_handles", {}).values():
            try:
                handle.close()
            except Exception:
                pass
