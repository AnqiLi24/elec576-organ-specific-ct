# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with the
# DINOv3 License Agreement. organct additions are documented in
# inst_new.md.

"""Single-source concept registry and runtime TotalSegmentator-v2 mask merge."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class OrganConcept:
    """One trainable or auditable anatomical concept."""

    name: str
    raw_labels: tuple[int, ...]
    group: str
    category: str
    min_slice_pixels: int
    min_relative_slice_area: float = 0.02
    min_output_mask_pixels: int = 8
    all_foreground: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("concept name cannot be empty")
        if self.group not in {"global", "core", "candidate"}:
            raise ValueError(f"unsupported concept group {self.group!r}")
        if self.category not in {"small", "medium", "large"}:
            raise ValueError(f"unsupported concept category {self.category!r}")
        if self.all_foreground == bool(self.raw_labels):
            raise ValueError(
                "all-foreground concepts must have no raw_labels; other concepts need labels"
            )
        if len(set(self.raw_labels)) != len(self.raw_labels):
            raise ValueError(f"duplicate raw labels for {self.name}")
        if any(label <= 0 for label in self.raw_labels):
            raise ValueError(f"raw labels must be positive for {self.name}")
        if self.min_slice_pixels <= 0 or self.min_output_mask_pixels <= 0:
            raise ValueError("pixel thresholds must be positive")
        if not 0 <= self.min_relative_slice_area <= 1:
            raise ValueError("min_relative_slice_area must be in [0, 1]")


GLOBAL_CONCEPTS = (
    OrganConcept("global_anatomy", (), "global", "large", 256, min_output_mask_pixels=16, all_foreground=True),
)

CORE_CONCEPTS = (
    OrganConcept("spleen", (1,), "core", "medium", 64, min_output_mask_pixels=12),
    OrganConcept("kidneys", (2, 3), "core", "medium", 64, min_output_mask_pixels=12),
    OrganConcept("liver", (5,), "core", "large", 256, min_output_mask_pixels=16),
    OrganConcept("stomach", (6,), "core", "medium", 64, min_output_mask_pixels=12),
    OrganConcept("pancreas", (7,), "core", "small", 32),
    OrganConcept("lungs", (10, 11, 12, 13, 14), "core", "large", 256, min_output_mask_pixels=16),
    OrganConcept("esophagus", (15,), "core", "small", 32),
    OrganConcept("trachea", (16,), "core", "small", 32),
    OrganConcept("intestine", (18, 19, 20), "core", "large", 256, min_output_mask_pixels=16),
    OrganConcept("heart", (51,), "core", "large", 256, min_output_mask_pixels=16),
    OrganConcept("aorta", (52,), "core", "medium", 64, min_output_mask_pixels=12),
)

CANDIDATE_CONCEPTS = (
    OrganConcept("gallbladder", (4,), "candidate", "small", 32),
    OrganConcept("adrenal_glands", (8, 9), "candidate", "small", 32),
    OrganConcept("thyroid_gland", (17,), "candidate", "small", 32),
    OrganConcept("l1_vertebra", (31,), "candidate", "medium", 64, min_output_mask_pixels=12),
    OrganConcept(
        "thoracic_vertebrae",
        tuple(range(32, 44)),
        "candidate",
        "medium",
        64,
        min_output_mask_pixels=12,
    ),
    OrganConcept("pulmonary_vein", (53,), "candidate", "small", 32),
    OrganConcept("aortic_arch_branches", tuple(range(54, 59)), "candidate", "medium", 64),
    OrganConcept("brachiocephalic_veins", (59, 60), "candidate", "small", 32),
    OrganConcept("left_atrial_appendage", (61,), "candidate", "small", 32),
    OrganConcept("vena_cava", (62, 63), "candidate", "small", 32),
    OrganConcept("portal_splenic_vein", (64,), "candidate", "small", 32),
    OrganConcept(
        "shoulder_bones",
        tuple(range(69, 75)),
        "candidate",
        "medium",
        64,
        min_output_mask_pixels=12,
    ),
    OrganConcept("spinal_cord", (79,), "candidate", "small", 32),
    OrganConcept(
        "paraspinal_muscles",
        (86, 87),
        "candidate",
        "large",
        256,
        min_output_mask_pixels=16,
    ),
    OrganConcept(
        "iliopsoas_muscles",
        (88, 89),
        "candidate",
        "medium",
        64,
        min_output_mask_pixels=12,
    ),
    OrganConcept("scapulae", (71, 72), "candidate", "medium", 64, min_output_mask_pixels=12),
    OrganConcept("clavicles", (73, 74), "candidate", "medium", 64, min_output_mask_pixels=12),
    OrganConcept("ribs", tuple(range(92, 116)), "candidate", "large", 256, min_output_mask_pixels=16),
    OrganConcept("sternum", (116,), "candidate", "medium", 64, min_output_mask_pixels=12),
    OrganConcept(
        "costal_cartilages",
        (117,),
        "candidate",
        "large",
        256,
        min_output_mask_pixels=16,
    ),
)

ALL_CONCEPTS = GLOBAL_CONCEPTS + CORE_CONCEPTS + CANDIDATE_CONCEPTS
CONCEPTS_BY_NAME = {concept.name: concept for concept in ALL_CONCEPTS}
if len(CONCEPTS_BY_NAME) != len(ALL_CONCEPTS):
    raise RuntimeError("concept names must be unique")

# Frozen historical 18-concept scratch baseline. Keep this exact order for
# old sidecars/checkpoints and the DINOv3 ablation experiment.
STAGE2_HOLDOUT_NAMES = frozenset({"thyroid_gland", "sternum"})
_LEGACY_EXPANDED18_NAMES = (
    "pulmonary_vein",
    "vena_cava",
    "thoracic_vertebrae",
    "spinal_cord",
    "scapulae",
    "clavicles",
    "ribs",
)
STAGE2_SEEN_CONCEPTS = CORE_CONCEPTS + tuple(
    CONCEPTS_BY_NAME[name] for name in _LEGACY_EXPANDED18_NAMES
)
STAGE2_CONCEPT_ID = {
    concept.name: concept_id
    for concept_id, concept in enumerate(STAGE2_SEEN_CONCEPTS)
}
if len(STAGE2_SEEN_CONCEPTS) != 18:
    raise RuntimeError("the frozen Stage 2 scratch baseline must contain 18 concepts")

# Ablation baseline: the exact 11-concept vocabulary used by Organct v1.
ORGANCT_V1_CONCEPTS = CORE_CONCEPTS
if len(ORGANCT_V1_CONCEPTS) != 11:
    raise RuntimeError("the Organct v1 reproduction must contain 11 concepts")


# Aging-oriented vocabulary. The only core-mask change is that TotalSegmentator
# kidney-cyst regions are folded back into their parent kidney concept instead
# of becoming holes or disease-presence IDs. The historical core11 registry
# above remains unchanged for exact ablation compatibility.
ORGANS28_CORE_CONCEPTS = tuple(
    replace(concept, raw_labels=(2, 3, 23, 24))
    if concept.name == "kidneys"
    else concept
    for concept in CORE_CONCEPTS
)
_ORGANS28_ADDITION_NAMES = (
    "gallbladder",
    "adrenal_glands",
    "thyroid_gland",
    "pulmonary_vein",
    "aortic_arch_branches",
    "brachiocephalic_veins",
    "left_atrial_appendage",
    "vena_cava",
    "portal_splenic_vein",
    "thoracic_vertebrae",
    "l1_vertebra",
    "ribs",
    "sternum",
    "costal_cartilages",
    "shoulder_bones",
    "paraspinal_muscles",
    "iliopsoas_muscles",
)
ORGANS28_CONCEPTS = ORGANS28_CORE_CONCEPTS + tuple(
    CONCEPTS_BY_NAME[name] for name in _ORGANS28_ADDITION_NAMES
)
if len(ORGANS28_CONCEPTS) != 28:
    raise RuntimeError("the aging-oriented Stage 2 vocabulary must contain 28 concepts")

# Doctor-facing hierarchy. These are aggregation contracts, not extra training
# IDs: fine-grained embeddings can always be pooled later, while a single giant
# mask cannot be decomposed after training.
ORGANS28_CLINICAL_AGGREGATES = {
    "bone": (
        "thoracic_vertebrae",
        "l1_vertebra",
        "ribs",
        "sternum",
        "shoulder_bones",
    ),
    "muscle": ("paraspinal_muscles", "iliopsoas_muscles"),
}

# Compact aging vocabulary selected after the organs28 pilot. Bone structures
# share one osseous clock, but costal cartilage is deliberately excluded: its
# age-related calcification is not equivalent to skeletal bone remodeling.
# Likewise, the two retained muscle groups form one skeletal-muscle clock.
# Fine vessel/appendage IDs and gallbladder are omitted rather than forced into
# biologically incoherent parent concepts.
ORGANS15_BONE_CONCEPT = OrganConcept(
    "bones",
    tuple(range(31, 44)) + tuple(range(69, 75)) + tuple(range(92, 117)),
    "candidate",
    "large",
    256,
    min_output_mask_pixels=16,
)
ORGANS15_MUSCLE_CONCEPT = OrganConcept(
    "skeletal_muscles",
    (86, 87, 88, 89),
    "candidate",
    "large",
    64,
    min_output_mask_pixels=12,
)
ORGANS15_CONCEPTS = ORGANS28_CORE_CONCEPTS + (
    CONCEPTS_BY_NAME["adrenal_glands"],
    CONCEPTS_BY_NAME["thyroid_gland"],
    ORGANS15_BONE_CONCEPT,
    ORGANS15_MUSCLE_CONCEPT,
)
if len(ORGANS15_CONCEPTS) != 15:
    raise RuntimeError("the compact Stage 2 vocabulary must contain 15 concepts")
if 117 in ORGANS15_BONE_CONCEPT.raw_labels:
    raise RuntimeError("costal cartilage must not be merged into the bone clock")


# Final aging vocabulary. The only change from ORGANS15 is that `bones` claims
# every TotalSegmentator-v2 skeletal label inside the field of view instead of
# stopping at L1 and T1. The old cut left visible lumbar, cervical and cranial
# bone as background, which is indefensible on head/neck volumes where the old
# concept had no foreground at all. Costal cartilage stays out because
# calcifying cartilage is a different tissue, not a different bone.
ORGANS15_FULLBONE_CONCEPT = OrganConcept(
    "bones",
    tuple(range(25, 51)) + tuple(range(69, 79)) + (91,) + tuple(range(92, 117)),
    "candidate",
    "large",
    256,
    min_output_mask_pixels=16,
)
ORGANS15_FULLBONE_CONCEPTS = tuple(
    ORGANS15_FULLBONE_CONCEPT if concept.name == "bones" else concept
    for concept in ORGANS15_CONCEPTS
)
if len(ORGANS15_FULLBONE_CONCEPTS) != 15:
    raise RuntimeError("the final Stage 2 vocabulary must contain 15 concepts")
if len(ORGANS15_FULLBONE_CONCEPT.raw_labels) != 62:
    raise RuntimeError("the final bone concept must merge 62 raw labels")
if 117 in ORGANS15_FULLBONE_CONCEPT.raw_labels:
    raise RuntimeError("costal cartilage must not be merged into the bone clock")
if 79 in ORGANS15_FULLBONE_CONCEPT.raw_labels:
    raise RuntimeError("spinal cord is not bone")
if [c.name for c in ORGANS15_FULLBONE_CONCEPTS] != [c.name for c in ORGANS15_CONCEPTS]:
    raise RuntimeError("concept order must match organs15 so conditioner ids stay stable")


# Clinician-guided vocabulary. A chest radiologist reviewed the organs15 merges
# and asked for three changes: ribs and thoracic vertebrae are separate ageing
# clocks and must not be averaged together; the shoulder girdle is kept as its
# own concept because its measured age signal is stronger than the thoracic
# spine's; and skeletal muscle is represented by the largest muscle only. The
# level ranges T3-T12 and ribs 3-12 are the radiologist's, covering the segments
# a chest CT images reliably away from the thoracic inlet.
ORGANS17_RIBS_CONCEPT = OrganConcept(
    "ribs",
    tuple(range(94, 104)) + tuple(range(106, 116)),  # rib_left/right 3..12
    "candidate",
    "large",
    256,
    min_output_mask_pixels=16,
)
ORGANS17_THORACIC_CONCEPT = OrganConcept(
    "thoracic_vertebrae",
    tuple(range(32, 42)),  # T12 .. T3
    "candidate",
    "medium",
    64,
    min_output_mask_pixels=12,
)
ORGANS17_SHOULDER_CONCEPT = OrganConcept(
    "shoulder_girdle",
    (71, 72, 73, 74),  # scapula L/R, clavicula L/R
    "candidate",
    "medium",
    64,
    min_output_mask_pixels=12,
)
ORGANS17_CLINICAL_CONCEPTS = tuple(
    concept for concept in ORGANS15_FULLBONE_CONCEPTS if concept.name != "bones"
) + (
    ORGANS17_RIBS_CONCEPT,
    ORGANS17_THORACIC_CONCEPT,
    ORGANS17_SHOULDER_CONCEPT,
)
ORGANS17_CLINICAL_CONCEPTS = tuple(
    CONCEPTS_BY_NAME["paraspinal_muscles"] if concept.name == "skeletal_muscles" else concept
    for concept in ORGANS17_CLINICAL_CONCEPTS
)
if len(ORGANS17_CLINICAL_CONCEPTS) != 17:
    raise RuntimeError("the clinician-guided vocabulary must contain 17 concepts")
if len({c.name for c in ORGANS17_CLINICAL_CONCEPTS}) != 17:
    raise RuntimeError("concept names must be unique")
_organs17_labels = [lab for c in ORGANS17_CLINICAL_CONCEPTS for lab in c.raw_labels]
if len(_organs17_labels) != len(set(_organs17_labels)):
    raise RuntimeError("a raw label may not appear in two concepts")
if any(lab in _organs17_labels for lab in (92, 93, 104, 105)):
    raise RuntimeError("ribs 1-2 are excluded by the clinical range")
if any(lab in _organs17_labels for lab in (42, 43)):
    raise RuntimeError("T1-T2 are excluded by the clinical range")
if 117 in _organs17_labels or 79 in _organs17_labels:
    raise RuntimeError("costal cartilage and spinal cord are not bone")


def get_stage2_concept_set(name: str) -> tuple[OrganConcept, ...]:
    """Resolve an explicit training vocabulary without changing sidecar layout."""

    if name == "expanded18":
        return STAGE2_SEEN_CONCEPTS
    if name == "core11":
        return ORGANCT_V1_CONCEPTS
    if name == "organs28":
        return ORGANS28_CONCEPTS
    if name == "organs15":
        return ORGANS15_CONCEPTS
    if name == "organs15_fullbone":
        return ORGANS15_FULLBONE_CONCEPTS
    if name == "organs17_clinical":
        return ORGANS17_CLINICAL_CONCEPTS
    raise ValueError(
        "concept_set must be 'core11', 'expanded18', 'organs28', 'organs15', "
        "'organs15_fullbone' or 'organs17_clinical'"
    )


def get_concepts(groups: Iterable[str] = ("global", "core", "candidate")) -> tuple[OrganConcept, ...]:
    selected = frozenset(str(group) for group in groups)
    unknown = selected - {"global", "core", "candidate"}
    if unknown:
        raise ValueError(f"unknown concept groups: {sorted(unknown)}")
    return tuple(concept for concept in ALL_CONCEPTS if concept.group in selected)


def get_concept(name: str) -> OrganConcept:
    try:
        return CONCEPTS_BY_NAME[name]
    except KeyError as error:
        raise KeyError(f"unknown concept {name!r}; choose from {tuple(CONCEPTS_BY_NAME)}") from error


def merge_concept_mask(segmentation: np.ndarray | Tensor, concept: OrganConcept) -> np.ndarray | Tensor:
    """Merge raw TotalSegmentator-v2 labels without modifying the stored segmentation."""

    if isinstance(segmentation, Tensor):
        if concept.all_foreground:
            return segmentation > 0
        labels = torch.tensor(concept.raw_labels, device=segmentation.device, dtype=segmentation.dtype)
        return torch.isin(segmentation, labels)
    array = np.asarray(segmentation)
    if concept.all_foreground:
        return array > 0
    return np.isin(array, concept.raw_labels)


def constituent_labels(segmentation: np.ndarray | Tensor, concept: OrganConcept) -> tuple[int, ...]:
    """Return present raw constituents used to choose an unbiased crop anchor."""

    if isinstance(segmentation, Tensor):
        present = set(int(value) for value in torch.unique(segmentation).tolist() if int(value) > 0)
    else:
        present = set(int(value) for value in np.unique(np.asarray(segmentation)).tolist() if int(value) > 0)
    candidates = present if concept.all_foreground else present.intersection(concept.raw_labels)
    return tuple(sorted(candidates))


def slice_pixel_counts(segmentation_volume: np.ndarray, concept: OrganConcept) -> np.ndarray:
    """Count concept pixels per slice for a slice-first segmentation volume."""

    volume = np.asarray(segmentation_volume)
    if volume.ndim != 3:
        raise ValueError(f"expected [slices,height,width], got {volume.shape}")
    mask = merge_concept_mask(volume, concept)
    return np.count_nonzero(mask, axis=(1, 2)).astype(np.int64, copy=False)


def eligible_slice_indices(counts: np.ndarray, concept: OrganConcept) -> np.ndarray:
    """Apply absolute and within-study relative slice-area thresholds."""

    values = np.asarray(counts, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError("slice counts must be one-dimensional")
    maximum = int(values.max(initial=0))
    if maximum <= 0:
        return np.empty(0, dtype=np.int64)
    threshold = max(concept.min_slice_pixels, int(np.ceil(concept.min_relative_slice_area * maximum)))
    return np.flatnonzero(values >= threshold).astype(np.int64, copy=False)
