# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

from .adapters import DatasetWithEnumeratedTargets
from .augmentations import DataAugmentationDINO
from .collate import collate_data_and_cast
from .organ_collate import collate_organ_data_and_cast
from .ct_augmentations import CTDataAugmentationDINO, CTWindowTransform
from .organ_augmentations import OrganAwareCTDataAugmentation
from .organ_concepts import (
    ORGANS15_BONE_CONCEPT,
    ORGANS15_CONCEPTS,
    ORGANS15_MUSCLE_CONCEPT,
    ORGANS28_CLINICAL_AGGREGATES,
    ORGANS28_CONCEPTS,
    ORGANS28_CORE_CONCEPTS,
    ALL_CONCEPTS,
    CANDIDATE_CONCEPTS,
    CORE_CONCEPTS,
    GLOBAL_CONCEPTS,
    OrganConcept,
    STAGE2_CONCEPT_ID,
    STAGE2_HOLDOUT_NAMES,
    STAGE2_SEEN_CONCEPTS,
    eligible_slice_indices,
    get_concept,
    get_concepts,
    merge_concept_mask,
    slice_pixel_counts,
)
from .loaders import SamplerType, make_data_loader, make_dataset
from .meta_loaders import CombinedDataLoader
from .masking import MaskingGenerator
from .transforms import make_classification_eval_transform, make_classification_train_transform
