# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with the
# DINOv3 License Agreement. organct additions are documented in
# inst_new.md.

"""Paired HU/mask organ-aware DINO augmentation for Stage 2."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .ct_augmentations import CTDataAugmentationDINO
from .organ_concepts import OrganConcept, constituent_labels, merge_concept_mask


class OrganAwareCTDataAugmentation(CTDataAugmentationDINO):
    """Create target-positive global/local views with shared HU/mask geometry.

    This class intentionally operates on an already selected 2-D HU/seg slice.
    Stage 2 sampling chooses ``(concept, study, plane, eligible slice)`` before
    calling it, so augmentation never scans a volume or silently changes the
    selected concept.
    """

    def __init__(
        self,
        global_crops_scale: tuple[float, float],
        local_crops_scale: tuple[float, float],
        local_crops_number: int,
        *,
        global_crops_size: int = 256,
        local_crops_size: int = 112,
        min_global_target_fraction: float = 0.01,
        min_local_target_fraction: float = 0.03,
        min_global_bbox_coverage: float = 0.75,
        min_global_target_pixels: int = 32,
        min_local_target_pixels: int = 8,
        target_crop_retries: int = 24,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            global_crops_scale,
            local_crops_scale,
            local_crops_number,
            global_crops_size=global_crops_size,
            local_crops_size=local_crops_size,
            **kwargs,
        )
        self.min_global_target_fraction = float(min_global_target_fraction)
        self.min_local_target_fraction = float(min_local_target_fraction)
        self.min_global_bbox_coverage = float(min_global_bbox_coverage)
        self.min_global_target_pixels = int(min_global_target_pixels)
        self.min_local_target_pixels = int(min_local_target_pixels)
        self.target_crop_retries = int(target_crop_retries)
        for name, value in (
            ("min_global_target_fraction", self.min_global_target_fraction),
            ("min_local_target_fraction", self.min_local_target_fraction),
            ("min_global_bbox_coverage", self.min_global_bbox_coverage),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.min_global_target_pixels < 1 or self.min_local_target_pixels < 1:
            raise ValueError("minimum target pixel counts must be positive")
        if self.target_crop_retries < 1:
            raise ValueError("target_crop_retries must be positive")

    @staticmethod
    def _resize_mask(mask: Tensor, output_size: int) -> Tensor:
        return F.interpolate(
            mask[None, None].float(),
            size=(output_size, output_size),
            mode="nearest",
        )[0, 0].bool()

    @staticmethod
    def _anchored_position(anchor: int, crop_size: int, image_size: int) -> int:
        lower = max(0, anchor - crop_size + 1)
        upper = min(anchor, image_size - crop_size)
        if lower > upper:
            raise RuntimeError("crop shape cannot contain the selected anchor")
        return int(torch.randint(lower, upper + 1, size=()).item())

    @staticmethod
    def _sample_shape(
        height: int,
        width: int,
        scale: tuple[float, float],
        ratio: tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
    ) -> tuple[int, int]:
        area = height * width
        log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
        for _ in range(10):
            target_area = area * float(torch.empty(()).uniform_(*scale))
            aspect_ratio = math.exp(float(torch.empty(()).uniform_(*log_ratio)))
            crop_width = round(math.sqrt(target_area * aspect_ratio))
            crop_height = round(math.sqrt(target_area / aspect_ratio))
            if 0 < crop_width <= width and 0 < crop_height <= height:
                return crop_height, crop_width
        input_ratio = width / height
        if input_ratio < ratio[0]:
            crop_width = width
            crop_height = round(crop_width / ratio[0])
        elif input_ratio > ratio[1]:
            crop_height = height
            crop_width = round(crop_height * ratio[1])
        else:
            crop_height, crop_width = height, width
        return crop_height, crop_width

    @staticmethod
    def _choose_anchor(
        segmentation: Tensor,
        concept: OrganConcept,
        anchor_label: int | None = None,
    ) -> tuple[int, int, int]:
        if concept.all_foreground:
            coordinates = torch.nonzero(segmentation > 0, as_tuple=False)
            point = coordinates[int(torch.randint(len(coordinates), size=()).item())]
            label = int(segmentation[point[0], point[1]].item())
            return label, int(point[0].item()), int(point[1].item())
        labels = constituent_labels(segmentation, concept)
        if not labels:
            raise ValueError(f"slice has no pixels for concept {concept.name!r}")
        if anchor_label is not None:
            if anchor_label not in labels:
                raise ValueError(f"anchor label {anchor_label} is absent from the slice")
            label = anchor_label
        else:
            label = labels[int(torch.randint(len(labels), size=()).item())]
        coordinates = torch.nonzero(segmentation == label, as_tuple=False)
        point = coordinates[int(torch.randint(len(coordinates), size=()).item())]
        return label, int(point[0].item()), int(point[1].item())

    def _sample_target_crop(
        self,
        hu: Tensor,
        segmentation: Tensor,
        target_mask: Tensor,
        concept: OrganConcept,
        *,
        scale: tuple[float, float],
        output_size: int,
        kind: str,
        anchor_label: int | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, float | int | str]]:
        if kind not in {"global", "local"}:
            raise ValueError(f"unsupported crop kind {kind!r}")
        height, width = hu.shape
        total_target_pixels = int(target_mask.sum().item())
        if total_target_pixels == 0:
            raise ValueError(f"slice has an empty {concept.name!r} target")

        target_coordinates = torch.nonzero(target_mask, as_tuple=False)
        target_top = int(target_coordinates[:, 0].min().item())
        target_bottom = int(target_coordinates[:, 0].max().item())
        target_left = int(target_coordinates[:, 1].min().item())
        target_right = int(target_coordinates[:, 1].max().item())
        target_bbox_area = (target_bottom - target_top + 1) * (
            target_right - target_left + 1
        )
        required_fraction = (
            self.min_global_target_fraction
            if kind == "global"
            else self.min_local_target_fraction
        )
        required_pixels = (
            self.min_global_target_pixels
            if kind == "global"
            else self.min_local_target_pixels
        )
        required_bbox_coverage = (
            self.min_global_bbox_coverage if kind == "global" else 0.0
        )

        best: tuple[tuple[int, int, int, int], tuple[int, int, int], tuple[float, ...]] | None = None
        accepted = False
        attempts = 0
        for attempts in range(1, self.target_crop_retries + 1):
            label, anchor_row, anchor_column = self._choose_anchor(
                segmentation,
                concept,
                anchor_label=anchor_label,
            )
            crop_height, crop_width = self._sample_shape(height, width, scale)
            top = self._anchored_position(anchor_row, crop_height, height)
            left = self._anchored_position(anchor_column, crop_width, width)
            source_hu = hu[top : top + crop_height, left : left + crop_width]
            source_mask = target_mask[top : top + crop_height, left : left + crop_width]
            source_target_pixels = int(source_mask.sum().item())
            output_target_pixels = int(self._resize_mask(source_mask, output_size).sum().item())
            body_fraction = float((source_hu > self.body_threshold_hu).float().mean().item())
            retained_fraction = source_target_pixels / float(total_target_pixels)
            target_fraction = source_target_pixels / float(crop_height * crop_width)
            intersection_height = max(
                0,
                min(top + crop_height - 1, target_bottom)
                - max(top, target_top)
                + 1,
            )
            intersection_width = max(
                0,
                min(left + crop_width - 1, target_right)
                - max(left, target_left)
                + 1,
            )
            bbox_coverage = (
                intersection_height * intersection_width / float(target_bbox_area)
            )
            score = (
                float(bbox_coverage >= required_bbox_coverage),
                float(target_fraction >= required_fraction),
                float(source_target_pixels >= required_pixels),
                float(output_target_pixels >= concept.min_output_mask_pixels),
                float(body_fraction >= self.min_body_fraction),
                min(target_fraction / max(required_fraction, 1e-12), 1.0),
                min(bbox_coverage / max(required_bbox_coverage, 1e-12), 1.0),
                min(output_target_pixels / float(concept.min_output_mask_pixels), 1.0),
                min(body_fraction / max(self.min_body_fraction, 1e-6), 1.0),
                retained_fraction,
            )
            candidate = (
                (top, left, crop_height, crop_width),
                (label, anchor_row, anchor_column),
                score,
            )
            if best is None or score > best[2]:
                best = candidate
            if (
                source_target_pixels >= required_pixels
                and output_target_pixels >= concept.min_output_mask_pixels
                and body_fraction >= self.min_body_fraction
                and target_fraction >= required_fraction
                and bbox_coverage >= required_bbox_coverage
            ):
                best = candidate
                accepted = True
                break

        if best is None:
            raise RuntimeError("target crop sampler produced no candidate")
        if not accepted:
            # Match the bounded fallback used by Organct v1: center a square
            # crop on the complete target bbox, add modest translation/scale
            # jitter, and keep at least 0.75 * output_size source pixels of
            # context. This matters most for small-organ local crops, where the
            # best failed random candidate can leave only a few target pixels.
            bbox_height = target_bottom - target_top + 1
            bbox_width = target_right - target_left + 1
            base_side = max(bbox_height, bbox_width, 1)
            min_side = max(base_side, int(round(output_size * 0.75)))
            max_side = max(min_side, min(height, width))
            jitter = 1.05 + 0.30 * float(torch.rand(()).item())
            side = min(max_side, int(round(jitter * min_side)))
            crop_height = min(side, height)
            crop_width = min(side, width)
            center_row = 0.5 * (target_top + target_bottom)
            center_column = 0.5 * (target_left + target_right)
            slack_row = max(1, int(round(0.15 * crop_height)))
            slack_column = max(1, int(round(0.15 * crop_width)))
            row_jitter = int(torch.randint(-slack_row, slack_row + 1, size=()).item())
            column_jitter = int(
                torch.randint(-slack_column, slack_column + 1, size=()).item()
            )
            top = int(round(center_row - 0.5 * crop_height + row_jitter))
            left = int(round(center_column - 0.5 * crop_width + column_jitter))
            top = max(0, min(top, height - crop_height))
            left = max(0, min(left, width - crop_width))
            _, (label, anchor_row, anchor_column), _ = best
            best = (
                (top, left, crop_height, crop_width),
                (label, anchor_row, anchor_column),
                best[2],
            )
        (top, left, crop_height, crop_width), (label, anchor_row, anchor_column), _ = best
        source_hu = hu[top : top + crop_height, left : left + crop_width]
        source_mask = target_mask[top : top + crop_height, left : left + crop_width]
        output_mask = self._resize_mask(source_mask, output_size)
        point_fallback = 0
        if not bool(output_mask.any()):
            # Organct v1 falls back once more to a foreground-point crop when
            # bbox jitter loses a very sparse/thin mask. Cap the source crop at
            # output_size so nearest-neighbor resize cannot erase the selected
            # foreground pixel.
            point_fallback = 1
            coordinates = torch.nonzero(target_mask, as_tuple=False)
            point = coordinates[int(torch.randint(len(coordinates), size=()).item())]
            anchor_row = int(point[0].item())
            anchor_column = int(point[1].item())
            label = int(segmentation[anchor_row, anchor_column].item())
            crop_height = min(output_size, height)
            crop_width = min(output_size, width)
            top = self._anchored_position(anchor_row, crop_height, height)
            left = self._anchored_position(anchor_column, crop_width, width)
            source_hu = hu[top : top + crop_height, left : left + crop_width]
            source_mask = target_mask[top : top + crop_height, left : left + crop_width]
            output_mask = self._resize_mask(source_mask, output_size)
            if not bool(output_mask.any()):
                raise RuntimeError("foreground-point crop failed to preserve its target")
        flipped = self.flip_mode == "horizontal" and bool(torch.rand(()) < 0.5)
        if flipped:
            source_hu = source_hu.flip(-1)
            source_mask = source_mask.flip(-1)
            output_mask = output_mask.flip(-1)
        source_target_pixels = int(source_mask.sum().item())
        target_fraction = source_target_pixels / float(crop_height * crop_width)
        intersection_height = max(
            0,
            min(top + crop_height - 1, target_bottom) - max(top, target_top) + 1,
        )
        intersection_width = max(
            0,
            min(left + crop_width - 1, target_right) - max(left, target_left) + 1,
        )
        bbox_coverage = (
            intersection_height * intersection_width / float(target_bbox_area)
        )
        return source_hu, output_mask, {
            "kind": kind,
            "top": top,
            "left": left,
            "source_height": crop_height,
            "source_width": crop_width,
            "output_size": output_size,
            "attempts": attempts,
            "retries": attempts - 1,
            "fallback": int(not accepted),
            "point_fallback": point_fallback,
            "body_fraction": float((source_hu > self.body_threshold_hu).float().mean().item()),
            "source_area_fraction": crop_height * crop_width / float(height * width),
            "source_target_pixels": source_target_pixels,
            "output_target_pixels": int(output_mask.sum().item()),
            "target_fraction": target_fraction,
            "bbox_coverage": bbox_coverage,
            "retained_target_fraction": source_target_pixels / float(total_target_pixels),
            "anchor_label": label,
            "anchor_row": anchor_row,
            "anchor_column": anchor_column,
            "flipped": int(flipped),
        }

    def augment_slice(
        self,
        hu: Tensor,
        segmentation: Tensor,
        concept: OrganConcept,
    ) -> dict[str, object]:
        """Return actual normalized model views, nearest masks, and crop metadata."""

        hu = torch.as_tensor(hu, dtype=torch.float32)
        segmentation = torch.as_tensor(segmentation)
        if hu.ndim != 2 or segmentation.ndim != 2 or hu.shape != segmentation.shape:
            raise ValueError("HU and segmentation must be aligned 2-D tensors")
        if not torch.isfinite(hu).all():
            raise ValueError("HU slice contains non-finite values")
        target_mask = merge_concept_mask(segmentation, concept)
        assert isinstance(target_mask, Tensor)
        target_mask = target_mask.bool()
        if not bool(target_mask.any()):
            raise ValueError(f"slice has no target pixels for {concept.name!r}")

        present_labels = constituent_labels(segmentation, concept)
        if len(present_labels) >= 2:
            permutation = torch.randperm(len(present_labels))[:2].tolist()
            global_anchor_labels = [present_labels[index] for index in permutation]
        elif present_labels:
            global_anchor_labels = [present_labels[0], present_labels[0]]
        else:
            global_anchor_labels = [None, None]
        global_samples = [
            self._sample_target_crop(
                hu,
                segmentation,
                target_mask,
                concept,
                scale=self.global_crops_scale,
                output_size=self.global_crops_size,
                kind="global",
                anchor_label=anchor_label,
            )
            for anchor_label in global_anchor_labels
        ]
        local_samples = [
            self._sample_target_crop(
                hu,
                segmentation,
                target_mask,
                concept,
                scale=self.local_crops_scale,
                output_size=self.local_crops_size,
                kind="local",
            )
            for _ in range(self.local_crops_number)
        ]
        global_views = [
            self._make_view(
                source,
                output_size=self.global_crops_size,
                blur_probability=blur_probability,
                solarize_probability=solarize_probability,
            )
            for (source, _, _), blur_probability, solarize_probability in zip(
                global_samples, (1.0, 0.1), (0.0, 0.2), strict=True
            )
        ]
        local_views = [
            self._make_view(source, output_size=self.local_crops_size, blur_probability=0.5)
            for source, _, _ in local_samples
        ]
        source_view = self._make_view(
            hu,
            output_size=self.global_crops_size,
            blur_probability=0.0,
            stochastic_window=False,
            photometric=False,
        )
        source_mask = self._resize_mask(target_mask, self.global_crops_size)
        return {
            "concept": concept,
            "source_view": source_view,
            "source_mask": source_mask,
            "global_crops": global_views,
            "global_masks": [mask for _, mask, _ in global_samples],
            "local_crops": local_views,
            "local_masks": [mask for _, mask, _ in local_samples],
            "crop_metadata": {
                "global": [metadata for _, _, metadata in global_samples],
                "local": [metadata for _, _, metadata in local_samples],
            },
        }
