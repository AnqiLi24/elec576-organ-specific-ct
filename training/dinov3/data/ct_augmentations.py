# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with the
# DINOv3 License Agreement. organct additions are documented in
# inst_new.md.

"""HU-space multi-crop augmentation for CT DINOv3 continued pretraining."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torchvision.transforms import v2


PLANE_NAMES = ("axial", "coronal", "sagittal")
PLANE_TO_ID = {name: index for index, name in enumerate(PLANE_NAMES)}


class CTWindowTransform:
    """Map one HU slice to replicated grayscale or fixed semantic windows."""

    def __init__(
        self,
        input_mode: str,
        *,
        grayscale_window: Sequence[float] = (-1000.0, 1000.0),
        lung_window: Sequence[float] = (-1000.0, 400.0),
        soft_window: Sequence[float] = (-160.0, 240.0),
        wide_window: Sequence[float] = (-1000.0, 1500.0),
        bone_window: Sequence[float] = (-500.0, 1500.0),
        center_jitter_hu: float = 0.0,
        width_jitter_fraction: float = 0.0,
    ) -> None:
        self.input_mode = input_mode
        candidates = {
            "grayscale": (tuple(grayscale_window),),
            "lung_soft_wide": (
                tuple(lung_window),
                tuple(soft_window),
                tuple(wide_window),
            ),
            "lung_soft_bone": (
                tuple(lung_window),
                tuple(soft_window),
                tuple(bone_window),
            ),
        }
        if input_mode not in candidates:
            raise ValueError(f"unsupported CT input_mode {input_mode!r}")
        windows = candidates[input_mode]
        for window in windows:
            if len(window) != 2 or float(window[0]) >= float(window[1]):
                raise ValueError(f"invalid HU window {window}")
        self.windows = tuple((float(low), float(high)) for low, high in windows)
        self.center_jitter_hu = float(center_jitter_hu)
        self.width_jitter_fraction = float(width_jitter_fraction)
        if self.center_jitter_hu < 0:
            raise ValueError("center_jitter_hu must be non-negative")
        if not 0 <= self.width_jitter_fraction < 1:
            raise ValueError("width_jitter_fraction must be in [0, 1)")

    def __call__(self, hu: Tensor, *, stochastic: bool) -> Tensor:
        if hu.ndim != 2:
            raise ValueError(f"expected a 2-D HU slice, got {tuple(hu.shape)}")
        windows = torch.tensor(self.windows, dtype=torch.float32, device=hu.device)
        centers = windows.mean(dim=1)
        widths = windows[:, 1] - windows[:, 0]
        if stochastic and self.center_jitter_hu:
            shift = torch.empty((), device=hu.device).uniform_(
                -self.center_jitter_hu,
                self.center_jitter_hu,
            )
            centers = centers + shift
        if stochastic and self.width_jitter_fraction:
            scale = torch.empty((), device=hu.device).uniform_(
                1.0 - self.width_jitter_fraction,
                1.0 + self.width_jitter_fraction,
            )
            widths = widths * scale
        lower = centers - widths / 2
        channels = ((hu[None] - lower[:, None, None]) / widths[:, None, None]).clamp(0, 1)
        if self.input_mode == "grayscale":
            channels = channels.expand(3, -1, -1).clone()
        return channels


class CTDataAugmentationDINO:
    """Sample plane/slice and create DINO global/local views from raw HU."""

    def __init__(
        self,
        global_crops_scale: Sequence[float],
        local_crops_scale: Sequence[float],
        local_crops_number: int,
        *,
        global_crops_size: int = 256,
        local_crops_size: int = 112,
        gram_teacher_crops_size: int | None = None,
        input_mode: str = "grayscale",
        profile: str = "native_rgb",
        plane_weights: Sequence[float] = (0.5, 0.25, 0.25),
        flip_mode: str = "none",
        padding_hu: float = -1024.0,
        min_slice_body_fraction: float = 0.01,
        min_body_fraction: float = 0.05,
        body_threshold_hu: float = -900.0,
        crop_retries: int = 8,
        grayscale_window: Sequence[float] = (-1000.0, 1000.0),
        lung_window: Sequence[float] = (-1000.0, 400.0),
        soft_window: Sequence[float] = (-160.0, 240.0),
        wide_window: Sequence[float] = (-1000.0, 1500.0),
        bone_window: Sequence[float] = (-500.0, 1500.0),
        window_center_jitter_hu: float = 0.0,
        window_width_jitter_fraction: float = 0.0,
        brightness: float = 0.2,
        contrast: float = 0.2,
        gamma_range: Sequence[float] = (0.8, 1.2),
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.global_crops_scale = self._validate_scale(global_crops_scale)
        self.local_crops_scale = self._validate_scale(local_crops_scale)
        self.local_crops_number = int(local_crops_number)
        self.global_crops_size = int(global_crops_size)
        self.local_crops_size = int(local_crops_size)
        self.gram_teacher_crops_size = (
            None if gram_teacher_crops_size is None else int(gram_teacher_crops_size)
        )
        if self.local_crops_number < 1:
            raise ValueError("local_crops_number must be positive")
        if profile not in {"native_rgb", "ct_safe"}:
            raise ValueError(f"unsupported CT augmentation profile {profile!r}")
        self.profile = profile
        if flip_mode not in {"none", "horizontal"}:
            raise ValueError(f"unsupported flip_mode {flip_mode!r}")
        self.flip_mode = flip_mode
        self.padding_hu = float(padding_hu)
        self.min_slice_body_fraction = float(min_slice_body_fraction)

        weights = torch.tensor(tuple(float(value) for value in plane_weights))
        if weights.shape != (3,) or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("plane_weights must contain three non-negative values with positive sum")
        self.plane_probabilities = weights / weights.sum()

        self.min_body_fraction = float(min_body_fraction)
        self.body_threshold_hu = float(body_threshold_hu)
        self.crop_retries = int(crop_retries)
        if not 0 <= self.min_slice_body_fraction <= 1:
            raise ValueError("min_slice_body_fraction must be in [0, 1]")
        if not 0 <= self.min_body_fraction <= 1:
            raise ValueError("min_body_fraction must be in [0, 1]")
        if self.crop_retries < 1:
            raise ValueError("crop_retries must be positive")

        self.window = CTWindowTransform(
            input_mode,
            grayscale_window=grayscale_window,
            lung_window=lung_window,
            soft_window=soft_window,
            wide_window=wide_window,
            bone_window=bone_window,
            center_jitter_hu=window_center_jitter_hu,
            width_jitter_fraction=window_width_jitter_fraction,
        )
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.gamma_range = tuple(float(value) for value in gamma_range)
        if len(self.gamma_range) != 2 or not 0 < self.gamma_range[0] <= self.gamma_range[1]:
            raise ValueError("gamma_range must contain two positive ordered values")
        self.native_color_jitter = v2.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.2,
            hue=0.1,
        )
        self.native_grayscale = v2.RandomGrayscale(p=1.0)
        self.blur = v2.GaussianBlur(kernel_size=9, sigma=(0.1, 2.0))
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
        if self.mean.shape != (3, 1, 1) or self.std.shape != (3, 1, 1):
            raise ValueError("mean and std must each contain three values")

    @staticmethod
    def _validate_scale(scale: Sequence[float]) -> tuple[float, float]:
        values = tuple(float(value) for value in scale)
        if len(values) != 2 or not 0 < values[0] <= values[1] <= 1:
            raise ValueError(f"invalid crop scale {values}")
        return values

    def _sample_plane_and_slice(
        self, sample: Mapping[str, object]
    ) -> tuple[Tensor, str, int]:
        hu, plane, slice_index, _, _, _, _ = self._sample_plane_and_slice_with_stats(sample)
        return hu, plane, slice_index

    def _sample_plane_and_slice_with_stats(
        self, sample: Mapping[str, object]
    ) -> tuple[Tensor, str, int, int, int, float, int]:
        layout = str(sample.get("volume_layout", "DHW")).upper()
        if sorted(layout) != ["D", "H", "W"]:
            raise ValueError(f"invalid volume_layout {layout!r}")
        def candidate_planes():
            """Draw one preferred plane; sample fallbacks only if it is exhausted."""

            remaining = self.plane_probabilities.clone()
            while bool(remaining.sum() > 0):
                plane_id = int(torch.multinomial(remaining, 1).item())
                remaining[plane_id] = 0
                yield PLANE_NAMES[plane_id]

        def plane_axis(plane: str) -> int:
            return {
                "axial": layout.index("D"),
                "coronal": layout.index("H"),
                "sagittal": layout.index("W"),
            }[plane]

        def candidate_indices(plane: str, axis_length: int):
            start, stop = 0, axis_length
            valid_ranges = sample.get("valid_ranges", {})
            if isinstance(valid_ranges, Mapping) and plane in valid_ranges:
                start, stop = (int(value) for value in valid_ranges[plane])
            if not 0 <= start < stop <= axis_length:
                raise ValueError(
                    f"invalid {plane} range [{start}, {stop}) for axis length {axis_length}"
                )
            # Preserve the original/common RNG contract: one uniform slice draw.
            # Only an invalid first slice pays for a permutation of the remaining
            # indices. This keeps validity exhaustive without consuming hundreds
            # of crop RNG draws for the >99% fast path.
            count = stop - start
            first = int(torch.randint(start, stop, size=()).item())
            yield first
            if count == 1:
                return
            first_offset = first - start
            for offset in torch.randperm(count - 1).tolist():
                offset = int(offset)
                if offset >= first_offset:
                    offset += 1
                yield start + offset

        def is_all_padding(array: np.ndarray) -> bool:
            return bool(np.all(np.asarray(array) == self.padding_hu))

        def body_fraction(array: np.ndarray) -> float:
            return float(np.mean(np.asarray(array) > self.body_threshold_hu))

        padding_rejections = 0
        body_rejections = 0
        plane_rejections = 0
        array = None
        selected_body_fraction = 0.0
        slice_index = -1
        selected_plane = None
        attempted_planes: list[str] = []
        if "hu_h5_path" in sample:
            if layout != "DHW":
                raise ValueError("chunked HDF5 HU caches must use DHW layout")
            import h5py

            path = str(sample["hu_h5_path"])
            with h5py.File(path, "r") as handle:
                for plane in candidate_planes():
                    attempted_planes.append(plane)
                    axis = plane_axis(plane)
                    plane_dataset_name = f"hu_{plane}"
                    dataset = handle.get(plane_dataset_name)
                    slice_first = dataset is not None
                    if dataset is None:
                        dataset = handle.get("hu")
                    if dataset is None:
                        raise ValueError(
                            f"{path}: missing HDF5 dataset {plane_dataset_name!r} "
                            "and legacy dataset hu"
                        )
                    if dataset.ndim != 3 or not np.issubdtype(dataset.dtype, np.number):
                        raise ValueError(
                            f"{path}: HDF5 {dataset.name!r} must be a numeric 3-D dataset"
                        )
                    if bool(sample.get("require_int16", False)) and dataset.dtype != np.int16:
                        raise ValueError(f"{path}: expected int16 HU cache, got {dataset.dtype}")
                    axis_length = int(dataset.shape[0] if slice_first else dataset.shape[axis])
                    for candidate in candidate_indices(plane, axis_length):
                        if slice_first or axis == 0:
                            candidate_array = dataset[candidate, :, :]
                        elif axis == 1:
                            candidate_array = dataset[:, candidate, :]
                        else:
                            candidate_array = dataset[:, :, candidate]
                        if is_all_padding(candidate_array):
                            padding_rejections += 1
                            continue
                        candidate_body_fraction = body_fraction(candidate_array)
                        if candidate_body_fraction >= self.min_slice_body_fraction:
                            array = candidate_array
                            selected_body_fraction = candidate_body_fraction
                            selected_plane = plane
                            slice_index = candidate
                            break
                        body_rejections += 1
                    if array is not None:
                        break
                    plane_rejections += 1
                if array is None:
                    raise ValueError(
                        f"{path}: no slice in enabled planes {attempted_planes} has body "
                        f"fraction >= {self.min_slice_body_fraction:g}"
                    )
        elif "hu_volume" in sample:
            volume = np.asarray(sample["hu_volume"])
            if volume.ndim != 3:
                raise ValueError(f"expected 3-D HU volume, got {volume.shape}")
            for plane in candidate_planes():
                attempted_planes.append(plane)
                axis = plane_axis(plane)
                for candidate in candidate_indices(plane, int(volume.shape[axis])):
                    candidate_array = np.take(volume, candidate, axis=axis)
                    if is_all_padding(candidate_array):
                        padding_rejections += 1
                        continue
                    candidate_body_fraction = body_fraction(candidate_array)
                    if candidate_body_fraction >= self.min_slice_body_fraction:
                        array = candidate_array
                        selected_body_fraction = candidate_body_fraction
                        selected_plane = plane
                        slice_index = candidate
                        break
                    body_rejections += 1
                if array is not None:
                    break
                plane_rejections += 1
            if array is None:
                study_id = str(sample.get("study_id", "<unknown>"))
                raise ValueError(
                    f"{study_id}: no slice in enabled planes {attempted_planes} has body "
                    f"fraction >= {self.min_slice_body_fraction:g}"
                )
        else:
            raise ValueError("CT transform input needs 'hu_volume' or 'hu_h5_path'")

        hu = torch.as_tensor(np.asarray(array), dtype=torch.float32)
        if hu.ndim != 2 or not torch.isfinite(hu).all():
            raise ValueError("sampled HU slice must be finite and 2-D")
        if bool(torch.all(hu == self.padding_hu)):
            raise RuntimeError("internal error: all-padding slice escaped rejection")
        assert selected_plane is not None
        return (
            hu,
            selected_plane,
            slice_index,
            padding_rejections,
            body_rejections,
            selected_body_fraction,
            plane_rejections,
        )

    @staticmethod
    def _random_resized_crop_params(
        height: int,
        width: int,
        scale: tuple[float, float],
        ratio: tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
    ) -> tuple[int, int, int, int]:
        area = height * width
        log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
        for _ in range(10):
            target_area = area * float(torch.empty(()).uniform_(*scale))
            aspect_ratio = math.exp(float(torch.empty(()).uniform_(*log_ratio)))
            crop_width = round(math.sqrt(target_area * aspect_ratio))
            crop_height = round(math.sqrt(target_area / aspect_ratio))
            if 0 < crop_width <= width and 0 < crop_height <= height:
                top = int(torch.randint(0, height - crop_height + 1, size=()).item())
                left = int(torch.randint(0, width - crop_width + 1, size=()).item())
                return top, left, crop_height, crop_width
        input_ratio = width / height
        if input_ratio < ratio[0]:
            crop_width = width
            crop_height = round(crop_width / ratio[0])
        elif input_ratio > ratio[1]:
            crop_height = height
            crop_width = round(crop_height * ratio[1])
        else:
            crop_height, crop_width = height, width
        return (
            (height - crop_height) // 2,
            (width - crop_width) // 2,
            crop_height,
            crop_width,
        )

    def _sample_crop(self, hu: Tensor, scale: tuple[float, float]) -> tuple[Tensor, dict[str, float | int]]:
        height, width = hu.shape
        selected = None
        selected_fraction = 0.0
        best = None
        best_fraction = -1.0
        accepted = False
        attempts = 0
        padding_rejections = 0
        for attempts in range(1, self.crop_retries + 1):
            top, left, crop_height, crop_width = self._random_resized_crop_params(height, width, scale)
            selected = (top, left, crop_height, crop_width)
            crop = hu[top : top + crop_height, left : left + crop_width]
            all_padding = bool(torch.all(crop == self.padding_hu))
            padding_rejections += int(all_padding)
            selected_fraction = float((crop > self.body_threshold_hu).float().mean())
            if not all_padding and selected_fraction > best_fraction:
                best = selected
                best_fraction = selected_fraction
            if not all_padding and selected_fraction >= self.min_body_fraction:
                accepted = True
                break
        assert selected is not None
        if not accepted and best is not None and best_fraction > 0:
            # A bounded rejection sampler must still terminate on very peripheral
            # slices.  Keep the most informative native RRC candidate rather than
            # the last random attempt; the fallback remains stochastic but cannot
            # make a low-signal draw worse.
            selected = best
        top, left, crop_height, crop_width = selected
        if not accepted:
            selected_source = hu[top : top + crop_height, left : left + crop_width]
            if best is None or bool(torch.all(selected_source == self.padding_hu)):
                # If every RRC candidate missed the patient, preserve the final
                # sampled shape and reposition it around a random non-air-tissue
                # pixel.  All-air synthetic/test slices fall back to any real CT
                # pixel, while main training has already required >=1% tissue.
                valid_pixels = torch.nonzero(hu > self.body_threshold_hu, as_tuple=False)
                if valid_pixels.numel() == 0:
                    valid_pixels = torch.nonzero(hu != self.padding_hu, as_tuple=False)
                if valid_pixels.numel() == 0:
                    raise RuntimeError("cannot construct a valid crop from an all-padding slice")
                point = valid_pixels[int(torch.randint(len(valid_pixels), size=()).item())]
                row, column = (int(value) for value in point.tolist())
                row_offset = int(torch.randint(crop_height, size=()).item())
                column_offset = int(torch.randint(crop_width, size=()).item())
                top = min(max(row - row_offset, 0), height - crop_height)
                left = min(max(column - column_offset, 0), width - crop_width)
        source = hu[top : top + crop_height, left : left + crop_width]
        if bool(torch.all(source == self.padding_hu)):
            raise RuntimeError("internal error: all-padding crop escaped rejection")
        all_padding = False
        selected_fraction = float((source > self.body_threshold_hu).float().mean())
        if self.flip_mode == "horizontal" and bool(torch.rand(()) < 0.5):
            source = source.flip(-1)
        return source, {
            "top": top,
            "left": left,
            "source_height": crop_height,
            "source_width": crop_width,
            "attempts": attempts,
            "retries": attempts - 1,
            "fallback": int(not accepted),
            "padding_rejections": padding_rejections,
            "all_padding": int(all_padding),
            "body_fraction": selected_fraction,
            "source_area_fraction": crop_height * crop_width / float(height * width),
        }

    @staticmethod
    def _resize_hu(hu: Tensor, output_size: int) -> Tensor:
        return F.interpolate(
            hu[None, None],
            size=(output_size, output_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )[0, 0]

    def _native_rgb(self, channels: Tensor, *, blur_probability: float, solarize_probability: float) -> Tensor:
        if bool(torch.rand(()) < 0.8):
            channels = self.native_color_jitter(channels)
        if bool(torch.rand(()) < 0.2):
            channels = self.native_grayscale(channels)
        if blur_probability and bool(torch.rand(()) < blur_probability):
            channels = self.blur(channels)
        if solarize_probability and bool(torch.rand(()) < solarize_probability):
            channels = torch.where(channels >= 0.5, 1.0 - channels, channels)
        return channels.clamp(0, 1)

    def _ct_safe(self, channels: Tensor, *, blur_probability: float) -> Tensor:
        if self.brightness:
            factor = float(torch.empty(()).uniform_(1 - self.brightness, 1 + self.brightness))
            channels = channels * factor
        if self.contrast:
            factor = float(torch.empty(()).uniform_(1 - self.contrast, 1 + self.contrast))
            channel_means = channels.mean(dim=(-2, -1), keepdim=True)
            channels = (channels - channel_means) * factor + channel_means
        if self.gamma_range[0] != 1 or self.gamma_range[1] != 1:
            gamma = float(torch.empty(()).uniform_(*self.gamma_range))
            channels = channels.clamp(0, 1).pow(gamma)
        if blur_probability and bool(torch.rand(()) < blur_probability):
            channels = self.blur(channels)
        return channels.clamp(0, 1)

    def _make_view(
        self,
        hu: Tensor,
        *,
        output_size: int,
        blur_probability: float,
        solarize_probability: float = 0.0,
        stochastic_window: bool = True,
        photometric: bool = True,
    ) -> Tensor:
        resized = self._resize_hu(hu, output_size)
        channels = self.window(resized, stochastic=stochastic_window)
        if photometric:
            if self.profile == "native_rgb":
                channels = self._native_rgb(
                    channels,
                    blur_probability=blur_probability,
                    solarize_probability=solarize_probability,
                )
            else:
                channels = self._ct_safe(channels, blur_probability=blur_probability)
        return (channels - self.mean) / self.std

    def __call__(self, sample: Mapping[str, object]) -> dict[str, object]:
        (
            hu,
            plane,
            slice_index,
            slice_padding_rejections,
            slice_body_rejections,
            slice_body_fraction,
            slice_plane_rejections,
        ) = self._sample_plane_and_slice_with_stats(sample)
        global_sources_with_stats = [
            self._sample_crop(hu, self.global_crops_scale) for _ in range(2)
        ]
        global_crops = [
            self._make_view(
                source,
                output_size=self.global_crops_size,
                blur_probability=blur_probability,
                solarize_probability=solarize_probability,
            )
            for (source, _), blur_probability, solarize_probability in zip(
                global_sources_with_stats,
                (1.0, 0.1),
                (0.0, 0.2),
                strict=True,
            )
        ]
        local_sources_with_stats = [
            self._sample_crop(hu, self.local_crops_scale)
            for _ in range(self.local_crops_number)
        ]
        local_crops = [
            self._make_view(
                source,
                output_size=self.local_crops_size,
                blur_probability=0.5,
            )
            for source, _ in local_sources_with_stats
        ]
        crop_stats = [item[1] for item in global_sources_with_stats + local_sources_with_stats]
        global_crop_stats = [item[1] for item in global_sources_with_stats]
        local_crop_stats = [item[1] for item in local_sources_with_stats]
        global_crop_metadata = [
            dict(stats, output_size=self.global_crops_size)
            for _, stats in global_sources_with_stats
        ]
        local_crop_metadata = [
            dict(stats, output_size=self.local_crops_size)
            for _, stats in local_sources_with_stats
        ]
        output: dict[str, object] = {
            "weak_flag": True,
            "global_crops": global_crops,
            "local_crops": local_crops,
            "offsets": (),
            "_plane_id": PLANE_TO_ID[plane],
            "_source_metadata": {
                "study_id": str(sample.get("study_id", "")),
                "relative_path": str(sample.get("relative_path", "")),
                "plane": plane,
                "slice_index": slice_index,
                "slice_padding_rejections": slice_padding_rejections,
                "slice_body_rejections": slice_body_rejections,
                "slice_body_fraction": slice_body_fraction,
                "slice_plane_rejections": slice_plane_rejections,
                "input_mode": self.window.input_mode,
                "augmentation_profile": self.profile,
                "flip_mode": self.flip_mode,
            },
            "_crop_stats": {
                "crop_count": len(crop_stats),
                "retry_count": sum(int(item["retries"]) for item in crop_stats),
                "fallback_count": sum(int(item["fallback"]) for item in crop_stats),
                "padding_rejection_count": sum(
                    int(item["padding_rejections"]) for item in crop_stats
                ),
                "all_padding_count": sum(int(item["all_padding"]) for item in crop_stats),
                "slice_padding_rejection_count": slice_padding_rejections,
                "slice_body_rejection_count": slice_body_rejections,
                "slice_body_fraction": slice_body_fraction,
                "slice_plane_rejection_count": slice_plane_rejections,
                "body_fraction_sum": sum(float(item["body_fraction"]) for item in crop_stats),
                "global_body_fraction_sum": sum(
                    float(item["body_fraction"]) for item in global_crop_stats
                ),
                "local_body_fraction_sum": sum(
                    float(item["body_fraction"]) for item in local_crop_stats
                ),
                "body_below_1pct_count": sum(
                    int(float(item["body_fraction"]) < 0.01) for item in crop_stats
                ),
                "body_below_5pct_count": sum(
                    int(float(item["body_fraction"]) < 0.05) for item in crop_stats
                ),
            },
            "_crop_metadata": {
                "global": global_crop_metadata,
                "local": local_crop_metadata,
            },
        }
        if self.gram_teacher_crops_size is not None:
            output["gram_teacher_crops"] = [
                self._make_view(
                    source,
                    output_size=self.gram_teacher_crops_size,
                    blur_probability=0.0,
                    stochastic_window=False,
                    photometric=False,
                )
                for source, _ in global_sources_with_stats
            ]
        return output
