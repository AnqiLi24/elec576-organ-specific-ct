"""Rank-zero contact sheets for CT DINO global and local crops."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor


_IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
_IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225))[:, None, None]


def _to_rgb_image(tensor: Tensor, size: int) -> Image.Image:
    image = tensor.detach().to(device="cpu", dtype=torch.float32)
    image = (image * _IMAGENET_STD + _IMAGENET_MEAN).clamp_(0, 1)
    array = (
        image.mul(255)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 0)
        .contiguous()
        .numpy()
    )
    output = Image.fromarray(np.asarray(array), mode="RGB")
    if output.size != (size, size):
        output = output.resize((size, size), resample=Image.Resampling.BILINEAR)
    return output


def _overlay_mask(image: Image.Image, mask: Tensor | None, alpha: float = 0.42) -> Image.Image:
    if mask is None:
        return image
    array = mask.detach().to(device="cpu").squeeze().bool().numpy().astype(np.uint8) * 255
    mask_image = Image.fromarray(array, mode="L").resize(image.size, Image.Resampling.NEAREST)
    red = Image.new("RGB", image.size, (255, 36, 36))
    blended = Image.blend(image.convert("RGB"), red, alpha)
    output = image.convert("RGB")
    output.paste(blended, mask=mask_image)
    return output


def _crop_label(prefix: str, crop_index: int, records: list[dict]) -> str:
    if crop_index >= len(records):
        return f"{prefix} {crop_index}"
    record = records[crop_index]
    return (
        f"{prefix} {crop_index} | "
        f"xy=({record.get('left', '?')},{record.get('top', '?')}) "
        f"hw={record.get('source_height', '?')}x"
        f"{record.get('source_width', '?')} -> "
        f"{record.get('output_size', '?')}\n"
        f"body={float(record.get('body_fraction', float('nan'))):.2f} "
        f"retry={record.get('retries', '?')} "
        f"fallback={record.get('fallback', '?')} "
        f"point={record.get('point_fallback', '?')}\n"
        f"padrej={record.get('padding_rejections', '?')} "
        f"allpad={record.get('all_padding', '?')}"
    )


def _sample_count(data: dict[str, object], key: str, sample_index: int) -> int | str:
    value = data.get(key)
    if isinstance(value, Tensor) and value.ndim > 0 and sample_index < value.shape[0]:
        return int(value[sample_index].detach().to(device="cpu").item())
    return "?"


def save_ct_crop_visualization(
    data: dict[str, object],
    *,
    output_dir: str | Path,
    iteration: int,
    n_local_crops: int,
    sample_index: int = 0,
) -> Path:
    """Save explicit student/teacher globals and all student locals for one CT.

    Standard DINOv3 feeds each global tensor to both the student and EMA
    teacher. The teacher panels therefore repeat the two global input pixels by
    design, but remain explicit so the 2+2+8 training contract is auditable.
    Collation is crop-major: ``crop_id * batch + sample_id``.
    """

    global_crops = data["collated_global_crops"]
    local_crops = data["collated_local_crops"]
    if not isinstance(global_crops, Tensor) or not isinstance(local_crops, Tensor):
        raise TypeError("collated crops must be tensors")
    if global_crops.shape[0] % 2:
        raise ValueError("expected exactly two global crops")
    batch_size = global_crops.shape[0] // 2
    if not 0 <= sample_index < batch_size:
        raise IndexError(
            f"sample_index {sample_index} outside local batch {batch_size}"
        )
    if local_crops.shape[0] != n_local_crops * batch_size:
        raise ValueError(
            "local crop count does not match configured crop-major layout"
        )

    sample_metadata = data.get("sample_metadata", [])
    metadata = (
        sample_metadata[sample_index]
        if isinstance(sample_metadata, list)
        and sample_index < len(sample_metadata)
        else {}
    )
    crop_metadata = metadata.get("crop_metadata", {})
    global_metadata = crop_metadata.get("global", [])
    local_metadata = crop_metadata.get("local", [])

    global_masks = data.get("collated_global_masks")
    local_masks = data.get("collated_local_masks")
    tiles: list[tuple[str, Tensor, Tensor | None]] = []
    for consumer in ("student global", "teacher global"):
        for crop_index in range(2):
            offset = crop_index * batch_size + sample_index
            tiles.append(
                (
                    _crop_label(consumer, crop_index, global_metadata),
                    global_crops[offset],
                    global_masks[offset] if isinstance(global_masks, Tensor) else None,
                )
            )
    for crop_index in range(n_local_crops):
        offset = crop_index * batch_size + sample_index
        tiles.append(
            (
                _crop_label("student local", crop_index, local_metadata),
                local_crops[offset],
                local_masks[offset] if isinstance(local_masks, Tensor) else None,
            )
        )

    tile_size = 256
    label_height = 46
    title_height = 54
    columns = 4
    rows = math.ceil(len(tiles) / columns)
    sheet = Image.new(
        "RGB",
        (
            columns * tile_size,
            title_height + rows * (tile_size + label_height),
        ),
        color=(12, 12, 12),
    )
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (8, 7),
        (
            f"iter {iteration} | {metadata.get('concept', 'unknown concept')} | "
            f"{metadata.get('volume_id', metadata.get('study_id', 'unknown study'))} | "
            f"{metadata.get('plane', '?')} slice={metadata.get('slice_index', '?')} | "
            f"{metadata.get('input_mode', '?')} | "
            f"{metadata.get('augmentation_profile', '?')} | "
            f"flip={metadata.get('flip_mode', '?')}\n"
            f"slice_body={float(metadata.get('slice_body_fraction', float('nan'))):.3f} | "
            f"slice_padrej={metadata.get('slice_padding_rejections', _sample_count(data, 'slice_padding_rejection_counts', sample_index))} | "
            f"slice_bodyrej={metadata.get('slice_body_rejections', _sample_count(data, 'slice_body_rejection_counts', sample_index))} | "
            f"plane_fallback={metadata.get('slice_plane_rejections', _sample_count(data, 'slice_plane_rejection_counts', sample_index))}\n"
            f"crop_padrej={_sample_count(data, 'crop_padding_rejection_counts', sample_index)} | "
            f"allpad_crops={_sample_count(data, 'crop_all_padding_counts', sample_index)} | "
            f"crop_body<5%={_sample_count(data, 'crop_body_below_5pct_counts', sample_index)}"
        ),
        fill=(255, 255, 255),
    )
    for tile_index, (label, tensor, target_mask) in enumerate(tiles):
        row, column = divmod(tile_index, columns)
        x = column * tile_size
        y = title_height + row * (tile_size + label_height)
        sheet.paste(_to_rgb_image(tensor, tile_size), (x, y))
        draw.multiline_text(
            (x + 5, y + tile_size + 3),
            label,
            fill=(255, 255, 255),
            spacing=1,
        )

    directory = Path(output_dir).expanduser() / "crop_visualizations"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"iter_{iteration:07d}.png"
    temporary = path.with_suffix(".tmp")
    sheet.save(temporary, format="PNG")
    temporary.replace(path)
    return path


def save_organ_mask_visualization(
    data: dict[str, object],
    predictions: dict[str, Tensor],
    *,
    output_dir: str | Path,
    iteration: int,
    sample_index: int = 0,
) -> Path:
    """Save input/GT/student/EMA/error panels for the two global crops."""
    global_crops = data["collated_global_crops"]
    global_masks = data["collated_global_masks"]
    if not isinstance(global_crops, Tensor) or not isinstance(global_masks, Tensor):
        raise TypeError("mask visualization requires tensor crops and masks")
    batch_size = global_crops.shape[0] // 2
    metadata_list = data.get("sample_metadata", [])
    metadata = metadata_list[sample_index] if isinstance(metadata_list, list) and metadata_list else {}
    tile_size = 256
    label_height = 44
    columns = 5
    sheet = Image.new("RGB", (columns * tile_size, 48 + 2 * (tile_size + label_height)), (8, 8, 8))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (8, 8),
        f"iter {iteration} | source={metadata.get('concept', '?')} "
        f"query={metadata.get('query_concept_id', '?')} "
        f"mode={metadata.get('conditioning_mode', '?')} | "
        f"{metadata.get('volume_id', '?')} | {metadata.get('plane', '?')} "
        f"{metadata.get('slice_index', '?')}",
        fill=(255, 255, 255),
    )
    for crop_id in range(2):
        offset = crop_id * batch_size + sample_index
        image = _to_rgb_image(global_crops[offset], tile_size)
        gt = global_masks[offset].detach().cpu().squeeze().bool()
        student = predictions["student"][crop_id].detach().cpu().squeeze().float().clamp(0, 1)
        teacher = predictions["teacher"][crop_id].detach().cpu().squeeze().float().clamp(0, 1)
        gt_image = Image.fromarray(gt.numpy().astype(np.uint8) * 255, mode="L").convert("RGB")
        student_image = Image.fromarray(student.mul(255).byte().numpy(), mode="L").convert("RGB")
        teacher_image = Image.fromarray(teacher.mul(255).byte().numpy(), mode="L").convert("RGB")
        pred_bool = student >= 0.5
        error = np.zeros((*gt.shape, 3), dtype=np.uint8)
        error[np.asarray(pred_bool & ~gt)] = (255, 48, 48)
        error[np.asarray(~pred_bool & gt)] = (48, 120, 255)
        error_image = Image.fromarray(error, mode="RGB")
        panels = (image, gt_image, student_image, teacher_image, error_image)
        labels = ("input", "GT", "student sigmoid", "EMA teacher", "error red=FP blue=FN")
        for column, (panel, label) in enumerate(zip(panels, labels, strict=True)):
            x = column * tile_size
            y = 48 + crop_id * (tile_size + label_height)
            sheet.paste(panel.resize((tile_size, tile_size), Image.Resampling.NEAREST), (x, y))
            crop_metadata = metadata.get("crop_metadata", {}).get("global", [])
            crop_stats = crop_metadata[crop_id] if crop_id < len(crop_metadata) else {}
            target_fraction = float(crop_stats.get("target_fraction", 0.0))
            bbox_coverage = float(crop_stats.get("bbox_coverage", 0.0))
            fallback = int(crop_stats.get("fallback", 0))
            point_fallback = int(crop_stats.get("point_fallback", 0))
            draw.text(
                (x + 4, y + tile_size + 4),
                f"global {crop_id} | {label}\n"
                f"target={target_fraction:.3f} bbox={bbox_coverage:.2f} "
                f"fb={fallback} point={point_fallback}",
                fill=(255, 255, 255),
            )
    directory = Path(output_dir).expanduser() / "mask_visualizations"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"iter_{iteration:07d}.png"
    temporary = path.with_suffix(".tmp")
    sheet.save(temporary, format="PNG")
    temporary.replace(path)
    return path
