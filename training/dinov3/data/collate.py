# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import random

import torch


def collate_data_and_cast(
    samples_list,
    mask_ratio_tuple,
    mask_probability,
    dtype,
    n_tokens=None,
    mask_generator=None,
    random_circular_shift=False,
    local_batch_size=None,
):
    n_global_crops = len(samples_list[0][0]["global_crops"])
    n_local_crops = len(samples_list[0][0]["local_crops"])

    collated_global_crops = torch.stack(
        [s[0]["global_crops"][i] for i in range(n_global_crops) for s in samples_list]
    )  # [n_global_crops, B, ...]
    collated_local_crops = torch.stack([s[0]["local_crops"][i] for i in range(n_local_crops) for s in samples_list])
    if "gram_teacher_crops" in samples_list[0][0]:
        collated_gram_teacher_crops = torch.stack(
            [s[0]["gram_teacher_crops"][i] for i in range(n_global_crops) for s in samples_list]
        )  # [n_global_crops, B, ...]
    else:
        collated_gram_teacher_crops = None

    if local_batch_size is not None:
        # multi-distillation case, number of masks is different because the number of samples masked
        # is different of the number of samples passed into the teacher initially
        B = n_global_crops * local_batch_size
    else:
        B = len(collated_global_crops)
    N = n_tokens
    n_samples_masked = int(B * mask_probability)
    probs = torch.linspace(*mask_ratio_tuple, n_samples_masked + 1)
    upperbound = 0
    masks_list = []
    for i in range(0, n_samples_masked):
        prob_max = probs[i + 1]
        mask = torch.BoolTensor(mask_generator(int(N * prob_max)))
        if random_circular_shift:  # apply le random circular shift to
            shift_x, shift_y = (
                random.randint(0, mask.shape[0] - 1),
                random.randint(0, mask.shape[1] - 1),
            )
            mask = torch.roll(mask, (shift_x, shift_y), (0, 1))
        masks_list.append(mask)
        upperbound += int(N * prob_max)
    for _ in range(n_samples_masked, B):
        masks_list.append(torch.BoolTensor(mask_generator(0)))

    random.shuffle(masks_list)

    collated_masks = torch.stack(masks_list).flatten(1)
    mask_indices_list = collated_masks.flatten().nonzero().flatten()

    masks_weight = (1 / collated_masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(collated_masks)[collated_masks]

    plane_ids = torch.tensor(
        [int(sample[0].get("_plane_id", -1)) for sample in samples_list],
        dtype=torch.long,
    )
    crop_counts = torch.tensor(
        [int(sample[0].get("_crop_stats", {}).get("crop_count", 0)) for sample in samples_list],
        dtype=torch.long,
    )
    crop_retry_counts = torch.tensor(
        [int(sample[0].get("_crop_stats", {}).get("retry_count", 0)) for sample in samples_list],
        dtype=torch.long,
    )
    crop_fallback_counts = torch.tensor(
        [int(sample[0].get("_crop_stats", {}).get("fallback_count", 0)) for sample in samples_list],
        dtype=torch.long,
    )
    crop_point_fallback_counts = torch.tensor(
        [int(sample[0].get("_crop_stats", {}).get("point_fallback_count", 0)) for sample in samples_list],
        dtype=torch.long,
    )
    crop_padding_rejection_counts = torch.tensor(
        [int(sample[0].get("_crop_stats", {}).get("padding_rejection_count", 0)) for sample in samples_list],
        dtype=torch.long,
    )
    crop_all_padding_counts = torch.tensor(
        [int(sample[0].get("_crop_stats", {}).get("all_padding_count", 0)) for sample in samples_list],
        dtype=torch.long,
    )
    slice_padding_rejection_counts = torch.tensor(
        [int(sample[0].get("_crop_stats", {}).get("slice_padding_rejection_count", 0)) for sample in samples_list],
        dtype=torch.long,
    )
    slice_body_rejection_counts = torch.tensor(
        [int(sample[0].get("_crop_stats", {}).get("slice_body_rejection_count", 0)) for sample in samples_list],
        dtype=torch.long,
    )
    slice_body_fractions = torch.tensor(
        [float(sample[0].get("_crop_stats", {}).get("slice_body_fraction", 0.0)) for sample in samples_list],
        dtype=torch.float32,
    )
    slice_plane_rejection_counts = torch.tensor(
        [int(sample[0].get("_crop_stats", {}).get("slice_plane_rejection_count", 0)) for sample in samples_list],
        dtype=torch.long,
    )
    crop_body_fraction_sums = torch.tensor(
        [float(sample[0].get("_crop_stats", {}).get("body_fraction_sum", 0.0)) for sample in samples_list],
        dtype=torch.float32,
    )
    global_crop_body_fraction_sums = torch.tensor(
        [float(sample[0].get("_crop_stats", {}).get("global_body_fraction_sum", 0.0)) for sample in samples_list],
        dtype=torch.float32,
    )
    local_crop_body_fraction_sums = torch.tensor(
        [float(sample[0].get("_crop_stats", {}).get("local_body_fraction_sum", 0.0)) for sample in samples_list],
        dtype=torch.float32,
    )
    crop_target_fraction_sums = torch.tensor(
        [float(sample[0].get("_crop_stats", {}).get("target_fraction_sum", 0.0)) for sample in samples_list],
        dtype=torch.float32,
    )
    global_crop_target_fraction_sums = torch.tensor(
        [float(sample[0].get("_crop_stats", {}).get("global_target_fraction_sum", 0.0)) for sample in samples_list],
        dtype=torch.float32,
    )
    local_crop_target_fraction_sums = torch.tensor(
        [float(sample[0].get("_crop_stats", {}).get("local_target_fraction_sum", 0.0)) for sample in samples_list],
        dtype=torch.float32,
    )
    global_crop_bbox_coverage_sums = torch.tensor(
        [float(sample[0].get("_crop_stats", {}).get("global_bbox_coverage_sum", 0.0)) for sample in samples_list],
        dtype=torch.float32,
    )
    crop_body_below_1pct_counts = torch.tensor(
        [int(sample[0].get("_crop_stats", {}).get("body_below_1pct_count", 0)) for sample in samples_list],
        dtype=torch.long,
    )
    crop_body_below_5pct_counts = torch.tensor(
        [int(sample[0].get("_crop_stats", {}).get("body_below_5pct_count", 0)) for sample in samples_list],
        dtype=torch.long,
    )
    sample_metadata = []
    for sample, _ in samples_list:
        metadata = dict(sample.get("_source_metadata", {}))
        metadata["crop_metadata"] = sample.get("_crop_metadata", {})
        sample_metadata.append(metadata)

    out = {
        "collated_global_crops": collated_global_crops.to(dtype),
        "collated_local_crops": collated_local_crops.to(dtype),
        "collated_masks": collated_masks,
        "mask_indices_list": mask_indices_list,
        "masks_weight": masks_weight,
        "upperbound": upperbound,
        "n_masked_patches": torch.full((1,), fill_value=mask_indices_list.shape[0], dtype=torch.long),
        "plane_ids": plane_ids,
        "crop_counts": crop_counts,
        "crop_retry_counts": crop_retry_counts,
        "crop_fallback_counts": crop_fallback_counts,
        "crop_point_fallback_counts": crop_point_fallback_counts,
        "crop_padding_rejection_counts": crop_padding_rejection_counts,
        "crop_all_padding_counts": crop_all_padding_counts,
        "slice_padding_rejection_counts": slice_padding_rejection_counts,
        "slice_body_rejection_counts": slice_body_rejection_counts,
        "slice_body_fractions": slice_body_fractions,
        "slice_plane_rejection_counts": slice_plane_rejection_counts,
        "crop_body_fraction_sums": crop_body_fraction_sums,
        "global_crop_body_fraction_sums": global_crop_body_fraction_sums,
        "local_crop_body_fraction_sums": local_crop_body_fraction_sums,
        "crop_target_fraction_sums": crop_target_fraction_sums,
        "global_crop_target_fraction_sums": global_crop_target_fraction_sums,
        "local_crop_target_fraction_sums": local_crop_target_fraction_sums,
        "global_crop_bbox_coverage_sums": global_crop_bbox_coverage_sums,
        "crop_body_below_1pct_counts": crop_body_below_1pct_counts,
        "crop_body_below_5pct_counts": crop_body_below_5pct_counts,
        "sample_metadata": sample_metadata,
    }
    if collated_gram_teacher_crops is not None:
        out["collated_gram_teacher_crops"] = collated_gram_teacher_crops.to(dtype)
    return out


# def get_batch_subset(collated_data_batch, target_bs):
def get_batch_subset(collated_data_batch, divide_by):
    old_bs = collated_data_batch["collated_global_crops"].shape[0] // 2
    target_bs = (old_bs + divide_by - 1) // divide_by
    collated_global_crops = (
        collated_data_batch["collated_global_crops"].unflatten(0, (2, old_bs)).narrow(1, 0, target_bs).flatten(0, 1)
    )
    collated_local_crops = (
        collated_data_batch["collated_local_crops"].unflatten(0, (-1, old_bs)).narrow(1, 0, target_bs).flatten(0, 1)
    )

    masks_old_bs = collated_data_batch["collated_masks"].shape[0] // 2
    masks_target_bs = masks_old_bs // divide_by
    collated_masks = (
        collated_data_batch["collated_masks"]
        .unflatten(0, (2, masks_old_bs))
        .narrow(1, 0, masks_target_bs)
        .flatten(0, 1)
    )
    mask_indices_list = collated_masks.flatten().nonzero().flatten()

    while mask_indices_list.shape[0] == 0:
        _unbind = list(collated_data_batch["collated_masks"].unbind(0))
        random.shuffle(_unbind)
        _bind = torch.stack(_unbind, dim=0)
        collated_masks = _bind.unflatten(0, (2, masks_old_bs)).narrow(1, 0, masks_target_bs).flatten(0, 1)
        mask_indices_list = collated_masks.flatten().nonzero().flatten()

    masks_weight = (1 / collated_masks.sum(-1).clamp(min=1.0)).unsqueeze(-1).expand_as(collated_masks)[collated_masks]
    upperbound = collated_data_batch["upperbound"]

    new_batch = {
        "collated_global_crops": collated_global_crops,
        "collated_local_crops": collated_local_crops,
        "collated_masks": collated_masks,
        "mask_indices_list": mask_indices_list,
        "masks_weight": masks_weight,
        "upperbound": upperbound,
        "n_masked_patches": torch.full((1,), fill_value=mask_indices_list.shape[0], dtype=torch.long),
    }

    for key in (
        "plane_ids",
        "crop_counts",
        "crop_retry_counts",
        "crop_fallback_counts",
        "crop_point_fallback_counts",
        "crop_padding_rejection_counts",
        "crop_all_padding_counts",
        "slice_padding_rejection_counts",
        "slice_body_rejection_counts",
        "slice_body_fractions",
        "slice_plane_rejection_counts",
        "crop_body_fraction_sums",
        "global_crop_body_fraction_sums",
        "local_crop_body_fraction_sums",
        "crop_target_fraction_sums",
        "global_crop_target_fraction_sums",
        "local_crop_target_fraction_sums",
        "global_crop_bbox_coverage_sums",
        "crop_body_below_1pct_counts",
        "crop_body_below_5pct_counts",
    ):
        if key in collated_data_batch:
            new_batch[key] = collated_data_batch[key].narrow(0, 0, target_bs)
    if "sample_metadata" in collated_data_batch:
        new_batch["sample_metadata"] = collated_data_batch["sample_metadata"][
            :target_bs
        ]

    for key in (
        "source_organ_ids",
        "organ_ids",
        "conditioning_modes",
        "conditioning_enabled",
        "mask_supervision_enabled",
    ):
        if key in collated_data_batch:
            new_batch[key] = collated_data_batch[key].narrow(0, 0, target_bs)
    if "collated_global_masks" in collated_data_batch:
        new_batch["collated_global_masks"] = (
            collated_data_batch["collated_global_masks"]
            .unflatten(0, (2, old_bs))
            .narrow(1, 0, target_bs)
            .flatten(0, 1)
        )
    if "collated_local_masks" in collated_data_batch:
        local_crop_count = (
            collated_data_batch["collated_local_masks"].shape[0] // old_bs
        )
        new_batch["collated_local_masks"] = (
            collated_data_batch["collated_local_masks"]
            .unflatten(0, (local_crop_count, old_bs))
            .narrow(1, 0, target_bs)
            .flatten(0, 1)
        )

    if "global_batch_size" in collated_data_batch.keys():
        new_batch["global_batch_size"] = collated_data_batch["global_batch_size"] // divide_by

    return new_batch
