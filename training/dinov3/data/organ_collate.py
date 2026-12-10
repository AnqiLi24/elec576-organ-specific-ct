"""DINOv3 collation for CT-RATE Organct Stage 2."""

from __future__ import annotations

import torch

from .collate import collate_data_and_cast


CONDITIONING_POSITIVE = 0
CONDITIONING_NEGATIVE = 1
CONDITIONING_NO_OFFSET = 2


def collate_organ_data_and_cast(
    samples_list,
    *,
    negative_query_probability: float = 0.0,
    no_offset_probability: float = 0.0,
    num_organs: int | None = None,
    **kwargs,
):
    negative_query_probability = float(negative_query_probability)
    no_offset_probability = float(no_offset_probability)
    if not 0 <= negative_query_probability <= 1:
        raise ValueError("negative_query_probability must be in [0, 1]")
    if not 0 <= no_offset_probability <= 1:
        raise ValueError("no_offset_probability must be in [0, 1]")
    if negative_query_probability + no_offset_probability >= 1:
        raise ValueError(
            "negative_query_probability + no_offset_probability must be < 1"
        )
    output = collate_data_and_cast(samples_list, **kwargs)
    samples, concept_ids = zip(*samples_list)
    batch_size = len(samples)
    source_organ_ids = torch.as_tensor(concept_ids, dtype=torch.long)
    inferred_num_organs = int(source_organ_ids.max().item()) + 1
    num_organs = inferred_num_organs if num_organs is None else int(num_organs)
    if num_organs <= 0 or bool((source_organ_ids < 0).any()) or bool(
        (source_organ_ids >= num_organs).any()
    ):
        raise ValueError("source organ IDs are incompatible with num_organs")

    # Keep the requested proportions exact within each per-rank batch.  The
    # random permutation still changes membership on every collate call.
    modes = torch.full(
        (batch_size,), CONDITIONING_POSITIVE, dtype=torch.long
    )
    permutation = torch.randperm(batch_size)
    num_no_offset = min(
        int(round(batch_size * no_offset_probability)), batch_size - 1
    )
    num_negative = min(
        int(round(batch_size * negative_query_probability)),
        batch_size - num_no_offset - 1,
    )
    modes[permutation[:num_no_offset]] = CONDITIONING_NO_OFFSET
    modes[
        permutation[num_no_offset : num_no_offset + num_negative]
    ] = CONDITIONING_NEGATIVE

    organ_ids = source_organ_ids.clone()
    for sample_index in torch.where(modes == CONDITIONING_NEGATIVE)[0].tolist():
        candidates = tuple(
            int(value)
            for value in samples[sample_index].get(
                "_absent_concept_ids", ()
            )
            if 0 <= int(value) < num_organs
            and int(value) != int(source_organ_ids[sample_index])
        )
        if not candidates:
            # This is only a defensive path for a slice containing every
            # concept. Do not fabricate a false empty-mask target.
            modes[sample_index] = CONDITIONING_POSITIVE
            continue
        selected = int(torch.randint(len(candidates), size=()).item())
        organ_ids[sample_index] = candidates[selected]

    no_offset_samples = modes == CONDITIONING_NO_OFFSET
    if bool(no_offset_samples.any()):
        if any("source_view" not in sample for sample in samples):
            raise ValueError(
                "no-offset training requires the complete-slice source_view"
            )
        global_crop_count = len(samples[0]["global_crops"])
        global_crops = output["collated_global_crops"].unflatten(
            0, (global_crop_count, batch_size)
        ).clone()
        source_views = torch.stack(
            [sample["source_view"] for sample in samples]
        ).to(dtype=global_crops.dtype)
        # Both global views become the deterministic full foreground slice.
        # iBOT still supplies distinct masking while avoiding extra 512px
        # views in every worker sample solely for the 10% no-offset branch.
        global_crops[:, no_offset_samples] = source_views[no_offset_samples]
        output["collated_global_crops"] = global_crops.flatten(0, 1)

    global_masks = torch.stack(
        [
            sample["global_masks"][crop_index]
            for crop_index in range(len(samples[0]["global_masks"]))
            for sample in samples
        ]
    ).unsqueeze(1)
    local_masks = torch.stack(
        [
            sample["local_masks"][crop_index]
            for crop_index in range(len(samples[0]["local_masks"]))
            for sample in samples
        ]
    ).unsqueeze(1)
    empty_target_samples = modes != CONDITIONING_POSITIVE
    if bool(empty_target_samples.any()):
        global_masks = global_masks.unflatten(
            0, (len(samples[0]["global_masks"]), batch_size)
        ).clone()
        global_masks[:, empty_target_samples] = False
        global_masks = global_masks.flatten(0, 1)
        local_masks = local_masks.unflatten(
            0, (len(samples[0]["local_masks"]), batch_size)
        ).clone()
        local_masks[:, empty_target_samples] = False
        local_masks = local_masks.flatten(0, 1)

    output["source_organ_ids"] = source_organ_ids
    output["organ_ids"] = organ_ids
    output["conditioning_modes"] = modes
    output["conditioning_enabled"] = modes != CONDITIONING_NO_OFFSET
    output["mask_supervision_enabled"] = modes != CONDITIONING_NO_OFFSET
    output["collated_global_masks"] = global_masks
    output["collated_local_masks"] = local_masks
    mode_names = ("positive", "negative", "no_offset")
    for sample_index, metadata in enumerate(output.get("sample_metadata", [])):
        metadata["source_concept_id"] = int(source_organ_ids[sample_index])
        metadata["query_concept_id"] = int(organ_ids[sample_index])
        metadata["conditioning_mode"] = mode_names[int(modes[sample_index])]
    return output
