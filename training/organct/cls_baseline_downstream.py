"""Whole-scan baseline for the weighted all-slice extractors: a plain DINOv3 backbone, no organ prompt.

`use_cls_baseline()` swaps the module globals of `core11_h5_downstream` and `nlst_core11_downstream`
(as `organs17_downstream.use_organs17()` does) so the same extractors -- same manifests, the same 64
endpoint-aligned axial frames, 512 px grayscale rendering, study sharding and resumable shards --
write two whole-scan readouts per volume instead of organ embeddings:

  cls         mean over the 64 frames of the normalised CLS token
  patch_mean  mean over the 64 frames of the mean normalised patch token

One forward pass per frame. Intended for the Stage-1 teacher (continued self-supervised CT
pretraining of DINOv3, before mask supervision), i.e. a CT-adapted DINOv3. Call once, before
building the model, in a process that does not also need the organ extractors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn

from dinov3.configs import DinoV3SetupArgs
from dinov3.configs.config import get_cfg_from_args
from dinov3.models import build_model_from_cfg

from . import core11_h5_downstream as core
from . import nlst_core11_downstream as nlst
from .ctrate_h5_downstream import render_hu_frames

READOUT_NAMES = ("cls", "patch_mean")
CTRATE_SHARD_FORMAT = "organct-wholescan-cls-all-slices-h5-v1"
NLST_SHARD_FORMAT = "organct-nlst-wholescan-cls-all-slices-h5-v1"
POOLING = "frame_mean_of_cls_and_patch_mean_all_slices"


def build_backbone_eval_model(config_path: Path, checkpoint_path: Path, device: torch.device):
    cfg = get_cfg_from_args(DinoV3SetupArgs(config_file=str(config_path), output_dir=None), strict=False)
    backbone, embed_dim = build_model_from_cfg(cfg, only_teacher=True)
    backbone.to_empty(device=device)
    model = nn.ModuleDict({"backbone": backbone})
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or "teacher" not in checkpoint:
        raise ValueError(f"not a consolidated teacher checkpoint: {checkpoint_path}")
    state = {k: v for k, v in checkpoint["teacher"].items() if k.startswith("backbone.")}
    message = model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    label = str(checkpoint.get("iteration", ""))
    digits = "".join(ch for ch in label if ch.isdigit())
    info: dict[str, Any] = {"iteration": int(digits) if digits else -1, "checkpoint_label": label,
                            "feature_dim": int(embed_dim), "ignored_checkpoint_keys": list(message.unexpected_keys)}
    del checkpoint
    return model, info


@torch.inference_mode()
def embed_wholescan_studies(model, hu, *, device, input_size, input_mode, frame_batch_size, amp):
    if hu.ndim != 4 or hu.shape[0] <= 0 or hu.shape[1] <= 0:
        raise ValueError("hu must be [studies, slices, height, width]")
    num_studies, slices_per_study = hu.shape[:2]
    flat_hu = hu.flatten(0, 1)
    study_ids = torch.arange(num_studies, device=device).repeat_interleave(slices_per_study)
    dim = int(model["backbone"].embed_dim)
    sums = torch.zeros(num_studies, len(READOUT_NAMES), dim, device=device, dtype=torch.float32)
    counts = torch.zeros(num_studies, len(READOUT_NAMES), device=device, dtype=torch.float32)
    for start in range(0, len(flat_hu), frame_batch_size):
        stop = min(start + frame_batch_size, len(flat_hu))
        images = render_hu_frames(flat_hu[start:stop].to(device, non_blocking=True),
                                  input_size=input_size, input_mode=input_mode)
        sel = study_ids[start:stop]
        with core._autocast(device, amp):
            out = model["backbone"].forward_features(images)
        frame = torch.stack([out["x_norm_clstoken"].float(), out["x_norm_patchtokens"].float().mean(1)], 1)
        sums.index_add_(0, sel, frame)
        counts.index_add_(0, sel, torch.ones(len(sel), len(READOUT_NAMES), device=device))
    if not torch.isfinite(sums).all():
        raise FloatingPointError("non-finite whole-scan accumulator")
    emb = sums / counts.clamp_min(1.0).unsqueeze(-1)
    # "soft_mask_mass" = frames pooled, "mean_soft_mask_area" = 1 (no mask)
    return emb.cpu(), counts.cpu(), torch.ones_like(counts).cpu()


def use_cls_baseline() -> tuple[str, ...]:
    core.CORE11_ORGAN_NAMES = READOUT_NAMES
    core.SHARD_FORMAT = CTRATE_SHARD_FORMAT
    core.POOLING_METHOD = POOLING
    core.build_core11_eval_model = build_backbone_eval_model
    core.embed_core11_studies = embed_wholescan_studies
    nlst.CORE11_ORGAN_NAMES = READOUT_NAMES
    nlst.SHARD_FORMAT = NLST_SHARD_FORMAT
    nlst.build_core11_eval_model = build_backbone_eval_model
    if hasattr(nlst, "POOLING_METHOD"):
        nlst.POOLING_METHOD = POOLING
    return READOUT_NAMES
