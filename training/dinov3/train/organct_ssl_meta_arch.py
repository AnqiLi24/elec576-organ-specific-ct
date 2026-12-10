"""Organ-conditioned extension of the native DINOv3 SSL training stack."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import dinov3.distributed as distributed
from dinov3.checkpointer import init_fsdp_model_from_checkpoint
from dinov3.data import OrganAwareCTDataAugmentation
from dinov3.data.organ_concepts import get_stage2_concept_set
from dinov3.train.ssl_meta_arch import SSLMetaArch


logger = logging.getLogger("dinov3")


def soft_dice_loss_with_logits(
    logits: Tensor,
    targets: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    return soft_dice_loss_per_sample(logits, targets, eps=eps).mean()


def soft_dice_loss_per_sample(
    logits: Tensor,
    targets: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    probs = torch.sigmoid(logits).flatten(1)
    targets = targets.flatten(1)
    numerator = 2.0 * (probs * targets).sum(dim=1)
    denominator = probs.sum(dim=1) + targets.sum(dim=1)
    return 1.0 - ((numerator + eps) / (denominator + eps))


class ConvGNAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        groups = min(32, out_channels)
        while out_channels % groups != 0 and groups > 1:
            groups -= 1
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
        )


class MaskDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = ConvGNAct(in_channels, out_channels)
        self.conv2 = ConvGNAct(out_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        x = F.interpolate(
            x,
            scale_factor=2.0,
            mode="bilinear",
            align_corners=False,
        )
        return self.conv2(self.conv1(x))


class MaskDecoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        decoder_channels=(256, 128, 64, 32),
    ):
        super().__init__()
        self.stem = ConvGNAct(embed_dim, decoder_channels[0])
        blocks = []
        in_channels = decoder_channels[0]
        for out_channels in decoder_channels[1:]:
            blocks.append(MaskDecoderBlock(in_channels, out_channels))
            in_channels = out_channels
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, patch_tokens: Tensor) -> Tensor:
        batch_size, num_patches, hidden_dim = patch_tokens.shape
        side = int(num_patches**0.5)
        if side * side != num_patches:
            raise ValueError(
                f"expected a square patch grid, got {num_patches} patches"
            )
        x = patch_tokens.transpose(1, 2).reshape(
            batch_size,
            hidden_dim,
            side,
            side,
        )
        x = self.stem(x.contiguous())
        for block in self.blocks:
            x = block(x)
        x = F.interpolate(
            x,
            scale_factor=2.0,
            mode="bilinear",
            align_corners=False,
        )
        return self.head(x)


class OrganConditioner(nn.Module):
    """Identifiable Organct conditioner with concept-relative strength."""

    def __init__(
        self,
        num_organs: int,
        embed_dim: int,
        *,
        alpha_init: float = 0.13,
    ):
        super().__init__()
        if alpha_init <= 0:
            raise ValueError("alpha_init must be positive")
        self.embedding = nn.Embedding(num_organs, embed_dim)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.relative_log_scale = nn.Embedding(num_organs, 1)
        nn.init.zeros_(self.relative_log_scale.weight)
        raw_alpha = torch.log(torch.expm1(torch.tensor(float(alpha_init))))
        self.raw_alpha = nn.Parameter(raw_alpha.reshape(1))

    @property
    def alpha(self) -> Tensor:
        return F.softplus(self.raw_alpha)

    def reset_parameters(self, *, alpha_init: float) -> None:
        if alpha_init <= 0:
            raise ValueError("alpha_init must be positive")
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.zeros_(self.relative_log_scale.weight)
        with torch.no_grad():
            self.raw_alpha.copy_(
                torch.log(torch.expm1(self.raw_alpha.new_tensor(alpha_init)))
            )

    def forward(self, organ_ids: Tensor) -> Tensor:
        directions = F.normalize(self.embedding(organ_ids), dim=-1)
        log_scale = self.relative_log_scale(organ_ids)
        centered_log_scale = log_scale - self.relative_log_scale.weight.mean()
        relative_scale = centered_log_scale.exp()
        return self.alpha * relative_scale * directions


class OrganctSSLMetaArch(SSLMetaArch):
    """DINOv3 DINO/iBOT training plus organ conditioning and mask prediction."""

    def __init__(self, cfg):
        if cfg.distillation.enabled:
            raise ValueError("Organct stage does not support distillation")
        if cfg.gram.use_loss:
            raise ValueError("Organct stage does not support Gram anchoring")
        super().__init__(cfg)
        self.num_organs = int(cfg.organct.num_organs)
        if self.num_organs <= 0:
            raise ValueError("organct.num_organs must be positive")
        # The vocabulary is named once, in train.dataset_path. Reading it back
        # from there keeps the concept names attached to metrics without adding
        # a second source of truth that could drift from the dataset.
        dataset_path = str(cfg.train.dataset_path)
        self.stage2_concept_set = "expanded18"
        for field in dataset_path.split(":"):
            if field.startswith("concept_set="):
                self.stage2_concept_set = field.split("=", 1)[1]
                break
        self.mask_prediction_weight = float(
            cfg.organct.mask_prediction_weight
        )
        self.mask_prediction_bce_weight = float(
            cfg.organct.mask_prediction_bce_weight
        )
        self.mask_prediction_dice_weight = float(
            cfg.organct.mask_prediction_dice_weight
        )
        self.decoder_only_warmup_steps = int(cfg.organct.decoder_only_warmup_steps)
        self.conditioner_alpha_init = float(
            cfg.organct.get("conditioner_alpha_init", 0.13)
        )
        self.negative_query_probability = float(
            cfg.organct.get("negative_query_probability", 0.0)
        )
        self.no_offset_probability = float(
            cfg.organct.get("no_offset_probability", 0.0)
        )
        self.negative_mask_loss_weight = float(
            cfg.organct.get("negative_mask_loss_weight", 1.0)
        )
        self.negative_mask_mass_weight = float(
            cfg.organct.get("negative_mask_mass_weight", 0.0)
        )
        if not 0 <= self.negative_query_probability <= 1:
            raise ValueError("organct.negative_query_probability must be in [0, 1]")
        if not 0 <= self.no_offset_probability <= 1:
            raise ValueError("organct.no_offset_probability must be in [0, 1]")
        if self.negative_query_probability + self.no_offset_probability >= 1:
            raise ValueError(
                "negative_query_probability + no_offset_probability must be < 1"
            )
        if self.negative_mask_loss_weight <= 0:
            raise ValueError("organct.negative_mask_loss_weight must be positive")
        if self.negative_mask_mass_weight < 0:
            raise ValueError(
                "organct.negative_mask_mass_weight must be non-negative"
            )
        self._current_iteration = -1
        self._warmup_transition_done = False
        self._last_mask_visualization: dict[str, Tensor] | None = None
        self.student["organ_conditioner"] = OrganConditioner(
            self.num_organs,
            self.embed_dim,
            alpha_init=self.conditioner_alpha_init,
        )
        self.teacher["organ_conditioner"] = OrganConditioner(
            self.num_organs,
            self.embed_dim,
            alpha_init=self.conditioner_alpha_init,
        )
        self.student["mask_decoder"] = MaskDecoder(self.embed_dim)
        self.teacher["mask_decoder"] = MaskDecoder(self.embed_dim)
        self._organ_ids: Tensor | None = None
        self._global_supervision_masks: Tensor | None = None
        self._conditioning_enabled: Tensor | None = None
        self._conditioning_modes: Tensor | None = None
        self._concept_names = tuple(
            concept.name for concept in get_stage2_concept_set(self.stage2_concept_set)
        )
        if len(self._concept_names) != self.num_organs:
            raise RuntimeError(
                f"concept set {self.stage2_concept_set!r} has {len(self._concept_names)} "
                f"concepts but organct.num_organs is {self.num_organs}"
            )
        # Realized sampler counts. Deliberately plain attributes rather than
        # registered buffers: the training loop fills every model tensor with
        # nan / 2 ** (bits - 1) to catch uninitialised values, and 2 ** 63
        # overflows int64. Keeping them out of the state dict also keeps the
        # exported teacher clean. They are persisted beside the checkpoints by
        # save_sampler_histogram() so a resume continues rather than restarts.
        # Materialized lazily on the first batch: the meta-arch is constructed
        # under a meta device for FSDP, so anything allocated here has no data.
        self.sampler_concept_plane_mode_counts: Tensor | None = None
        self.sampler_source_to_negative_counts: Tensor | None = None

    def _reset_extra_modules(self, module_dict: nn.ModuleDict) -> None:
        conditioner = module_dict["organ_conditioner"]
        conditioner.reset_parameters(alpha_init=self.conditioner_alpha_init)
        for module in module_dict["mask_decoder"].modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                module.reset_parameters()
            elif isinstance(module, nn.GroupNorm):
                module.reset_parameters()

    def init_weights(self) -> None:
        resume_checkpoint = self.cfg.student.resume_from_teacher_chkpt
        self.cfg.student.resume_from_teacher_chkpt = ""
        try:
            super().init_weights()
        finally:
            self.cfg.student.resume_from_teacher_chkpt = resume_checkpoint

        self._reset_extra_modules(self.student)
        self.model_ema.load_state_dict(self.student.state_dict())
        if resume_checkpoint:
            logger.info(
                "Initializing Organct DINOv3 stage from %s",
                resume_checkpoint,
            )
            init_fsdp_model_from_checkpoint(
                self.student,
                resume_checkpoint,
                skip_load_keys=["dino_loss.center", "ibot_patch_loss.center"],
                keys_not_sharded=["backbone.rope_embed.periods", "qkv.bias_mask"],
                process_group=distributed.get_process_subgroup(),
                strict_loading=False,
            )
            self.model_ema.load_state_dict(self.student.state_dict())

    def build_data_augmentation_dino(self, cfg):
        if cfg.crops.gram_teacher_crops_size is not None:
            raise ValueError(
                "Organct paired augmentation does not emit Gram teacher crops"
            )
        return OrganAwareCTDataAugmentation(
            cfg.crops.global_crops_scale,
            cfg.crops.local_crops_scale,
            cfg.crops.local_crops_number,
            global_crops_size=cfg.crops.global_crops_size,
            local_crops_size=cfg.crops.local_crops_size,
            min_global_target_fraction=cfg.organct.min_global_target_fraction,
            min_local_target_fraction=cfg.organct.min_local_target_fraction,
            min_global_bbox_coverage=cfg.organct.min_global_bbox_coverage,
            min_global_target_pixels=cfg.organct.min_global_target_pixels,
            min_local_target_pixels=cfg.organct.min_local_target_pixels,
            target_crop_retries=cfg.organct.target_crop_retries,
            input_mode=cfg.ct.input_mode,
            profile=cfg.ct.augmentation_profile,
            flip_mode=cfg.ct.flip_mode,
            padding_hu=cfg.ct.padding_hu,
            min_slice_body_fraction=cfg.ct.min_slice_body_fraction,
            min_body_fraction=cfg.ct.min_body_fraction,
            body_threshold_hu=cfg.ct.body_threshold_hu,
            crop_retries=cfg.ct.crop_retries,
            grayscale_window=cfg.ct.windows.grayscale,
            lung_window=cfg.ct.windows.lung,
            soft_window=cfg.ct.windows.soft,
            wide_window=cfg.ct.windows.wide,
            bone_window=cfg.ct.windows.bone,
            window_center_jitter_hu=cfg.ct.window_jitter.center_hu,
            window_width_jitter_fraction=cfg.ct.window_jitter.width_fraction,
            brightness=cfg.ct.photometric.brightness,
            contrast=cfg.ct.photometric.contrast,
            gamma_range=cfg.ct.photometric.gamma_range,
            mean=cfg.crops.rgb_mean,
            std=cfg.crops.rgb_std,
        )

    def _sampler_tensors_to(self, device) -> None:
        if self.sampler_concept_plane_mode_counts is None:
            self.sampler_concept_plane_mode_counts = torch.zeros(
                self.num_organs, 3, 3, dtype=torch.int64, device=device
            )
            self.sampler_source_to_negative_counts = torch.zeros(
                self.num_organs, self.num_organs, dtype=torch.int64, device=device
            )
            return
        if self.sampler_concept_plane_mode_counts.device != device:
            self.sampler_concept_plane_mode_counts = (
                self.sampler_concept_plane_mode_counts.to(device)
            )
            self.sampler_source_to_negative_counts = (
                self.sampler_source_to_negative_counts.to(device)
            )

    def save_sampler_histogram(self, output_dir) -> None:
        """Write the globally reduced realized sampler counts next to the run.

        Reduction happens here rather than every step because the table is only
        read when it is written; a per-step collective would buy nothing.
        """
        import json as _json
        from pathlib import Path as _Path

        if self.sampler_concept_plane_mode_counts is None:
            return
        concept_plane_mode = self.sampler_concept_plane_mode_counts.clone()
        source_to_negative = self.sampler_source_to_negative_counts.clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(concept_plane_mode, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(source_to_negative, op=torch.distributed.ReduceOp.SUM)
            if torch.distributed.get_rank() != 0:
                return
        payload = {
            "concepts": list(self._concept_names),
            "planes": ["axial", "coronal", "sagittal"],
            "modes": ["positive", "negative", "no_offset"],
            "concept_plane_mode_counts": concept_plane_mode.cpu().tolist(),
            "source_to_negative_query_counts": source_to_negative.cpu().tolist(),
        }
        out = _Path(output_dir) / "sampler_histogram.json"
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(_json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(out)

    def load_sampler_histogram(self, output_dir) -> bool:
        """Restore the global counts onto rank 0 only.

        Every later reduction is a SUM, so holding the restored global total on
        one rank and zero elsewhere keeps the reduced table correct.
        """
        import json as _json
        from pathlib import Path as _Path

        path = _Path(output_dir) / "sampler_histogram.json"
        if not path.is_file():
            return False
        rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 0
        )
        if self.sampler_concept_plane_mode_counts is None:
            self._sampler_tensors_to(torch.device("cuda"))
        device = self.sampler_concept_plane_mode_counts.device
        if rank != 0:
            self.sampler_concept_plane_mode_counts.zero_()
            self.sampler_source_to_negative_counts.zero_()
            return True
        payload = _json.loads(path.read_text(encoding="utf-8"))
        if list(payload.get("concepts", [])) != list(self._concept_names):
            raise RuntimeError(
                "sampler_histogram.json was written for a different vocabulary"
            )
        self.sampler_concept_plane_mode_counts = torch.tensor(
            payload["concept_plane_mode_counts"], dtype=torch.int64, device=device
        )
        self.sampler_source_to_negative_counts = torch.tensor(
            payload["source_to_negative_query_counts"], dtype=torch.int64, device=device
        )
        return True

    @torch.no_grad()
    def _update_sampler_histogram(self, data, conditioning_modes: Tensor) -> None:
        """Accumulate the realized sampler distribution.

        The expected distribution is analytic from the sidecar; only what the
        sampler actually drew is unrecoverable afterwards, so it is counted here
        and carried in a buffer that survives a resume.
        """
        plane_ids = data.get("plane_ids")
        source_ids = data.get("source_organ_ids")
        query_ids = data.get("organ_ids")
        if plane_ids is None or source_ids is None or query_ids is None:
            return
        # conditioning_modes is still on the host here; the counters must live on
        # the accelerator so the reduction at save time has an NCCL backend.
        self._sampler_tensors_to(torch.device("cuda"))
        device = self.sampler_concept_plane_mode_counts.device
        source_ids = source_ids.to(device=device, dtype=torch.long)
        plane_ids = plane_ids.to(device=device, dtype=torch.long)
        modes = conditioning_modes.to(device=device, dtype=torch.long)
        keep = (
            (source_ids >= 0)
            & (source_ids < self.num_organs)
            & (plane_ids >= 0)
            & (plane_ids < 3)
            & (modes >= 0)
            & (modes < 3)
        )
        if bool(keep.all()):
            flat = (source_ids * 3 + plane_ids) * 3 + modes
        else:
            source_ids, plane_ids, modes = source_ids[keep], plane_ids[keep], modes[keep]
            flat = (source_ids * 3 + plane_ids) * 3 + modes
        self.sampler_concept_plane_mode_counts.view(-1).scatter_add_(
            0, flat, torch.ones_like(flat)
        )
        # Which concept a negative query was substituted with, given the concept
        # the slice was drawn for. This is the direct in-flight observation of
        # negative-query construction.
        negative = modes == 1
        if bool(negative.any()):
            negative_query = query_ids.to(device=device, dtype=torch.long)[keep][negative]
            negative_source = source_ids[negative]
            valid = (negative_query >= 0) & (negative_query < self.num_organs)
            if bool(valid.any()):
                pair = negative_source[valid] * self.num_organs + negative_query[valid]
                self.sampler_source_to_negative_counts.view(-1).scatter_add_(
                    0, pair, torch.ones_like(pair)
                )

    def forward_backward(self, data, **kwargs):
        organ_ids = data.get("organ_ids")
        global_masks = data.get("collated_global_masks")
        conditioning_enabled = data.get("conditioning_enabled")
        conditioning_modes = data.get("conditioning_modes")
        if (
            organ_ids is None
            or global_masks is None
            or conditioning_enabled is None
            or conditioning_modes is None
        ):
            raise ValueError(
                "Organct batches require organ IDs, conditioning modes, and masks"
            )
        self._update_sampler_histogram(data, conditioning_modes)
        self._current_iteration = int(kwargs.get("iteration", 0))
        if (
            self._current_iteration == self.decoder_only_warmup_steps
            and not self._warmup_transition_done
        ):
            self.copy_new_modules_to_teacher()
            self._warmup_transition_done = True
        self._organ_ids = organ_ids.cuda(non_blocking=True)
        self._global_supervision_masks = global_masks.cuda(non_blocking=True)
        self._conditioning_enabled = conditioning_enabled.cuda(non_blocking=True)
        self._conditioning_modes = conditioning_modes.cuda(non_blocking=True)
        try:
            return super().forward_backward(data, **kwargs)
        finally:
            self._organ_ids = None
            self._global_supervision_masks = None
            self._conditioning_enabled = None
            self._conditioning_modes = None

    def _expanded_organ_ids(self, n_crops: int) -> Tensor:
        if self._organ_ids is None:
            raise RuntimeError("organ IDs are unavailable outside forward_backward")
        return self._organ_ids.repeat(n_crops)

    def _expanded_organ_offsets(
        self,
        conditioner: OrganConditioner,
        n_crops: int,
    ) -> Tensor:
        if self._conditioning_enabled is None:
            raise RuntimeError(
                "conditioning modes are unavailable outside forward_backward"
            )
        offsets = conditioner(self._expanded_organ_ids(n_crops))
        enabled = self._conditioning_enabled.repeat(n_crops).to(
            device=offsets.device,
            dtype=offsets.dtype,
        )
        return offsets * enabled.unsqueeze(1)

    @torch.no_grad()
    def get_teacher_output(
        self,
        images,
        *,
        upperbound,
        mask_indices_list,
        teacher_temp,
        n_masked_patches_tensor,
    ):
        del upperbound
        n_crops, batch_size, _, _, _ = images.shape
        images = images.flatten(0, 1)
        organ_offsets = self._expanded_organ_offsets(
            self.teacher.organ_conditioner,
            n_crops,
        )
        backbone_out = self.teacher.backbone(
            images,
            organ_offsets=organ_offsets,
            is_training=True,
        )
        cls = backbone_out["x_norm_clstoken"]
        storage = backbone_out["x_storage_tokens"]
        patches = backbone_out["x_norm_patchtokens"]
        selected_patches = torch.index_select(
            patches.flatten(0, 1),
            dim=0,
            index=mask_indices_list,
        )
        patch_logits = self.teacher.ibot_head(selected_patches)
        cls_logits = self.teacher.dino_head(cls)
        cls_centered = self.dino_loss.sinkhorn_knopp_teacher(
            cls_logits,
            teacher_temp=teacher_temp,
        ).unflatten(0, (n_crops, batch_size))
        patch_centered = self.ibot_patch_loss.sinkhorn_knopp_teacher(
            patch_logits,
            teacher_temp=teacher_temp,
            n_masked_patches_tensor=n_masked_patches_tensor,
        )
        return {
            "cls_pre_head": cls.unflatten(0, [n_crops, batch_size]),
            "reg_pre_head": storage.unflatten(
                0,
                [n_crops, batch_size],
            ),
            "patch_pre_head": patches.unflatten(
                0,
                [n_crops, batch_size],
            ),
            "cls_after_head": cls_logits.unflatten(
                0,
                [n_crops, batch_size],
            ),
            "cls_centered": cls_centered,
            "masked_patch_centered": patch_centered,
        }

    def get_student_output(
        self,
        *,
        global_crops,
        local_crops,
        upperbound,
        masks,
        mask_indices_list,
    ):
        del upperbound
        n_global, batch_size, _, _, _ = global_crops.shape
        n_local = local_crops.shape[0]
        global_offsets = self._expanded_organ_offsets(
            self.student.organ_conditioner,
            n_global,
        )
        local_offsets = self._expanded_organ_offsets(
            self.student.organ_conditioner,
            n_local,
        )
        global_out, local_out = self.student.backbone(
            [global_crops.flatten(0, 1), local_crops.flatten(0, 1)],
            masks=[masks, None],
            organ_offsets=[global_offsets, local_offsets],
            is_training=True,
        )
        global_cls = global_out["x_norm_clstoken"]
        global_storage = global_out["x_storage_tokens"]
        global_patches = global_out["x_norm_patchtokens"]
        local_cls = local_out["x_norm_clstoken"]
        local_storage = local_out["x_storage_tokens"]
        local_patches = local_out["x_norm_patchtokens"]
        selected_patches = torch.index_select(
            global_patches.flatten(0, 1),
            dim=0,
            index=mask_indices_list,
        )
        masked_patch_logits = self.student.ibot_head(selected_patches)
        all_cls = torch.cat([global_cls, local_cls])
        global_count = global_cls.shape[0]
        all_cls_logits = self.student.dino_head(all_cls)
        global_cls_logits = all_cls_logits[:global_count]
        local_cls_logits = all_cls_logits[global_count:]
        return (
            {
                "cls_pre_head": global_cls.unflatten(
                    0,
                    [n_global, batch_size],
                ),
                "reg_pre_head": global_storage.unflatten(
                    0,
                    [n_global, batch_size],
                ),
                "patch_pre_head": global_patches.unflatten(
                    0,
                    [n_global, batch_size],
                ),
                "cls_after_head": global_cls_logits.unflatten(
                    0,
                    [n_global, batch_size],
                ),
                "masked_patch_after_head": masked_patch_logits,
                "masked_patch_pre_head": selected_patches,
            },
            {
                "cls_pre_head": local_cls.unflatten(
                    0,
                    [n_local, batch_size],
                ),
                "reg_pre_head": local_storage.unflatten(
                    0,
                    [n_local, batch_size],
                ),
                "patch_pre_head": local_patches.unflatten(
                    0,
                    [n_local, batch_size],
                ),
                "cls_after_head": local_cls_logits.unflatten(
                    0,
                    [n_local, batch_size],
                ),
            },
        )

    def compute_losses(self, *, student_global, **kwargs):
        loss_accumulator, loss_dict = super().compute_losses(
            student_global=student_global,
            **kwargs,
        )
        if self._current_iteration < self.decoder_only_warmup_steps:
            # Retain the native DINO/iBOT forward path and masking distribution,
            # but suppress their gradients during decoder-only warmup.
            loss_accumulator = student_global["patch_pre_head"].sum() * 0.0
        if self._global_supervision_masks is None:
            raise RuntimeError("global supervision masks are unavailable")
        if self._conditioning_modes is None:
            raise RuntimeError("conditioning modes are unavailable")
        patch_tokens = student_global["patch_pre_head"].flatten(0, 1)
        mask_logits = self.student.mask_decoder(patch_tokens)
        targets = self._global_supervision_masks.float()
        visualization_period = int(self.cfg.ct.get("visualization_period", 0))
        if visualization_period > 0 and self._current_iteration % visualization_period == 0:
            batch_size = mask_logits.shape[0] // 2
            selected = torch.tensor([0, batch_size], device=mask_logits.device)
            teacher_patches = kwargs["teacher_global"]["patch_pre_head"][:, 0]
            with torch.no_grad():
                teacher_logits = self.teacher.mask_decoder(teacher_patches)
            self._last_mask_visualization = {
                "student": torch.sigmoid(mask_logits.index_select(0, selected).float()).detach().cpu(),
                "teacher": torch.sigmoid(teacher_logits.float()).detach().cpu(),
            }
        if targets.shape[-2:] != mask_logits.shape[-2:]:
            targets = F.interpolate(
                targets,
                size=mask_logits.shape[-2:],
                mode="nearest",
            )
        float_logits = mask_logits.float()
        probabilities = torch.sigmoid(float_logits)
        per_sample_bce = F.binary_cross_entropy_with_logits(
            float_logits,
            targets,
            reduction="none",
        ).flatten(1).mean(1)
        per_sample_dice = soft_dice_loss_per_sample(float_logits, targets)
        per_sample_mass = probabilities.flatten(1).mean(1)
        n_global = student_global["patch_pre_head"].shape[0]
        modes = self._conditioning_modes.repeat(n_global)
        positive = (modes == 0).to(dtype=float_logits.dtype)
        negative = (modes == 1).to(dtype=float_logits.dtype)
        no_offset = (modes == 2).to(dtype=float_logits.dtype)
        sample_weights = positive + self.negative_mask_loss_weight * negative
        supervised_denominator = sample_weights.sum().clamp_min(1.0)
        bce = (per_sample_bce * sample_weights).sum() / supervised_denominator
        dice_component = (
            per_sample_dice * positive
        ).sum() / supervised_denominator
        negative_mass_component = (
            per_sample_mass
            * negative
            * self.negative_mask_loss_weight
        ).sum() / supervised_denominator
        mask_loss = (
            self.mask_prediction_bce_weight * bce
            + self.mask_prediction_dice_weight * dice_component
            + self.negative_mask_mass_weight * negative_mass_component
        )
        loss_dict["mask_prediction_bce_loss"] = bce
        loss_dict["mask_prediction_dice_loss"] = (
            (per_sample_dice * positive).sum() / positive.sum().clamp_min(1.0)
        )
        loss_dict["mask_prediction_dice_component"] = dice_component
        loss_dict["negative_mask_mass_loss"] = negative_mass_component
        loss_dict["mask_prediction_loss"] = mask_loss
        with torch.no_grad():
            # Conditioner geometry is audited offline from checkpoints. Keeping
            # sharded conditioner parameters out of loss_dict is intentional:
            # the training loop stacks replicated scalar DTensors, whereas
            # FSDP exposes these diagnostics as Shard/Partial DTensors.
            predictions = probabilities >= 0.5
            target_bool = targets >= 0.5
            intersection = (predictions & target_bool).flatten(1).sum(1).float()
            union = (predictions | target_bool).flatten(1).sum(1).float()
            denominator = predictions.flatten(1).sum(1) + target_bool.flatten(1).sum(1)
            positive_denominator = positive.sum().clamp_min(1.0)
            loss_dict["mask_prediction_dice"] = (
                ((2 * intersection + 1) / (denominator + 1)) * positive
            ).sum() / positive_denominator
            loss_dict["mask_prediction_iou"] = (
                ((intersection + 1) / (union + 1)) * positive
            ).sum() / positive_denominator
            negative_denominator = negative.sum().clamp_min(1.0)
            loss_dict["stats_only/negative_mask_soft_fraction"] = (
                per_sample_mass * negative
            ).sum() / negative_denominator
            loss_dict["stats_only/negative_mask_hard_fraction"] = (
                predictions.flatten(1).float().mean(1) * negative
            ).sum() / negative_denominator
            # Per-concept mask quality. Every concept emits its keys on every
            # rank whether or not it appears in this batch: the training loop
            # stacks metrics by key order and all-reduces with AVG, so a rank
            # that omitted a key would silently misalign every later value or
            # hang the collective. Sums and counts are logged separately so the
            # AVG-of-AVG ratio is still the exact global mean.
            query_ids = self._expanded_organ_ids(n_global)
            per_sample_dice_score = (2 * intersection + 1) / (denominator + 1)
            per_sample_iou_score = (intersection + 1) / (union + 1)
            concept_count = torch.zeros(
                self.num_organs, device=float_logits.device, dtype=torch.float32
            )
            concept_dice = torch.zeros_like(concept_count)
            concept_iou = torch.zeros_like(concept_count)
            concept_count.scatter_add_(0, query_ids, positive.float())
            concept_dice.scatter_add_(0, query_ids, per_sample_dice_score * positive)
            concept_iou.scatter_add_(0, query_ids, per_sample_iou_score * positive)
            for concept_index, concept_name in enumerate(self._concept_names):
                loss_dict[f"concept/{concept_name}/positive_count"] = concept_count[concept_index]
                loss_dict[f"concept/{concept_name}/dice_sum"] = concept_dice[concept_index]
                loss_dict[f"concept/{concept_name}/iou_sum"] = concept_iou[concept_index]

            # Cumulative realized sampling. Ratios are logged because the
            # metrics stack is float32 and AVG-reduced; the exact integer table
            # is carried in the buffers and recoverable from any checkpoint.
            counts = (
                self.sampler_concept_plane_mode_counts.float()
                if self.sampler_concept_plane_mode_counts is not None
                else torch.zeros(self.num_organs, 3, 3, device=float_logits.device)
            )
            drawn = counts.sum().clamp_min(1.0)
            concept_share = counts.sum(dim=(1, 2)) / drawn
            plane_share = counts.sum(dim=(0, 2)) / drawn
            for concept_index, concept_name in enumerate(self._concept_names):
                loss_dict[f"sampler/concept_share/{concept_name}"] = concept_share[concept_index]
            for plane_index, plane_name in enumerate(("axial", "coronal", "sagittal")):
                loss_dict[f"sampler/plane_share/{plane_name}"] = plane_share[plane_index]
            loss_dict["sampler/total_draws"] = drawn

            batch_denominator = modes.numel()
            loss_dict["stats_only/conditioning_positive_fraction"] = (
                positive.sum() / batch_denominator
            )
            loss_dict["stats_only/conditioning_negative_fraction"] = (
                negative.sum() / batch_denominator
            )
            loss_dict["stats_only/conditioning_no_offset_fraction"] = (
                no_offset.sum() / batch_denominator
            )
        loss_accumulator += self.mask_prediction_weight * mask_loss
        return loss_accumulator, loss_dict

    def pop_mask_visualization(self) -> dict[str, Tensor] | None:
        result = self._last_mask_visualization
        self._last_mask_visualization = None
        return result

    @torch.no_grad()
    def copy_new_modules_to_teacher(self) -> None:
        for name in ("organ_conditioner", "mask_decoder"):
            for student_parameter, teacher_parameter in zip(
                self.student[name].parameters(),
                self.teacher[name].parameters(),
                strict=True,
            ):
                teacher_parameter.copy_(student_parameter)
        self.ema_params_lists = None
        logger.info("Copied warmed-up conditioner/decoder to EMA teacher")

    def update_ema(self, m):
        if self._current_iteration < self.decoder_only_warmup_steps:
            return
        return super().update_ema(m)

    def get_params_groups(self):
        groups = []
        for name, module in self.student.items():
            module_groups = self.get_maybe_fused_params_for_submodel(module)
            is_new = name in {"organ_conditioner", "mask_decoder"}
            for group in module_groups:
                group["stage2_new_module"] = is_new
                if is_new:
                    # The generic layer-decay helper interprets decoder
                    # ``blocks.*`` as ViT layers; Stage2 new modules instead
                    # use their explicit unscaled LR.
                    group["lr_multiplier"] = 1.0
                if name == "organ_conditioner":
                    group["wd_multiplier"] = 0.0
            groups.extend(module_groups)
        return groups
