# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import argparse
import copy
import gc
import json
import logging
import math
import os
import sys
from functools import partial
from pathlib import Path

import torch
import torch.distributed
from torch.distributed._tensor import DTensor

import dinov3.distributed as distributed
from dinov3.checkpointer import (
    find_latest_checkpoint,
    keep_checkpoint_copy,
    keep_last_n_checkpoints,
    load_checkpoint,
    register_dont_save_hooks,
    save_checkpoint,
)
from dinov3.configs import setup_config, setup_job, setup_multidistillation
from dinov3.data import (
    MaskingGenerator,
    SamplerType,
    collate_data_and_cast,
    collate_organ_data_and_cast,
    make_data_loader,
    make_dataset,
    CombinedDataLoader,
)
from dinov3.logging import MetricLogger, setup_logging
from dinov3.train.cosine_lr_scheduler import CosineScheduler, linear_warmup_cosine_decay
from dinov3.train.crop_visualization import save_ct_crop_visualization, save_organ_mask_visualization
from dinov3.train.multidist_meta_arch import MultiDistillationMetaArch
from dinov3.train.numerical_safety import (
    assert_finite_training_state,
    classify_step_finiteness,
    clip_grad_norm_with_finite_fallback,
)
from dinov3.train.organct_ssl_meta_arch import OrganctSSLMetaArch
from dinov3.train.reporting import build_training_report
from dinov3.train.ssl_meta_arch import SSLMetaArch
from dinov3.train.wandb_logging import init_wandb

assert torch.__version__ >= (2, 1)
torch.backends.cuda.matmul.allow_tf32 = True  # pytorch 1.12 sets this to false by default
torch.backends.cudnn.benchmark = False  # True

logger = logging.getLogger("dinov3")


def get_args_parser(add_help: bool = True):
    parser = argparse.ArgumentParser("DINOv3 training", add_help=add_help)
    parser.add_argument("--config-file", default="", metavar="FILE", help="path to config file")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Whether to not attempt to resume from the checkpoint directory. ",
    )
    parser.add_argument("--eval-only", action="store_true", help="perform evaluation only")
    parser.add_argument("--eval", type=str, default="", help="Eval type to perform")
    parser.add_argument(
        "--eval_pretrained_weights",
        type=str,
        default="",
        help="Path to pretrained weights",
    )
    parser.add_argument(
        "opts",
        help="""
Modify config options at the end of the command. For Yacs configs, use
space-separated "PATH.KEY VALUE" pairs.
For python-based LazyConfig, use "path.key=value".
        """.strip(),
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        "--output-dir",
        default="./local_dino",
        type=str,
        help="Path to save logs and checkpoints.",
    )
    parser.add_argument("--seed", default=0, type=int, help="RNG seed")
    parser.add_argument(
        "--benchmark-codebase",
        action="store_true",
        help="test the codebase for a few iters",
    )
    parser.add_argument("--test-ibot", action="store_true", help="test ibot")
    parser.add_argument("--profiling", action="store_true", help="do profiling")
    parser.add_argument("--dump-fsdp-weights", action="store_true", help="dump fsdp weights")
    parser.add_argument("--record_ref_losses", action="store_true", help="record reference losses")
    parser.add_argument("--ref_losses_path", default="", type=str)
    parser.add_argument("--multi-distillation", action="store_true", help="run multi-distillation")

    return parser


def build_optimizer(cfg, params_groups):
    return torch.optim.AdamW(params_groups, betas=(cfg.optim.adamw_beta1, cfg.optim.adamw_beta2))


def build_schedulers(cfg):
    if "schedules" in cfg:
        logger.info("Using schedules v2")
        return build_schedulers_v2(cfg)

    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    lr = dict(
        base_value=cfg.optim["lr"],
        final_value=cfg.optim["min_lr"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.optim["warmup_epochs"] * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=0,
        trunc_extra=cfg.optim["schedule_trunc_extra"],
    )
    wd = dict(
        base_value=cfg.optim["weight_decay"],
        final_value=cfg.optim["weight_decay_end"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
        trunc_extra=cfg.optim["schedule_trunc_extra"],
    )
    momentum = dict(
        base_value=cfg.teacher["momentum_teacher"],
        final_value=cfg.teacher["final_momentum_teacher"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
        trunc_extra=cfg.optim["schedule_trunc_extra"],
    )
    teacher_temp = dict(
        base_value=cfg.teacher["teacher_temp"],
        final_value=cfg.teacher["teacher_temp"],
        total_iters=cfg.teacher["warmup_teacher_temp_epochs"] * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.teacher["warmup_teacher_temp_epochs"] * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=cfg.teacher["warmup_teacher_temp"],
    )

    lr_schedule = CosineScheduler(**lr)
    wd_schedule = CosineScheduler(**wd)
    momentum_schedule = CosineScheduler(**momentum)
    teacher_temp_schedule = CosineScheduler(**teacher_temp)
    last_layer_lr_schedule = CosineScheduler(**lr)

    last_layer_lr_schedule.schedule[: cfg.optim["freeze_last_layer_epochs"] * OFFICIAL_EPOCH_LENGTH] = (
        0  # mimicking the original schedules
    )
    logger.info("Schedulers ready.")
    return (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    )


def build_schedulers_v2(cfg):
    iter_per_epoch = cfg.train.OFFICIAL_EPOCH_LENGTH
    total_iterations = cfg.train.OFFICIAL_EPOCH_LENGTH * cfg.optim.epochs
    logger.info(f"Total training iterations {total_iterations}")

    # LR scaling rules
    lr_peak = cfg.schedules.lr.peak
    lr_end = cfg.schedules.lr.end
    if cfg.optim.scaling_rule == "linear_wrt_256":
        lr_peak *= cfg.train.batch_size_per_gpu * distributed.get_world_size() / 256.0
        lr_end *= cfg.train.batch_size_per_gpu * distributed.get_world_size() / 256.0
        logger.info(
            f"Scaling rule {cfg.optim.scaling_rule}, LR peak {cfg.schedules.lr.peak} -> {lr_peak}, LR end {cfg.schedules.lr.end} -> {lr_end}"
        )
    elif cfg.optim.scaling_rule == "sqrt_wrt_1024":
        lr_peak *= 4 * math.sqrt(cfg.train.batch_size_per_gpu * distributed.get_world_size() / 1024.0)
        lr_end *= 4 * math.sqrt(cfg.train.batch_size_per_gpu * distributed.get_world_size() / 1024.0)
        logger.info(
            f"Scaling rule {cfg.optim.scaling_rule}, LR peak {cfg.schedules.lr.peak} -> {lr_peak}, LR end {cfg.schedules.lr.end} -> {lr_end}"
        )
    else:
        logger.info(f"No scaling rule for {cfg.optim.scaling_rule=}")

    lr = linear_warmup_cosine_decay(
        start=cfg.schedules.lr.start,
        peak=lr_peak,
        end=lr_end,
        warmup_iterations=iter_per_epoch * cfg.schedules.lr.warmup_epochs,
        total_iterations=total_iterations,
        cosine_iterations=(
            iter_per_epoch * cfg.schedules.lr.cosine_epochs if "cosine_epochs" in cfg.schedules.lr else None
        ),
    )
    last_layer_lr = lr.copy()
    last_layer_lr[: iter_per_epoch * cfg.schedules.lr.freeze_last_layer_epochs] = 0
    weight_decay = linear_warmup_cosine_decay(
        start=cfg.schedules.weight_decay.start,
        peak=cfg.schedules.weight_decay.peak,
        end=cfg.schedules.weight_decay.end,
        warmup_iterations=iter_per_epoch * cfg.schedules.weight_decay.warmup_epochs,
        total_iterations=total_iterations,
        cosine_iterations=(
            iter_per_epoch * cfg.schedules.weight_decay.cosine_epochs
            if "cosine_epochs" in cfg.schedules.weight_decay
            else None
        ),
    )
    momentum = linear_warmup_cosine_decay(
        start=cfg.schedules.momentum.start,
        peak=cfg.schedules.momentum.peak,
        end=cfg.schedules.momentum.end,
        warmup_iterations=iter_per_epoch * cfg.schedules.momentum.warmup_epochs,
        total_iterations=total_iterations,
        cosine_iterations=(
            iter_per_epoch * cfg.schedules.momentum.cosine_epochs if "cosine_epochs" in cfg.schedules.momentum else None
        ),
    )
    teacher_temp = linear_warmup_cosine_decay(
        start=cfg.schedules.teacher_temp.start,
        peak=cfg.schedules.teacher_temp.peak,
        end=cfg.schedules.teacher_temp.end,
        warmup_iterations=iter_per_epoch * cfg.schedules.teacher_temp.warmup_epochs,
        total_iterations=total_iterations,
        cosine_iterations=(
            iter_per_epoch * cfg.schedules.teacher_temp.cosine_epochs
            if "cosine_epochs" in cfg.schedules.teacher_temp
            else None
        ),
    )
    return lr, weight_decay, momentum, teacher_temp, last_layer_lr


def _cosine_value(start, end, step, total_steps):
    if total_steps <= 1:
        return float(end)
    progress = min(max(step / float(total_steps - 1), 0.0), 1.0)
    return float(end) + 0.5 * (float(start) - float(end)) * (1.0 + math.cos(math.pi * progress))


def apply_optim_scheduler(optimizer, lr, wd, last_layer_lr, *, cfg=None, iteration=0):
    stage2 = cfg is not None and cfg.MODEL.META_ARCHITECTURE == "OrganctSSLMetaArch"
    if stage2:
        warmup_steps = int(cfg.organct.decoder_only_warmup_steps)
        joint_warmup_steps = int(cfg.organct.get("joint_warmup_steps", 0))
        total_steps = int(cfg.train.max_iter)
        if iteration < warmup_steps:
            backbone_lr = 0.0
            new_module_lr = float(cfg.organct.warmup_new_module_lr)
        else:
            joint_step = iteration - warmup_steps
            joint_steps = total_steps - warmup_steps
            if joint_warmup_steps > 0 and joint_step < joint_warmup_steps:
                # Organct v1 jointly warms the backbone, conditioner, and
                # decoder from iteration zero. The final warmup iteration
                # attains the configured peak LR.
                warmup_scale = joint_step / float(max(1, joint_warmup_steps - 1))
                backbone_lr = float(cfg.organct.backbone_lr) * warmup_scale
                new_module_lr = float(cfg.organct.new_module_lr) * warmup_scale
            else:
                cosine_step = joint_step - joint_warmup_steps
                cosine_steps = joint_steps - joint_warmup_steps
                backbone_lr = _cosine_value(
                    cfg.organct.backbone_lr,
                    cfg.organct.backbone_min_lr,
                    cosine_step,
                    cosine_steps,
                )
                new_module_lr = _cosine_value(
                    cfg.organct.new_module_lr,
                    cfg.organct.new_module_min_lr,
                    cosine_step,
                    cosine_steps,
                )
    else:
        backbone_lr = float(lr)
        new_module_lr = float(lr)
    for param_group in optimizer.param_groups:
        is_last_layer = param_group["is_last_layer"]
        lr_multiplier = param_group["lr_multiplier"]
        wd_multiplier = param_group["wd_multiplier"]
        param_group["weight_decay"] = wd * wd_multiplier
        if stage2 and param_group.get("stage2_new_module", False):
            param_group["lr"] = new_module_lr * lr_multiplier
        elif is_last_layer:
            param_group["lr"] = (0.0 if stage2 and iteration < warmup_steps else last_layer_lr) * lr_multiplier
        else:
            param_group["lr"] = backbone_lr * lr_multiplier
    return backbone_lr, new_module_lr


def do_test(
    cfg,
    model,
    iteration,
    process_group,
    do_low_freq=False,
    checkpoint_iteration=None,
):
    saved_iteration = (
        iteration if checkpoint_iteration is None else checkpoint_iteration
    )
    # dump a sharded checkpoint
    eval_dir = Path(cfg.train.output_dir) / "eval" / str(iteration)
    if distributed.is_subgroup_main_process():
        eval_dir.mkdir(parents=True, exist_ok=True)
    if cfg.train.sharded_eval_checkpoint:
        ckpt_path = eval_dir / "sharded_teacher_checkpoint"
        if distributed.is_subgroup_main_process():
            ckpt_path.mkdir(parents=True, exist_ok=True)
        torch.distributed.barrier()
        teacher_backbone = model.model_ema
        save_checkpoint(
            ckpt_dir=ckpt_path, iteration=saved_iteration, model=teacher_backbone, overwrite=True, process_group=process_group
        )
        if not distributed.is_subgroup_main_process():
            return
    else:
        new_state_dict = model.model_ema.state_dict()
        for k, tensor in list(new_state_dict.items()):
            if isinstance(tensor, DTensor):
                tensor = tensor.full_tensor()
            new_state_dict[k] = tensor.detach().cpu()
        if not distributed.is_subgroup_main_process():
            return
        # Save a consolidated, CPU-portable teacher atomically. Periodic
        # milestones live under eval/ and are not touched by rolling DCP cleanup.
        ckpt_path = eval_dir / "teacher_checkpoint.pth"
        temporary = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
        torch.save(
            {
                "teacher": new_state_dict,
                "iteration": saved_iteration,
                "checkpoint_label": str(iteration),
            },
            temporary,
        )
        temporary.replace(ckpt_path)
        logger.info("Saved eval checkpoint: %s", ckpt_path)


def build_data_loader_from_cfg(
    cfg,
    model,
    start_iter,
):
    # Collate function
    img_size = cfg.crops.global_crops_size
    patch_size = int(cfg.student.patch_size * cfg.crops.teacher_to_student_resolution_scale)
    n_tokens = (img_size // patch_size) ** 2
    mask_generator = MaskingGenerator(
        input_size=(img_size // patch_size, img_size // patch_size),
        max_num_patches=0.5 * img_size // patch_size * img_size // patch_size,
    )

    if cfg.multidistillation.enabled:
        assert cfg.multidistillation.global_batch_size % distributed.get_subgroup_size() == 0
        local_batch_size = cfg.multidistillation.global_batch_size // distributed.get_subgroup_size()
        dataloader_batch_size_per_gpu = (
            cfg.multidistillation.global_batch_size + (distributed.get_world_size() - 1)
        ) // distributed.get_world_size()
    else:
        local_batch_size = None  # will default to the standard local batch size matching the data batch size
        dataloader_batch_size_per_gpu = cfg.train.batch_size_per_gpu

    organct_training = cfg.MODEL.META_ARCHITECTURE == "OrganctSSLMetaArch"
    collate_fn = partial(
        collate_organ_data_and_cast if organct_training else collate_data_and_cast,
        mask_ratio_tuple=cfg.ibot.mask_ratio_min_max,
        mask_probability=cfg.ibot.mask_sample_probability,
        dtype={
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[cfg.compute_precision.param_dtype],
        n_tokens=n_tokens,
        mask_generator=mask_generator,
        random_circular_shift=cfg.ibot.mask_random_circular_shift,
        local_batch_size=local_batch_size,
        **(
            {
                "negative_query_probability": float(
                    cfg.organct.get("negative_query_probability", 0.0)
                ),
                "no_offset_probability": float(
                    cfg.organct.get("no_offset_probability", 0.0)
                ),
                "num_organs": int(cfg.organct.num_organs),
            }
            if organct_training
            else {}
        ),
    )
    batch_size = dataloader_batch_size_per_gpu
    num_workers = cfg.train.num_workers
    dataset_path = cfg.train.dataset_path
    augmentation = model.build_data_augmentation_dino(cfg)
    if organct_training:
        dataset = make_dataset(dataset_str=dataset_path, transforms=augmentation)
    else:
        dataset = make_dataset(
            dataset_str=dataset_path,
            transform=augmentation,
            target_transform=lambda _: (),
        )

    if isinstance(dataset, torch.utils.data.IterableDataset):
        sampler_type = SamplerType.INFINITE
    else:
        sampler_type = SamplerType.SHARDED_INFINITE if cfg.train.cache_dataset else SamplerType.INFINITE

    data_loader = make_data_loader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        seed=cfg.train.seed + start_iter + 1,
        sampler_type=sampler_type,
        sampler_advance=start_iter * dataloader_batch_size_per_gpu,
        drop_last=True,
        collate_fn=collate_fn,
    )
    return data_loader


def build_multi_resolution_data_loader_from_cfg(
    cfg,
    model,
    start_iter,
    seed=65537,
):
    global_crops_sizes = (
        [cfg.crops.global_crops_size] if isinstance(cfg.crops.global_crops_size, int) else cfg.crops.global_crops_size
    )
    local_crops_sizes = (
        [cfg.crops.local_crops_size] if isinstance(cfg.crops.local_crops_size, int) else cfg.crops.local_crops_size
    )
    gram_teacher_crops_sizes = (
        [cfg.crops.gram_teacher_crops_size]
        if cfg.crops.gram_teacher_crops_size is None or isinstance(cfg.crops.gram_teacher_crops_size, int)
        else cfg.crops.gram_teacher_crops_size
    )
    loader_ratios = (
        [cfg.crops.global_local_crop_pairs_ratios]
        if type(cfg.crops.global_local_crop_pairs_ratios) in [int, float]
        else cfg.crops.global_local_crop_pairs_ratios
    )
    assert len(global_crops_sizes) == len(local_crops_sizes) == len(gram_teacher_crops_sizes) == len(loader_ratios)

    loaders = []
    for increment, (global_crops_size_i, local_crops_size_i, gram_teacher_crops_size_i) in enumerate(
        zip(global_crops_sizes, local_crops_sizes, gram_teacher_crops_sizes)
    ):
        cfg_i = copy.deepcopy(cfg)
        cfg_i.crops.global_crops_size = global_crops_size_i
        cfg_i.crops.local_crops_size = local_crops_size_i
        cfg_i.crops.gram_teacher_crops_size = gram_teacher_crops_size_i
        cfg_i.train.seed = cfg.train.seed + increment + 1
        loaders.append(build_data_loader_from_cfg(cfg=cfg_i, model=model, start_iter=start_iter))

    if len(loaders) == 1:
        data_loader = loaders[0]
    else:
        data_loader = CombinedDataLoader(
            loaders_with_ratios=zip(loaders, loader_ratios),
            batch_size=cfg.train.batch_size_per_gpu,
            combining_mode=0,
            seed=seed,
            name="MultiResDL",
        )
    return data_loader


def _write_vocabulary_provenance(cfg) -> None:
    """Record what the conditioner ids mean.

    An exported teacher stores only positional conditioner ids, so downstream
    code maps id -> organ by position. Writing the registry and the sidecar it
    was paired with makes that mapping auditable years later.
    """
    import hashlib
    import json as _json
    from pathlib import Path as _Path

    from dinov3.data.organ_concepts import get_stage2_concept_set

    dataset_path = str(cfg.train.dataset_path)
    fields = dict(
        field.split("=", 1) for field in dataset_path.split(":") if "=" in field
    )
    concept_set = fields.get("concept_set", "expanded18")
    concepts = get_stage2_concept_set(concept_set)
    sidecar_root = fields.get("sidecar_root")
    sidecar_sha = None
    if sidecar_root:
        metadata_path = _Path(sidecar_root) / "metadata.json"
        if metadata_path.is_file():
            sidecar_sha = hashlib.sha256(metadata_path.read_bytes()).hexdigest()
    payload = {
        "concept_set": concept_set,
        "sidecar_root": sidecar_root,
        "sidecar_metadata_sha256": sidecar_sha,
        "concepts": [
            {
                "id": index,
                "name": concept.name,
                "raw_labels": list(concept.raw_labels),
                "min_slice_pixels": concept.min_slice_pixels,
                "min_relative_slice_area": concept.min_relative_slice_area,
                "min_output_mask_pixels": concept.min_output_mask_pixels,
            }
            for index, concept in enumerate(concepts)
        ],
    }
    out = _Path(cfg.train.output_dir) / "vocabulary_provenance.json"
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(_json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out)


def do_train(cfg, model, resume=False):
    process_subgroup = distributed.get_process_subgroup()
    ckpt_dir = Path(cfg.train.output_dir, "ckpt").expanduser()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    # Optimizer
    optimizer = build_optimizer(cfg, model.get_params_groups())
    (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    ) = build_schedulers(cfg)
    if cfg.multidistillation.enabled:
        register_dont_save_hooks(
            model,
            dont_save=[k for k, _ in model.state_dict().items() if k.startswith("teacher")],
        )
    model.init_weights()
    iteration_offset = int(cfg.train.get("iteration_offset", 0))
    if iteration_offset < 0:
        raise ValueError("train.iteration_offset must be non-negative")
    start_iter = 0
    if resume and (last_checkpoint_dir := find_latest_checkpoint(ckpt_dir)):
        logger.info(f"Checkpoint found {last_checkpoint_dir}")
        loaded_iteration = load_checkpoint(
            last_checkpoint_dir,
            model=model,
            optimizer=optimizer,
            strict_loading=False,
            process_group=process_subgroup,
        )
        start_iter = loaded_iteration + 1
        if hasattr(model, "load_sampler_histogram") and model.load_sampler_histogram(
            cfg.train.output_dir
        ):
            logger.info("restored realized sampler histogram for resume")
        provenance_path = last_checkpoint_dir / "provenance.json"
        if provenance_path.is_file():
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            expected_absolute = iteration_offset + loaded_iteration
            if (
                provenance.get("local_iteration") != loaded_iteration
                or provenance.get("absolute_iteration") != expected_absolute
                or provenance.get("iteration_offset") != iteration_offset
            ):
                raise RuntimeError(
                    "Checkpoint provenance does not match configured "
                    f"iteration_offset={iteration_offset}: {provenance_path}"
                )
    audited_model_tensors, audited_optimizer_tensors = assert_finite_training_state(
        model,
        optimizer,
        process_group=process_subgroup,
    )
    logger.info(
        "Finite-state audit passed after initialization/resume: "
        "%d model tensors, %d optimizer tensors",
        audited_model_tensors,
        audited_optimizer_tensors,
    )
    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    max_iter = cfg.optim.epochs * OFFICIAL_EPOCH_LENGTH
    configured_max_iter = int(cfg.train.get("max_iter", -1))
    if configured_max_iter >= 0:
        max_iter = configured_max_iter
        logger.info("Using train.max_iter override: %d", max_iter)
    if cfg.multidistillation.enabled:
        global_batch_size = cfg.multidistillation.global_batch_size
    else:
        global_batch_size = cfg.train.batch_size_per_gpu * distributed.get_world_size()

    # Build data loader
    data_loader = build_multi_resolution_data_loader_from_cfg(
        cfg=cfg,
        model=model,
        start_iter=start_iter,
    )

    # Metric logging
    logger.info(
        "Starting training from local iteration %d (absolute iteration %d)",
        start_iter,
        iteration_offset + start_iter,
    )
    report_to = str(cfg.train.get("report_to", "none")).lower()
    if report_to not in {"none", "wandb"}:
        raise ValueError(f"train.report_to must be none or wandb, got {report_to!r}")
    wandb_run = (
        init_wandb(cfg)
        if report_to == "wandb" and distributed.is_main_process()
        else None
    )
    log_period = int(cfg.train.get("log_period", 10))
    wandb_log_period = int(cfg.train.get("wandb_log_period", log_period))
    if log_period < 1 or wandb_log_period < 1:
        raise ValueError("train log periods must be positive")
    # The LR and teacher-momentum schedules are built from optim.epochs *
    # OFFICIAL_EPOCH_LENGTH while the loop runs to max_iter. If the two drift
    # apart the schedules finish early and teacher momentum sits at its final
    # value while every logged loss still looks normal, so require them equal.
    scheduled_iterations = int(cfg.optim["epochs"]) * int(cfg.train.OFFICIAL_EPOCH_LENGTH)
    if scheduled_iterations != int(cfg.train.max_iter):
        raise ValueError(
            "schedule length mismatch: optim.epochs * OFFICIAL_EPOCH_LENGTH = "
            f"{scheduled_iterations} but max_iter = {cfg.train.max_iter}. "
            "Change both together or the teacher momentum freezes early."
        )
    teacher_checkpoint_period = int(
        cfg.train.get("teacher_checkpoint_period", 0)
    )
    if distributed.is_main_process():
        _write_vocabulary_provenance(cfg)
    if teacher_checkpoint_period < 0:
        raise ValueError("train.teacher_checkpoint_period must be non-negative")
    metrics_file = os.path.join(cfg.train.output_dir, "training_metrics.jsonl")
    metric_logger = MetricLogger(delimiter="  ", output_file=metrics_file)
    # Manual garbage collection
    gc.disable()
    gc.collect()

    # Training loop
    student = model.student
    iteration = start_iter
    num_gram_updates = 0
    if (
        cfg.gram.use_loss
        and model.has_gram_teacher
        and cfg.gram.rep_update
        and start_iter > 0
        and start_iter >= cfg.gram.it_first_update
    ):
        # If `start_iter == it_first_update`, we have performed one gram teacher update after
        # iteration `start_iter - 1`, except if we are starting training from scratch and `start_iter == 0`.
        num_gram_updates = math.ceil((start_iter + 1 - cfg.gram.it_first_update) / cfg.gram.update_frequency)
        logger.info(f"Gram was updated {num_gram_updates} times before iteration {start_iter}")
    consecutive_nonfinite_count = 0
    skipped_nonfinite_steps = 0
    for data in metric_logger.log_every(
        data_loader,
        print_freq=log_period,
        header="Training",
        n_iterations=max_iter,
        start_iteration=start_iter,
        iteration_offset=iteration_offset,
    ):
        it = iteration
        absolute_iteration = iteration_offset + iteration
        data["global_batch_size"] = global_batch_size
        if iteration > max_iter:
            return

        # Garbage collection (trigger manually so it happens on all ranks at the same time)
        if (iteration + 1) % 150 == 0:
            logger.info("Garbage collection")
            gc.collect()

        if cfg.gram.use_loss and model.gram_it_load_ema_teacher == it:
            logger.info(f"Loading EMA teacher into Gram teacher before iteration {it}")
            model.gram_load_ema_teacher()

        # Learning rates and other schedules
        lr = lr_schedule[it]
        wd = wd_schedule[it]
        mom = momentum_schedule[it]
        teacher_temp = teacher_temp_schedule[it]
        last_layer_lr = last_layer_lr_schedule[it]
        applied_backbone_lr, applied_new_module_lr = apply_optim_scheduler(
            optimizer,
            lr,
            wd,
            last_layer_lr,
            cfg=cfg,
            iteration=it,
        )

        visualization_path = None
        mask_visualization_path = None
        visualization_period = int(cfg.ct.get("visualization_period", 0))
        if (
            visualization_period > 0
            and iteration % visualization_period == 0
            and distributed.is_main_process()
        ):
            visualization_path = save_ct_crop_visualization(
                data,
                output_dir=cfg.train.output_dir,
                iteration=absolute_iteration,
                n_local_crops=cfg.crops.local_crops_number,
            )
            logger.info("Saved CT crop visualization: %s", visualization_path)

        # Forward backward
        optimizer.zero_grad(set_to_none=True)
        total_loss, metrics_dict = model.forward_backward(data, teacher_temp=teacher_temp, iteration=it)
        if cfg.MODEL.META_ARCHITECTURE == "OrganctSSLMetaArch":
            mask_predictions = model.pop_mask_visualization()
            if mask_predictions is not None and distributed.is_main_process():
                mask_visualization_path = save_organ_mask_visualization(
                    data,
                    mask_predictions,
                    output_dir=cfg.train.output_dir,
                    iteration=absolute_iteration,
                )
                logger.info("Saved local organ mask visualization: %s", mask_visualization_path)
            metrics_dict["optim/stage2_backbone_lr"] = applied_backbone_lr
            metrics_dict["optim/stage2_new_module_lr"] = applied_new_module_lr
            metrics_dict["stage2/decoder_only_warmup"] = float(it < cfg.organct.decoder_only_warmup_steps)

        # Gradient clipping
        nonfinite_gradient_metric_keys = []
        if cfg.optim.clip_grad:
            for k, v in student.items():
                clip_result = clip_grad_norm_with_finite_fallback(
                    v,
                    max_norm=cfg.optim.clip_grad,
                    process_group=distributed.get_process_subgroup(),
                )
                grad_norm = clip_result.total_norm
                grad_norm_key = f"{k}_grad_norm"
                grad_norm_value = (
                    grad_norm.full_tensor().item()
                    if isinstance(grad_norm, torch.distributed.tensor.DTensor)
                    else grad_norm.item()
                )
                metrics_dict[grad_norm_key] = grad_norm_value
                nonfinite_gradient_key = f"stats_only/{k}_nonfinite_gradient"
                nonfinite_gradient_metric_keys.append(nonfinite_gradient_key)
                metrics_dict[nonfinite_gradient_key] = float(
                    clip_result.nonfinite_gradients
                )
                metrics_dict[f"stats_only/{k}_fp64_norm_fallback"] = float(
                    clip_result.used_fp64_fallback
                )

        # Reduce total_loss to check for NaNs, reduce metrics for logging
        total_loss_all_ranks = total_loss.new_empty(distributed.get_subgroup_size())
        torch.distributed.all_gather_into_tensor(
            total_loss_all_ranks,
            total_loss.detach(),
            group=distributed.get_process_subgroup(),
        )
        total_loss = total_loss_all_ranks.mean()
        metrics_values = torch.stack(
            [torch.as_tensor(v, dtype=torch.float32, device=total_loss.device).detach() for v in metrics_dict.values()]
        )
        torch.distributed.all_reduce(
            metrics_values,
            op=torch.distributed.ReduceOp.AVG,
            group=distributed.get_process_subgroup(),
        )
        metrics_dict = dict(zip(metrics_dict.keys(), metrics_values))
        step_finite_status = classify_step_finiteness(
            total_loss_all_ranks,
            {
                key.removeprefix("stats_only/").removesuffix(
                    "_nonfinite_gradient"
                ): metrics_dict[key]
                for key in nonfinite_gradient_metric_keys
            },
        )
        if not step_finite_status.safe_to_step:
            consecutive_nonfinite_count += 1
            skipped_nonfinite_steps += 1
            logger.warning(
                "Skipping unsafe optimizer/EMA update at local iteration %d "
                "(absolute iteration %d); non-finite loss ranks=%s, "
                "non-finite gradient modules=%s",
                iteration,
                absolute_iteration,
                list(step_finite_status.nonfinite_loss_ranks),
                list(step_finite_status.nonfinite_grad_modules),
            )
            logger.warning(
                "Consecutive non-finite steps: %d; total skipped: %d",
                consecutive_nonfinite_count,
                skipped_nonfinite_steps,
            )
            metrics_dict_str = "\n".join([f"{k}: {v}" for k, v in metrics_dict.items()])
            logger.warning("All-reduced metrics:\n%s", metrics_dict_str)
            optimizer.zero_grad(set_to_none=True)
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "iteration": absolute_iteration,
                        "diagnostics/nonfinite_step_skipped": 1,
                        "diagnostics/nonfinite_steps_skipped_total": skipped_nonfinite_steps,
                        "diagnostics/nonfinite_loss_rank_count": len(
                            step_finite_status.nonfinite_loss_ranks
                        ),
                        "diagnostics/nonfinite_grad_module_count": len(
                            step_finite_status.nonfinite_grad_modules
                        ),
                    },
                    step=absolute_iteration,
                )
            if consecutive_nonfinite_count >= 3 and not cfg.multidistillation.enabled:
                msg = "Too many consecutive non-finite steps detected, aborting..."
                logger.error(msg)
                raise RuntimeError(msg)
            iteration = iteration + 1
            continue
        else:
            consecutive_nonfinite_count = 0
        metrics_dict["stats_only/nonfinite_steps_skipped_total"] = float(
            skipped_nonfinite_steps
        )
        # A zero LR alone would still accumulate Adam moments.  During the
        # decoder-only warmup, remove old-module gradients before step so the
        # backbone and native SSL heads are genuinely frozen, including state.
        if (
            cfg.MODEL.META_ARCHITECTURE == "OrganctSSLMetaArch"
            and it < cfg.organct.decoder_only_warmup_steps
        ):
            for param_group in optimizer.param_groups:
                if not param_group.get("stage2_new_module", False):
                    for parameter in param_group["params"]:
                        parameter.grad = None
        # Step optimizer
        optimizer.step()
        model.update_ema(mom)

        # [GRAM] Update gram teacher when using gram teacher and frequent updates
        if (
            cfg.gram.use_loss
            and model.gram_rep_update
            and (it + 1) >= model.gram_it_first_update
            and (it + 1) % model.gram_update_frequency == 0
            and (cfg.gram.max_updates is None or num_gram_updates < cfg.gram.max_updates)
        ):
            logger.info(f"Updating Gram teacher from EMA teacher after iteration {it}")
            model.update_gram()
            num_gram_updates += 1

        # Use one canonical report for console, JSONL, and W&B.
        training_report = build_training_report(
            cfg,
            total_loss=total_loss,
            metrics_dict=metrics_dict,
            lr=lr,
            weight_decay=wd,
            teacher_momentum=mom,
            teacher_temperature=teacher_temp,
            last_layer_lr=last_layer_lr,
        )
        metric_logger.update(**training_report)
        if wandb_run is not None and (
            iteration % wandb_log_period == 0
            or visualization_path is not None
            or mask_visualization_path is not None
        ):
            payload = {"iteration": absolute_iteration, **training_report}
            media_enabled = bool(cfg.ct.get("wandb_media", False))
            if media_enabled and (
                visualization_path is not None or mask_visualization_path is not None
            ):
                import wandb

            if visualization_path is not None and media_enabled:
                payload["media/crops"] = wandb.Image(
                    str(visualization_path),
                    caption=f"CT DINO crops at iteration {absolute_iteration}",
                )
            if mask_visualization_path is not None and media_enabled:
                payload["media/mask_comparison"] = wandb.Image(
                    str(mask_visualization_path),
                    caption=(
                        "Organ mask GT/student/EMA comparison at iteration "
                        f"{absolute_iteration}"
                    ),
                )
            wandb_run.log(payload, step=absolute_iteration)

        evaluation_due = (
            cfg.evaluation.eval_period_iterations > 0
            and (iteration + 1) % cfg.evaluation.eval_period_iterations == 0
        )
        teacher_checkpoint_due = (
            teacher_checkpoint_period > 0
            and (iteration + 1) % teacher_checkpoint_period == 0
        )
        if evaluation_due:
            do_test(
                cfg,
                model,
                f"training_{absolute_iteration}",
                process_group=process_subgroup,
                checkpoint_iteration=absolute_iteration,
            )
            torch.cuda.synchronize()

        # Checkpointing
        if (iteration + 1) % cfg.checkpointing.period == 0:
            torch.cuda.synchronize()
            save_checkpoint(
                ckpt_dir / str(absolute_iteration),
                iteration=iteration,
                model=model,
                optimizer=optimizer,
                overwrite=True,
                process_group=process_subgroup,
            )
            if distributed.is_subgroup_main_process():
                provenance_path = ckpt_dir / str(absolute_iteration) / "provenance.json"
                provenance_tmp = provenance_path.with_suffix(".json.tmp")
                provenance_tmp.write_text(
                    json.dumps(
                        {
                            "local_iteration": iteration,
                            "absolute_iteration": absolute_iteration,
                            "iteration_offset": iteration_offset,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                provenance_tmp.replace(provenance_path)
                keep_last_n_checkpoints(ckpt_dir, cfg.checkpointing.max_to_keep)
                # Must stay inside the rank guard: cp --link races and every
                # loser aborts the run.
                if "keep_every" in cfg.checkpointing and (iteration + 1) % cfg.checkpointing.keep_every == 0:
                    keep_checkpoint_copy(ckpt_dir / str(absolute_iteration))
            # Outside the guard on purpose: the histogram is SUM-reduced and
            # needs every rank to take part.
            if hasattr(model, "save_sampler_histogram"):
                model.save_sampler_histogram(cfg.train.output_dir)

        # Save the recovery DCP first when both periods coincide. A failed
        # permanent export can then be retried without losing the milestone step.
        if teacher_checkpoint_due and not evaluation_due:
            do_test(
                cfg,
                model,
                f"training_{absolute_iteration}",
                process_group=process_subgroup,
                checkpoint_iteration=absolute_iteration,
            )
            torch.cuda.synchronize()

        iteration = iteration + 1
    metric_logger.synchronize_between_processes()
    if cfg.train.export_final_teacher:
        final_absolute_iteration = iteration_offset + iteration - 1
        do_test(
            cfg,
            model,
            "final",
            process_group=process_subgroup,
            checkpoint_iteration=final_absolute_iteration,
        )
        torch.cuda.synchronize()
    if wandb_run is not None:
        wandb_run.finish()

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def main(argv=None):
    if argv is None:
        args = get_args_parser().parse_args()
    else:
        args = get_args_parser().parse_args(argv[1:])
        args.output_dir = sys.argv[1]
    if args.multi_distillation:
        print("performing multidistillation run")
        cfg = setup_multidistillation(args)
        torch.distributed.barrier()
        logger.info("setup_multidistillation done")
        assert cfg.MODEL.META_ARCHITECTURE == "MultiDistillationMetaArch"
    else:
        setup_job(output_dir=args.output_dir, seed=args.seed)
        cfg = setup_config(args, strict_cfg=False)
        logger.info(cfg)
        setup_logging(
            output=os.path.join(os.path.abspath(args.output_dir), "nan_logs"),
            name="nan_logger",
        )
    meta_arch = {
        "SSLMetaArch": SSLMetaArch,
        "OrganctSSLMetaArch": OrganctSSLMetaArch,
        "MultiDistillationMetaArch": MultiDistillationMetaArch,
    }.get(cfg.MODEL.META_ARCHITECTURE, None)
    if meta_arch is None:
        raise ValueError(f"Unknown MODEL.META_ARCHITECTURE {cfg.MODEL.META_ARCHITECTURE}")
    logger.info(f"Making meta arch {meta_arch.__name__}")
    with torch.device("meta"):
        model = meta_arch(cfg)
    model.prepare_for_distributed_training()
    # Fill all values with `nans` so that we identify
    # non-initialized values
    model._apply(
        lambda t: torch.full_like(
            t,
            fill_value=math.nan if t.dtype.is_floating_point else (2 ** (t.dtype.itemsize * 8 - 1)),
            device="cuda",
        ),
        recurse=True,
    )
    logger.info(f"Model after distributed:\n{model}")
    if args.eval_only:
        model.init_weights()
        iteration = (
            model.get_checkpointer_class()(model, save_dir=cfg.train.output_dir)
            .resume_or_load(cfg.MODEL.WEIGHTS, resume=not args.no_resume)
            .get("iteration", -1)
            + 1
        )
        return do_test(cfg, model, f"manual_{iteration}")
    do_train(cfg, model, resume=not args.no_resume)


if __name__ == "__main__":
    main()
