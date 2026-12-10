"""Canonical Stage 1 metric names and weighted loss accounting."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import torch


def _scalar(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        value = value.detach().float().item()
    return float(value)


def build_training_report(
    cfg,
    *,
    total_loss,
    metrics_dict: Mapping[str, Any],
    lr: float,
    weight_decay: float,
    teacher_momentum: float,
    teacher_temperature: float,
    last_layer_lr: float,
) -> OrderedDict[str, float]:
    """Return a flat report shared by console, JSONL, and W&B.

    ``loss/raw/*`` preserves the objective outputs. ``loss/weighted/*`` shows
    their exact contribution to the optimized scalar, including DINO crop
    weighting and KoLeo's two-global-view scale.
    """

    values = {key: _scalar(value) for key, value in metrics_dict.items()}
    report: OrderedDict[str, float] = OrderedDict()
    report["loss/total"] = _scalar(total_loss)

    raw_names = {
        "dino_local_crops_loss": "dino_local",
        "dino_global_crops_loss": "dino_global",
        "koleo_loss": "koleo",
        "ibot_loss": "ibot",
        "gram_loss": "gram",
        "mask_prediction_bce_loss": "mask_bce",
        "mask_prediction_dice_loss": "mask_dice",
        "mask_prediction_loss": "mask_prediction",
    }
    for source, destination in raw_names.items():
        if source in values:
            report[f"loss/raw/{destination}"] = values[source]

    n_global = 2
    n_local = int(cfg.crops.local_crops_number)
    global_terms = (
        n_global * (n_global - 1)
        if bool(cfg.dino.global_ignore_diagonal)
        else n_global**2
    )
    local_terms = n_global * n_local
    denominator = global_terms + local_terms
    local_scale = local_terms / denominator
    global_scale = global_terms / denominator
    local_weight = values.get("dino_local_loss_weight", 1.0)

    weighted: OrderedDict[str, float] = OrderedDict()
    decoder_only_warmup = bool(values.get("stage2/decoder_only_warmup", 0.0))
    if "dino_local_crops_loss" in values and not decoder_only_warmup:
        weighted["dino_local"] = (
            float(cfg.dino.loss_weight)
            * local_scale
            * local_weight
            * values["dino_local_crops_loss"]
        )
    if "dino_global_crops_loss" in values and not decoder_only_warmup:
        weighted["dino_global"] = (
            float(cfg.dino.loss_weight)
            * global_scale
            * values["dino_global_crops_loss"]
        )
    if "koleo_loss" in values and not decoder_only_warmup:
        weighted["koleo"] = (
            float(cfg.dino.koleo_loss_weight)
            * n_global
            * values["koleo_loss"]
        )
    if "ibot_loss" in values and not decoder_only_warmup:
        weighted["ibot"] = float(cfg.ibot.loss_weight) * values["ibot_loss"]
    if "gram_loss" in values:
        weighted["gram"] = (
            values.get("gram_loss_weight", float(cfg.gram.loss_weight))
            * values["gram_loss"]
        )
    if "mask_prediction_loss" in values and "organct" in cfg:
        weighted["mask_prediction"] = (
            float(cfg.organct.mask_prediction_weight)
            * values["mask_prediction_loss"]
        )
    for name, value in weighted.items():
        report[f"loss/weighted/{name}"] = value
    weighted_sum = sum(weighted.values())
    report["loss/weighted/sum"] = weighted_sum
    report["loss/weighted/residual"] = report["loss/total"] - weighted_sum

    report["optim/lr"] = float(lr)
    report["optim/last_layer_lr"] = float(last_layer_lr)
    report["optim/weight_decay"] = float(weight_decay)
    report["teacher/momentum"] = float(teacher_momentum)
    report["teacher/temperature"] = float(teacher_temperature)

    consumed = set(raw_names) | {"dino_local_loss_weight", "gram_loss_weight"}
    aliases = {
        "local_batch_size": "batch/local_per_gpu",
        "global_batch_size": "batch/global",
        "dino_local_loss_weight": "loss_weight/dino_local",
        "gram_loss_weight": "loss_weight/gram",
    }
    for source, destination in aliases.items():
        if source in values:
            report[destination] = values[source]
            consumed.add(source)

    for key, value in values.items():
        if key in consumed:
            continue
        if key.startswith("plane_ratio/"):
            destination = f"data/{key}"
        elif key.startswith("crop/"):
            destination = f"data/{key}"
        elif key.startswith("slice/"):
            destination = f"data/{key}"
        elif key.endswith("_grad_norm"):
            destination = f"grad_norm/{key.removesuffix('_grad_norm')}"
        elif key.startswith("stats_only/"):
            destination = f"diagnostics/{key.removeprefix('stats_only/')}"
        else:
            destination = f"metrics/{key}"
        report[destination] = value
    return report
