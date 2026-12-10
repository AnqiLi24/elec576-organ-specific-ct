"""Numerical-safety helpers for distributed pretraining."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed._tensor import DTensor


@dataclass(frozen=True)
class StepFiniteStatus:
    """All-rank finite-state decision made before an optimizer update."""

    nonfinite_loss_ranks: tuple[int, ...]
    nonfinite_grad_modules: tuple[str, ...]

    @property
    def safe_to_step(self) -> bool:
        return not self.nonfinite_loss_ranks and not self.nonfinite_grad_modules


@dataclass(frozen=True)
class ClipGradNormResult:
    """Result of clipping one student module without corrupting bad gradients."""

    total_norm: Tensor
    nonfinite_gradients: bool
    used_fp64_fallback: bool


def classify_step_finiteness(
    total_loss_all_ranks: Tensor,
    reduced_nonfinite_gradient_flags: Mapping[str, Tensor | float],
) -> StepFiniteStatus:
    """Classify losses and all-rank non-finite-gradient flags.

    This helper is intentionally read-only. In particular, it does not inspect
    gradient tensors a second time or alter the healthy optimizer path.
    """

    finite_losses = torch.isfinite(total_loss_all_ranks.detach())
    nonfinite_loss_ranks = tuple(
        int(rank)
        for rank in (~finite_losses).nonzero(as_tuple=False).flatten().cpu().tolist()
    )
    nonfinite_grad_modules = tuple(
        name
        for name, value in reduced_nonfinite_gradient_flags.items()
        if not bool(
            (
                torch.isfinite(torch.as_tensor(value).detach())
                & (torch.as_tensor(value).detach() == 0)
            )
            .all()
            .cpu()
            .item()
        )
    )
    return StepFiniteStatus(
        nonfinite_loss_ranks=nonfinite_loss_ranks,
        nonfinite_grad_modules=nonfinite_grad_modules,
    )


def _local_tensor(tensor: Tensor) -> Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _scalar_value(tensor: Tensor) -> float:
    return float(
        tensor.full_tensor().item() if isinstance(tensor, DTensor) else tensor.item()
    )


@torch.no_grad()
def module_gradients_are_finite(
    module: nn.Module,
    *,
    process_group: dist.ProcessGroup | None = None,
) -> bool:
    """Return an all-rank decision over the original local gradient shards."""

    checks = []
    device = None
    for parameter in module.parameters():
        if device is None:
            device = _local_tensor(parameter.detach()).device
        if parameter.grad is None:
            continue
        local = _local_tensor(parameter.grad.detach())
        checks.append(torch.isfinite(local).all())
    local_bad = (
        ~torch.stack(checks).all()
        if checks
        else torch.zeros((), dtype=torch.bool, device=device or torch.device("cpu"))
    )
    global_bad = local_bad.to(dtype=torch.int32)
    if dist.is_initialized():
        dist.all_reduce(global_bad, op=dist.ReduceOp.MAX, group=process_group)
    return not bool(global_bad.cpu().item())


@torch.no_grad()
def clip_grad_norm_with_finite_fallback(
    module: nn.Module,
    max_norm: float,
    *,
    process_group: dist.ProcessGroup | None = None,
) -> ClipGradNormResult:
    """Clip gradients while distinguishing reduction overflow from bad elements.

    The finite fast path is exactly the decomposition used by PyTorch's
    ``clip_grad_norm_``: ``get_total_norm`` followed by
    ``clip_grads_with_norm_``. If the ordinary FP32 norm is non-finite, the
    original gradients have not yet been mutated. All ranks then agree whether
    any local shard contains an actual NaN/Inf. Finite elements use a rare FP64
    norm fallback and are clipped normally; actual non-finite elements are left
    untouched for the training loop to clear without an optimizer or EMA step.
    """

    parameters = list(module.parameters())
    gradients = [
        parameter.grad for parameter in parameters if parameter.grad is not None
    ]
    total_norm = torch.nn.utils.get_total_norm(gradients, norm_type=2.0)
    if math.isfinite(_scalar_value(total_norm)):
        torch.nn.utils.clip_grads_with_norm_(parameters, max_norm, total_norm)
        return ClipGradNormResult(
            total_norm=total_norm,
            nonfinite_gradients=False,
            used_fp64_fallback=False,
        )

    if not module_gradients_are_finite(module, process_group=process_group):
        return ClipGradNormResult(
            total_norm=total_norm,
            nonfinite_gradients=True,
            used_fp64_fallback=False,
        )

    fp64_gradients = [
        gradient.detach().to(dtype=torch.float64) for gradient in gradients
    ]
    robust_norm = torch.nn.utils.get_total_norm(
        fp64_gradients,
        norm_type=2.0,
        error_if_nonfinite=True,
    )
    torch.nn.utils.clip_grads_with_norm_(parameters, max_norm, robust_norm)
    return ClipGradNormResult(
        total_norm=robust_norm,
        nonfinite_gradients=False,
        used_fp64_fallback=True,
    )


def _floating_model_tensors(model: nn.Module) -> Iterable[tuple[str, Tensor]]:
    for name, parameter in model.named_parameters():
        local = _local_tensor(parameter.detach())
        if local.is_floating_point() or local.is_complex():
            yield f"model.parameter.{name}", local
    for name, buffer in model.named_buffers():
        local = _local_tensor(buffer.detach())
        if local.is_floating_point() or local.is_complex():
            yield f"model.buffer.{name}", local


def _floating_optimizer_tensors(
    optimizer: torch.optim.Optimizer,
) -> Iterable[tuple[str, Tensor]]:
    for state_index, state in enumerate(optimizer.state.values()):
        for state_name, value in state.items():
            if not isinstance(value, Tensor):
                continue
            local = _local_tensor(value.detach())
            if local.is_floating_point() or local.is_complex():
                yield f"optimizer.state[{state_index}].{state_name}", local


@torch.no_grad()
def assert_finite_training_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    process_group: dist.ProcessGroup | None = None,
) -> tuple[int, int]:
    """Audit model and optimizer tensors once after initialization/resume.

    Every rank scans only its local DTensor shards. A single scalar all-reduce
    then makes failure unanimous, preventing one rank from entering training
    with a poisoned shard while its peers continue.
    """

    named_tensors = [
        *_floating_model_tensors(model),
        *_floating_optimizer_tensors(optimizer),
    ]
    if not named_tensors:
        return 0, 0

    device = named_tensors[0][1].device
    local_checks = [
        torch.isfinite(tensor).all().to(device=device)
        for _, tensor in named_tensors
    ]
    local_bad = ~torch.stack(local_checks).all()
    global_bad = local_bad.to(dtype=torch.int32)
    if dist.is_initialized():
        dist.all_reduce(global_bad, op=dist.ReduceOp.MAX, group=process_group)
    if not bool(global_bad.cpu().item()):
        model_count = sum(name.startswith("model.") for name, _ in named_tensors)
        return model_count, len(named_tensors) - model_count

    local_bad_names = [
        name
        for name, tensor in named_tensors
        if not bool(torch.isfinite(tensor).all().cpu().item())
    ]
    detail = ", ".join(local_bad_names[:20]) or "non-finite tensor is on another rank"
    raise RuntimeError(f"Non-finite training state detected after initialization/resume: {detail}")
