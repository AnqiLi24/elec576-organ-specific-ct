"""Single-rank W&B setup for Stage 1 DINO training."""

from __future__ import annotations

import os
from pathlib import Path

from omegaconf import OmegaConf


def _persistent_run_id(output_dir: Path, explicit_id: str | None) -> str:
    import wandb

    path = output_dir / "wandb_run_id.txt"
    existing_id = (
        path.read_text(encoding="utf-8").strip()
        if path.is_file()
        else ""
    )
    if explicit_id:
        run_id = explicit_id
    elif existing_id:
        run_id = existing_id
    else:
        run_id = wandb.util.generate_id()
    if existing_id != run_id:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(f"{run_id}\n", encoding="utf-8")
        temporary.replace(path)
    return run_id


def init_wandb(cfg):
    """Initialize a resumable online/offline W&B run on global rank zero."""

    import wandb

    output_dir = Path(cfg.train.output_dir).expanduser().resolve()
    writer_dir = output_dir / "wandb"
    writer_dir.mkdir(parents=True, exist_ok=True)
    project = os.environ.get(
        "WANDB_PROJECT",
        str(cfg.train.get("wandb_project", "organct-stage1")),
    )
    configured_run_name = str(cfg.train.get("wandb_run_name", "")).strip()
    run_name = (
        os.environ.get("WANDB_RUN_NAME")
        or configured_run_name
        or output_dir.name
    )
    entity = os.environ.get("WANDB_ENTITY") or cfg.train.get(
        "wandb_entity",
        None,
    )
    group = os.environ.get("WANDB_GROUP") or cfg.train.get(
        "wandb_group",
        None,
    )
    tags = [
        tag.strip()
        for tag in os.environ.get(
            "WANDB_TAGS",
            str(cfg.train.get("wandb_tags", "")),
        ).split(",")
        if tag.strip()
    ]
    run_id = _persistent_run_id(
        output_dir,
        os.environ.get("WANDB_RUN_ID") or None,
    )
    config = OmegaConf.to_container(cfg, resolve=True)
    run = wandb.init(
        project=project,
        entity=entity,
        name=run_name,
        group=group,
        tags=tags,
        id=run_id,
        resume="allow",
        dir=str(writer_dir),
        config=config,
    )
    run.define_metric("iteration")
    run.define_metric("*", step_metric="iteration")
    return run
