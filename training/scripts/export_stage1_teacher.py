#!/usr/bin/env python3
"""Export a compact Stage 1 EMA teacher backbone plus input-contract metadata."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Mapping

import torch
import yaml


def _teacher_state(checkpoint: object) -> Mapping[str, torch.Tensor]:
    if not isinstance(checkpoint, Mapping):
        raise TypeError("teacher checkpoint must be a mapping")
    state = checkpoint.get("teacher", checkpoint)
    if not isinstance(state, Mapping):
        raise TypeError("checkpoint['teacher'] must be a state-dict mapping")
    return state


def extract_backbone(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    prefixes = (
        "backbone.",
        "module.backbone.",
        "teacher.backbone.",
        "model_ema.backbone.",
    )
    output: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                output[key[len(prefix) :]] = value.detach().cpu()
                break
    if not output and "patch_embed.proj.weight" in state:
        output = {key: value.detach().cpu() for key, value in state.items()}
    required = {"cls_token", "storage_tokens", "patch_embed.proj.weight", "norm.weight"}
    missing = sorted(required - set(output))
    if missing:
        raise ValueError(f"exported backbone is missing required tensors: {missing}")
    block_ids = {
        int(key.split(".")[1])
        for key in output
        if key.startswith("blocks.") and key.split(".")[1].isdigit()
    }
    if block_ids != set(range(24)):
        raise ValueError(f"expected ViT-L blocks 0..23, got {sorted(block_ids)}")
    return output


def metadata_from_config(config_path: Path, source_checkpoint: Path) -> dict[str, object]:
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return {
        "format": "organct-stage1-dinov3-teacher-v1",
        "source_teacher_checkpoint": str(source_checkpoint.resolve()),
        "config_file": str(config_path.resolve()),
        "initialization_checkpoint": config.get("student", {}).get("pretrained_weights"),
        "student": config.get("student", {}),
        "ct": config.get("ct", {}),
        "crops": config.get("crops", {}),
        "optim": config.get("optim", {}),
        "teacher": config.get("teacher", {}),
        "objectives": {
            "dino": config.get("dino", {}),
            "ibot": config.get("ibot", {}),
            "gram": config.get("gram", {}),
        },
    }


def export_teacher(
    teacher_checkpoint: Path,
    config_path: Path,
    output: Path,
    metadata_output: Path | None = None,
) -> tuple[int, Path]:
    checkpoint = torch.load(teacher_checkpoint, map_location="cpu", weights_only=False)
    backbone = extract_backbone(_teacher_state(checkpoint))
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"teacher": backbone}, output)
    metadata_output = metadata_output or output.with_suffix(".metadata.yaml")
    metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata = metadata_from_config(config_path, teacher_checkpoint)
    with metadata_output.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(metadata, handle, sort_keys=False)
    return len(backbone), metadata_output


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata-output", type=Path)
    return parser


def main() -> None:
    args = get_parser().parse_args()
    tensor_count, metadata_output = export_teacher(
        teacher_checkpoint=args.teacher_checkpoint,
        config_path=args.config,
        output=args.output,
        metadata_output=args.metadata_output,
    )
    print(f"exported {tensor_count} tensors to {args.output}")
    print(f"wrote metadata to {metadata_output}")


if __name__ == "__main__":
    main()
