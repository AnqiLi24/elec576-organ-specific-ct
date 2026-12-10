#!/usr/bin/env python3
"""Per-concept Stage-2 mask metrics for an exported organ-aware teacher.

Slice selection is driven by one fixed reference vocabulary so that two
checkpoints with different vocabularies are scored on identical slices.  Each
concept is evaluated with its own query only; wrong-query selectivity is the
separate job of eval_core11_query_masks.py.

The bone diagnostic reports the predicted probability inside TotalSegmentator
bone labels that the `bones` concept deliberately excludes.  A high value there
is label noise in the target, not a decoder failure.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dinov3.configs import DinoV3SetupArgs  # noqa: E402
from dinov3.configs.config import get_cfg_from_args  # noqa: E402
from dinov3.data.organ_concepts import get_stage2_concept_set  # noqa: E402
from dinov3.models import build_model_from_cfg  # noqa: E402
from dinov3.train.organct_ssl_meta_arch import MaskDecoder, OrganConditioner  # noqa: E402

DEFAULT_CACHE_ROOT = Path("/path/to/cache/CTRATE/organct_stage1_hu_seg_h5_512_1mm_3plane")
MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)[:, None, None]
STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)[:, None, None]

# TotalSegmentator-v2 osseous labels that the organs15 `bones` concept does not
# claim, split by why they are missing.
BONE_EXCLUDED_IN_FOV = tuple(range(25, 31)) + tuple(range(44, 51)) + (75, 76, 77, 78, 91)
BONE_COSTAL_CARTILAGE = (117,)
MUSCLE_EXCLUDED = tuple(range(80, 86))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_CACHE_ROOT / "manifests/valid.csv")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--concept-set", required=True)
    parser.add_argument("--reference-concept-set", default="organs15")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-studies", type=int, default=24)
    parser.add_argument("--planes", default="axial,coronal,sagittal")
    parser.add_argument("--slices-per-concept", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def build_eval_model(config_path: Path, checkpoint_path: Path, num_expected: int, device):
    cfg = get_cfg_from_args(DinoV3SetupArgs(config_file=str(config_path), output_dir=None), strict=False)
    num_organs = int(cfg.organct.num_organs)
    if num_organs != num_expected:
        raise ValueError(f"config declares {num_organs} organs, vocabulary has {num_expected}")
    backbone, embed_dim = build_model_from_cfg(cfg, only_teacher=True)
    backbone.to_empty(device=device)
    conditioner = OrganConditioner(
        num_organs, embed_dim, alpha_init=float(cfg.organct.get("conditioner_alpha_init", 0.13))
    ).to(device)
    decoder = MaskDecoder(embed_dim).to(device)
    model = nn.ModuleDict(
        {"backbone": backbone, "organ_conditioner": conditioner, "mask_decoder": decoder}
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "teacher" not in checkpoint:
        raise ValueError(f"not a consolidated teacher checkpoint: {checkpoint_path}")
    message = model.load_state_dict(checkpoint["teacher"], strict=False)
    unexpected = [k for k in message.unexpected_keys if not k.startswith(("dino_head.", "ibot_head."))]
    if message.missing_keys or unexpected:
        raise ValueError(f"checkpoint mismatch: missing={message.missing_keys[:8]}, unexpected={unexpected[:8]}")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    info = {
        "iteration": int(checkpoint.get("iteration", -1)),
        "conditioner_alpha": float(conditioner.alpha.detach().cpu().item()),
    }
    del checkpoint
    return model, info


def label_counts_per_slice(segmentation: np.ndarray) -> np.ndarray:
    counts = np.zeros((segmentation.shape[0], 256), dtype=np.int64)
    for index, plane in enumerate(segmentation):
        counts[index] = np.bincount(plane.reshape(-1), minlength=256)[:256]
    return counts


def eligible_indices(per_slice: np.ndarray, concept, lo: int, hi: int) -> np.ndarray:
    maximum = int(per_slice.max(initial=0))
    if maximum <= 0:
        return np.empty(0, dtype=np.int64)
    threshold = max(concept.min_slice_pixels, int(np.ceil(concept.min_relative_slice_area * maximum)))
    indices = np.flatnonzero(per_slice >= threshold)
    return indices[(indices >= lo) & (indices < hi)]


def pick_slices(indices: np.ndarray, count: int) -> list[int]:
    """Deterministic spread over the eligible range, not just the easy peak."""
    if indices.size == 0:
        return []
    if indices.size <= count:
        return [int(value) for value in indices]
    positions = np.linspace(0, indices.size - 1, count + 2)[1:-1]
    return [int(indices[int(round(position))]) for position in positions]


def preprocess_hu(hu: np.ndarray) -> torch.Tensor:
    scaled = np.clip((np.asarray(hu, dtype=np.float32) + 1000.0) / 2000.0, 0.0, 1.0)
    channels = np.broadcast_to(scaled[None], (3, *scaled.shape)).copy()
    return torch.from_numpy((channels - MEAN) / STD)


def autocast_context(device, amp: str):
    if amp == "none" or device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)


@torch.inference_mode()
def predict(model, images: torch.Tensor, ids: torch.Tensor, device, amp) -> np.ndarray:
    with autocast_context(device, amp):
        offsets = model["organ_conditioner"](ids)
        features = model["backbone"].forward_features(images, organ_offsets=offsets)
        logits = model["mask_decoder"](features["x_norm_patchtokens"])
    return torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()


def overlap(probability: np.ndarray, target: np.ndarray, threshold: float) -> dict[str, float]:
    target_f = target.astype(np.float64, copy=False)
    hard = probability >= threshold
    gt = float(target_f.sum())
    soft_sum = float(probability.sum())
    soft_int = float((probability * target_f).sum())
    hard_px = float(hard.sum())
    hard_int = float(np.logical_and(hard, target).sum())
    return {
        "soft_dice": 2.0 * soft_int / (soft_sum + gt) if soft_sum + gt else 1.0,
        "hard_dice": 2.0 * hard_int / (hard_px + gt) if hard_px + gt else 1.0,
        "hard_iou": hard_int / (hard_px + gt - hard_int) if hard_px + gt - hard_int else 1.0,
        "gt_pixels": gt,
    }


def region_mean(probability: np.ndarray, region: np.ndarray) -> float:
    count = int(region.sum())
    return float(probability[region].mean()) if count else float("nan")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    fieldnames = list(rows[0])
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    planes = [p.strip() for p in args.planes.split(",") if p.strip()]
    concepts = get_stage2_concept_set(args.concept_set)
    reference = get_stage2_concept_set(args.reference_concept_set)
    concept_id = {c.name: i for i, c in enumerate(concepts)}
    scored = [c for c in reference if c.name in concept_id]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model, info = build_eval_model(args.config, args.checkpoint, len(concepts), device)
    print(f"loaded {args.concept_set} teacher iteration={info['iteration']} alpha={info['conditioner_alpha']:.4f}", flush=True)

    with args.manifest.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r.get("qc_pass", "true").lower() == "true"]
    rows = rows[: args.max_studies]

    per_slice_rows: list[dict[str, Any]] = []
    bone_rows: list[dict[str, Any]] = []
    for study_index, row in enumerate(rows):
        seg_path = Path(row["seg_path"])
        seg_path = seg_path if seg_path.is_absolute() else args.cache_root / seg_path
        hu_path = Path(row["hu_path"])
        hu_path = hu_path if hu_path.is_absolute() else args.cache_root / hu_path
        with h5py.File(seg_path, "r") as seg_file, h5py.File(hu_path, "r") as hu_file:
            for plane in planes:
                lo, hi = int(row[f"{plane}_start"]), int(row[f"{plane}_stop"])
                segmentation = seg_file[f"seg_{plane}"][:]
                counts = label_counts_per_slice(segmentation)
                jobs: list[tuple[int, Any]] = []
                for concept in scored:
                    per_slice = counts[:, list(concept.raw_labels)].sum(axis=1)
                    for index in pick_slices(eligible_indices(per_slice, concept, lo, hi), args.slices_per_concept):
                        jobs.append((index, concept))
                for start in range(0, len(jobs), args.batch_size):
                    chunk = jobs[start : start + args.batch_size]
                    images = torch.stack(
                        [preprocess_hu(hu_file[f"hu_{plane}"][index]) for index, _ in chunk]
                    ).to(device, non_blocking=True)
                    ids = torch.tensor(
                        [concept_id[concept.name] for _, concept in chunk], dtype=torch.long, device=device
                    )
                    probabilities = predict(model, images, ids, device, args.amp)
                    for (index, concept), probability in zip(chunk, probabilities):
                        plane_seg = segmentation[index]
                        target = np.isin(plane_seg, concept.raw_labels)
                        metrics = overlap(probability, target, args.threshold)
                        body = plane_seg > 0
                        per_slice_rows.append(
                            {
                                "study_id": row["study_id"],
                                "plane": plane,
                                "slice": index,
                                "concept": concept.name,
                                "gt_pixels": int(metrics["gt_pixels"]),
                                "soft_dice": metrics["soft_dice"],
                                "hard_dice": metrics["hard_dice"],
                                "hard_iou": metrics["hard_iou"],
                                "prob_in_gt": region_mean(probability, target),
                                "prob_outside_gt_in_body": region_mean(probability, body & ~target),
                            }
                        )
                        if concept.name == "bones":
                            excluded = np.isin(plane_seg, BONE_EXCLUDED_IN_FOV)
                            cartilage = np.isin(plane_seg, BONE_COSTAL_CARTILAGE)
                            other_body = body & ~target & ~excluded & ~cartilage
                            bone_rows.append(
                                {
                                    "study_id": row["study_id"],
                                    "plane": plane,
                                    "slice": index,
                                    "excluded_bone_pixels": int(excluded.sum()),
                                    "prob_in_labeled_bone": region_mean(probability, target),
                                    "prob_in_excluded_bone": region_mean(probability, excluded),
                                    "prob_in_costal_cartilage": region_mean(probability, cartilage),
                                    "prob_in_other_body": region_mean(probability, other_body),
                                    "hard_positive_rate_excluded_bone": region_mean(
                                        (probability >= args.threshold).astype(np.float64), excluded
                                    ),
                                    "hard_positive_rate_other_body": region_mean(
                                        (probability >= args.threshold).astype(np.float64), other_body
                                    ),
                                }
                            )
                        if concept.name == "skeletal_muscles":
                            excluded = np.isin(plane_seg, MUSCLE_EXCLUDED)
                            if excluded.any():
                                bone_rows.append(
                                    {
                                        "study_id": row["study_id"],
                                        "plane": plane,
                                        "slice": index,
                                        "excluded_bone_pixels": -int(excluded.sum()),
                                        "prob_in_labeled_bone": region_mean(probability, target),
                                        "prob_in_excluded_bone": region_mean(probability, excluded),
                                        "prob_in_costal_cartilage": float("nan"),
                                        "prob_in_other_body": region_mean(probability, body & ~target & ~excluded),
                                        "hard_positive_rate_excluded_bone": region_mean(
                                            (probability >= args.threshold).astype(np.float64), excluded
                                        ),
                                        "hard_positive_rate_other_body": float("nan"),
                                    }
                                )
        print(f"[{study_index + 1}/{len(rows)}] {row['study_id']} rows={len(per_slice_rows)}", flush=True)

    write_csv(args.output_dir / "per_slice.csv", per_slice_rows)
    if bone_rows:
        write_csv(args.output_dir / "bone_muscle_leak.csv", bone_rows)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for entry in per_slice_rows:
        grouped[(entry["concept"], entry["plane"])].append(entry)
        grouped[(entry["concept"], "all")].append(entry)
    summary_rows = []
    for (concept_name, plane), entries in sorted(grouped.items()):
        summary_rows.append(
            {
                "concept": concept_name,
                "plane": plane,
                "n_slices": len(entries),
                "mean_gt_pixels": float(np.mean([e["gt_pixels"] for e in entries])),
                "mean_soft_dice": float(np.mean([e["soft_dice"] for e in entries])),
                "mean_hard_dice": float(np.mean([e["hard_dice"] for e in entries])),
                "median_hard_dice": float(np.median([e["hard_dice"] for e in entries])),
                "mean_hard_iou": float(np.mean([e["hard_iou"] for e in entries])),
                "mean_prob_outside_gt_in_body": float(
                    np.nanmean([e["prob_outside_gt_in_body"] for e in entries])
                ),
            }
        )
    write_csv(args.output_dir / "per_concept.csv", summary_rows)

    overall = [e for e in per_slice_rows]
    payload = {
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "concept_set": args.concept_set,
        "reference_concept_set": args.reference_concept_set,
        "iteration": info["iteration"],
        "conditioner_alpha": info["conditioner_alpha"],
        "studies": len(rows),
        "planes": planes,
        "slices_per_concept": args.slices_per_concept,
        "threshold": args.threshold,
        "n_slices": len(overall),
        "macro_mean_hard_dice": float(
            np.mean([r["mean_hard_dice"] for r in summary_rows if r["plane"] == "all"])
        ),
        "micro_mean_hard_dice": float(np.mean([e["hard_dice"] for e in overall])),
    }
    with (args.output_dir / "summary.json").open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
