#!/usr/bin/env python3
"""Whole-scan baseline (plain DINOv3 backbone, no organ prompt) -> CLS and patch-mean embeddings for the RAD-ChestCT
geometryfix H5 cache.  Same frames and shards as scripts/extract_organs17_radchest_h5.py; the whole-scan readout of
organct/cls_baseline_downstream.py is switched on before the RAD-ChestCT extractor binds its names.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organct.cls_baseline_downstream import READOUT_NAMES, use_cls_baseline  # noqa: E402

use_cls_baseline()
from organct import radchest_core11_downstream as rc  # noqa: E402

assert tuple(rc.CORE11_ORGAN_NAMES) == tuple(READOUT_NAMES)
rc.SHARD_FORMAT = "organct-radchest-wholescan-cls-all-slices-h5-v1"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "h5-root", "train-manifest", "valid-manifest", "test-manifest", "train-label-csv", "valid-label-csv", "test-label-csv", "output-dir"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--checkpoint-iteration", type=int, default=99999)
    ap.add_argument("--frame-batch-size", type=int, default=128)
    ap.add_argument("--study-batch-size", type=int, default=8)
    ap.add_argument("--max-cases-per-split", type=int)
    a = ap.parse_args()
    result = rc.extract_radchest_core11_embeddings(
        config_path=a.config, checkpoint_path=a.checkpoint, checkpoint_iteration=a.checkpoint_iteration, h5_root=a.h5_root,
        train_manifest=a.train_manifest, valid_manifest=a.valid_manifest, test_manifest=a.test_manifest,
        train_label_csv=a.train_label_csv, valid_label_csv=a.valid_label_csv, test_label_csv=a.test_label_csv,
        output_dir=a.output_dir, frames_per_volume=64, input_size=512, input_mode="grayscale",
        frame_batch_size=a.frame_batch_size, study_batch_size=a.study_batch_size, amp="bf16", max_cases_per_split=a.max_cases_per_split)
    print(json.dumps(result, default=str)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
