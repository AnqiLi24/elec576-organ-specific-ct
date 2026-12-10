#!/usr/bin/env python3
"""Ageft / organs17 teacher -> weighted all-slice organ embeddings for the RAD-ChestCT geometryfix H5 cache.

Same contract as scripts/extract_organs17_h5.py (64 axial frames, HU window, 17 organ queries, mask-weighted
pooling); the RAD-ChestCT extractor binds the organ list at import time, so both module globals are swapped
here before the call. Launch: python -m torch.distributed.run --standalone --nproc_per_node=<gpus> \
  scripts/extract_organs17_radchest_h5.py --config ... --checkpoint ... --checkpoint-iteration 199999 \
  --h5-root <cache> --train-manifest ... --valid-manifest ... --test-manifest ... \
  --train-label-csv ... --valid-label-csv ... --test-label-csv ... --output-dir <out>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organct.organs17_downstream import ORGANS17_ORGAN_NAMES, use_organs17  # noqa: E402

use_organs17()
from organct import radchest_core11_downstream as rc  # noqa: E402

rc.CORE11_ORGAN_NAMES = ORGANS17_ORGAN_NAMES
rc.SHARD_FORMAT = "organct-radchest-organs17-weighted-all-slices-h5-v1"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "h5-root", "train-manifest", "valid-manifest", "test-manifest", "train-label-csv", "valid-label-csv", "test-label-csv", "output-dir"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--checkpoint-iteration", type=int, default=199999)
    ap.add_argument("--frames-per-volume", type=int, default=64)
    ap.add_argument("--input-size", type=int, default=512)
    ap.add_argument("--input-mode", default="grayscale")
    ap.add_argument("--frame-batch-size", type=int, default=256)
    ap.add_argument("--study-batch-size", type=int, default=8)
    ap.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")
    ap.add_argument("--max-cases-per-split", type=int)
    a = ap.parse_args()
    result = rc.extract_radchest_core11_embeddings(
        config_path=a.config, checkpoint_path=a.checkpoint, checkpoint_iteration=a.checkpoint_iteration, h5_root=a.h5_root,
        train_manifest=a.train_manifest, valid_manifest=a.valid_manifest, test_manifest=a.test_manifest,
        train_label_csv=a.train_label_csv, valid_label_csv=a.valid_label_csv, test_label_csv=a.test_label_csv,
        output_dir=a.output_dir, frames_per_volume=a.frames_per_volume, input_size=a.input_size, input_mode=a.input_mode,
        frame_batch_size=a.frame_batch_size, study_batch_size=a.study_batch_size, amp=a.amp, max_cases_per_split=a.max_cases_per_split)
    print(json.dumps(result, default=str)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
