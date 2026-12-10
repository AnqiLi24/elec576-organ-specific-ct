#!/usr/bin/env python3
"""Frozen organs17_clinical teacher -> weighted all-slice embeddings for CT-RATE or NLST.

Same contract as the core11 extractors (scripts/extract_nlst_core11_h5.py,
run_core11_weighted_all_slice_eval_8gpu.sh) with the 17 organs17 concepts; launch with
`python -m torch.distributed.run --nproc_per_node=<gpus> scripts/extract_organs17_h5.py ...`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from organct.organs17_downstream import use_organs17  # noqa: E402

use_organs17()
from organct.core11_h5_downstream import extract_core11_embeddings  # noqa: E402
from organct.nlst_core11_downstream import extract_nlst_core11_embeddings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=("ctrate", "nlst"))
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-iteration", type=int, default=199999)
    ap.add_argument("--h5-root", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, help="NLST manifest (all.csv)")
    ap.add_argument("--train-manifest", type=Path)
    ap.add_argument("--test-manifest", type=Path)
    ap.add_argument("--train-labels", type=Path)
    ap.add_argument("--test-labels", type=Path)
    ap.add_argument("--frames-per-volume", type=int, default=64)
    ap.add_argument("--frame-batch-size", type=int, default=256)
    ap.add_argument("--study-batch-size", type=int, default=8)
    ap.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")
    ap.add_argument("--max-cases", type=int)
    a = ap.parse_args()
    common = dict(config_path=a.config, checkpoint_path=a.checkpoint, checkpoint_iteration=a.checkpoint_iteration,
                  h5_root=a.h5_root, output_dir=a.output_dir, frames_per_volume=a.frames_per_volume,
                  frame_batch_size=a.frame_batch_size, study_batch_size=a.study_batch_size, amp=a.amp)
    if a.dataset == "nlst":
        result = extract_nlst_core11_embeddings(manifest_path=a.manifest, max_cases=a.max_cases, **common)
    else:
        result = extract_core11_embeddings(train_manifest=a.train_manifest, test_manifest=a.test_manifest,
                                           train_label_csv=a.train_labels, test_label_csv=a.test_labels,
                                           max_cases_per_split=a.max_cases, **common)
    print(json.dumps(result, default=str)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
