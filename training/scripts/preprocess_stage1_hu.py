#!/usr/bin/env python3
"""Build the organct Stage 1 CT-RATE HU/seg cache."""

from __future__ import annotations

import argparse
from pathlib import Path

from organct.stage1_preprocessing import run_distributed_preprocessing


DEFAULT_SOURCE_ROOT = Path("/path/to/data/CTRATE/dataset")
DEFAULT_OUTPUT_ROOT = Path(
    "/path/to/cache/CTRATE/organct_stage1_hu_seg_h5_512_1mm_3plane"
)
DEFAULT_CANONICAL_REUSE_ROOT = Path(
    "/path/to/cache/CTRATE/organct_stage1_hu_h5_512_1mm"
)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-image-root", type=Path, default=DEFAULT_SOURCE_ROOT / "train_fixed"
    )
    parser.add_argument(
        "--train-seg-root", type=Path, default=DEFAULT_SOURCE_ROOT / "train_fixed_seg"
    )
    parser.add_argument(
        "--valid-image-root", type=Path, default=DEFAULT_SOURCE_ROOT / "valid_fixed"
    )
    parser.add_argument(
        "--valid-seg-root", type=Path, default=DEFAULT_SOURCE_ROOT / "valid_fixed_seg"
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--reuse-canonical-root",
        type=Path,
        default=DEFAULT_CANONICAL_REUSE_ROOT,
        help="reuse validated completed v1 cubic caches before source NIfTI",
    )
    parser.add_argument("--target-size", type=int, default=512)
    parser.add_argument("--spacing-mm", type=float, default=1.0)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--padding-hu", type=float, default=-1024.0)
    parser.add_argument("--lung-margin-mm", type=float, default=24.0)
    parser.add_argument("--occupied-threshold-hu", type=float, default=-900.0)
    parser.add_argument("--occupied-min-fraction", type=float, default=0.01)
    parser.add_argument("--occupied-margin-slices", type=int, default=2)
    parser.add_argument("--allow-affine-conflict", action="store_true")
    parser.add_argument("--max-cases-per-split", type=int)
    parser.add_argument(
        "--retry-failures-from",
        type=Path,
        help=(
            "process only failures recorded in an existing summary.json and "
            "merge recovered rows into the existing manifests"
        ),
    )
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = get_parser().parse_args()
    run_distributed_preprocessing(args)


if __name__ == "__main__":
    main()
