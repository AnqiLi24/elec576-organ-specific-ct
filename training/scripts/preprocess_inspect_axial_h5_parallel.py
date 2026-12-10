#!/usr/bin/env python3
"""INSPECT CTPA (Stanford, full-resolution NIfTI) -> axial-only 1 mm / 512 Organct HU cache, same contract and
CLI as scripts/preprocess_nlst_axial_h5_parallel.py (inventory | worker | merge). Only the case discovery differs:
INSPECT is a flat directory of <impression_id>.nii.gz; patient_id comes from study_mapping (person_id) when the
mapping file is given, else the impression id itself. Default paths point at /path/to/data/inspect/metadata/full.
usage: preprocess_inspect_axial_h5_parallel.py inventory|worker|merge [--image-root ..] [--output-root ..]
       [--worker-world-size N] [--worker-rank r] [--max-cases n]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from organct import nlst_axial_h5_preprocessing as pre  # noqa: E402
from organct.stage1_preprocessing import Stage1CacheConfig  # noqa: E402

MAPPING = Path("/path/to/data/inspect/metadata/full/study_mapping_20250611.tsv")


def discover_inspect_cases(image_root: Path) -> list[pre.NlstCase]:
    image_root = image_root.expanduser().resolve()
    person = {}
    if MAPPING.is_file():
        with MAPPING.open(newline="", encoding="utf-8") as h:
            for row in csv.DictReader(h, delimiter="\t"):
                person[row["image_id"]] = row["person_id"]
    cases, seen = [], set()
    for path in sorted(image_root.glob("*.nii.gz")):
        study_id = path.name[:-7]
        if study_id in seen:
            raise ValueError(f"duplicate INSPECT case: {path.name}")
        seen.add(study_id)
        cases.append(pre.NlstCase(patient_id=str(person.get(study_id, study_id)), study_id=study_id, relative_path=path.name, image_path=path))
    if not cases:
        raise ValueError(f"no INSPECT NIfTI files below {image_root}")
    return cases


pre.discover_nlst_cases = discover_inspect_cases          # the inventory / worker / merge helpers call it by module global
pre.PREPROCESS_VERSION = "organct_inspect_axial_hu_h5_512_1mm_header_lps_v1"
pre.EXPECTED_SOURCE_AXCODES = "LAS"


def _cache_path(output_root: Path, case: pre.NlstCase) -> Path:   # flat layout: cases/<study>.h5 (23k files)
    return output_root / "cases" / f"{case.study_id}.h5"


pre._cache_path = _cache_path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("inventory", "worker", "merge"))
    p.add_argument("--image-root", type=Path, default=Path("/path/to/data/inspect/metadata/full/CTPA"))
    p.add_argument("--output-root", type=Path, default=Path("/path/to/cache/INSPECT/organct_axial_hu_h5_512_1mm"))
    p.add_argument("--worker-world-size", type=int, default=16)
    p.add_argument("--worker-rank", type=int)
    p.add_argument("--max-cases", type=int, default=0)
    a = p.parse_args(); config = Stage1CacheConfig()
    if a.command == "inventory":
        result = pre.write_inventory(a.image_root, a.output_root, max_cases=a.max_cases)
    elif a.command == "worker":
        if a.worker_rank is None:
            raise ValueError("worker requires --worker-rank")
        result = pre.run_worker(worker_rank=a.worker_rank, worker_world_size=a.worker_world_size, image_root=a.image_root, output_root=a.output_root, config=config)
    else:
        result = pre.merge_workers(worker_world_size=a.worker_world_size, image_root=a.image_root, output_root=a.output_root, config=config)
        if result["errors"]:
            print(json.dumps(result, indent=2)); return 1
    print(json.dumps(result, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
