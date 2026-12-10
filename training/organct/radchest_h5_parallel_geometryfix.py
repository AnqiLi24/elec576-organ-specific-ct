"""Independent multi-worker orchestration for geometry-fixed RAD cache."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .radchest_h5_geometryfix import (
    PREPROCESS_VERSION,
    manifest_row,
    process_radchest_case_geometry_fixed,
)
from .radchest_h5_preprocessing import MANIFEST_FIELDS, _atomic_json, discover_radchest_cases
from .stage1_preprocessing import Stage1CacheConfig


def _discover(image_root, seg_root, train_csv, valid_csv, test_csv):
    return discover_radchest_cases(
        image_root=image_root,
        seg_root=seg_root,
        split_csvs={"train": train_csv, "valid": valid_csv, "test": test_csv},
    )


def run_worker(
    *, worker_rank: int, worker_world_size: int, image_root: Path, seg_root: Path,
    train_csv: Path, valid_csv: Path, test_csv: Path, output_root: Path,
    config: Stage1CacheConfig,
) -> dict[str, Any]:
    if not 0 <= worker_rank < worker_world_size:
        raise ValueError("invalid worker rank")
    config.validate()
    output_root = output_root.expanduser().resolve()
    cases, discovery = _discover(image_root, seg_root, train_csv, valid_csv, test_csv)
    if discovery["missing"]:
        raise FileNotFoundError(f"{len(discovery['missing'])} missing CT/seg pairs")
    local_cases = cases[worker_rank::worker_world_size]
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
    records = []
    for index, case in enumerate(local_cases, 1):
        try:
            metadata, status = process_radchest_case_geometry_fixed(
                case, output_root=output_root, config=config, device=device
            )
            records.append({"status": status, "metadata": metadata})
        except Exception as error:
            records.append({
                "status": "error", "split": case.split, "study_id": case.study_id,
                "error": repr(error), "traceback": traceback.format_exc(),
            })
        if index == 1 or index % 10 == 0 or index == len(local_cases):
            print(
                f"worker={worker_rank}/{worker_world_size} progress={index}/{len(local_cases)} "
                f"cached={sum(x['status']=='cached' for x in records)} "
                f"errors={sum(x['status']=='error' for x in records)}",
                flush=True,
            )
    parts = output_root / "manifests" / f"parts_parallel_w{worker_world_size:03d}"
    path = parts / f"rank{worker_rank:03d}.json"
    _atomic_json(path, records)
    return {
        "worker_rank": worker_rank, "cases": len(local_cases),
        "written": sum(x["status"] == "written" for x in records),
        "cached": sum(x["status"] == "cached" for x in records),
        "errors": sum(x["status"] == "error" for x in records), "part": str(path),
    }


def merge_workers(
    *, worker_world_size: int, image_root: Path, seg_root: Path,
    train_csv: Path, valid_csv: Path, test_csv: Path, output_root: Path,
    config: Stage1CacheConfig,
) -> dict[str, Any]:
    output_root = output_root.expanduser().resolve()
    cases, discovery = _discover(image_root, seg_root, train_csv, valid_csv, test_csv)
    parts = output_root / "manifests" / f"parts_parallel_w{worker_world_size:03d}"
    records = []
    for rank in range(worker_world_size):
        path = parts / f"rank{rank:03d}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        records.extend(json.loads(path.read_text(encoding="utf-8")))
    if len(records) != len(cases):
        raise ValueError(f"{len(records)} worker records for {len(cases)} cases")
    ids = [x["metadata"]["study_id"] if "metadata" in x else x["study_id"] for x in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate study IDs")
    rows = [manifest_row(x["metadata"]) for x in records if x["status"] in {"written", "cached"}]
    rows.sort(key=lambda row: (row["split"], row["study_id"]))
    manifests = output_root / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        with tempfile.NamedTemporaryFile(
            dir=manifests, prefix=f".{split}.", suffix=".tmp", mode="w",
            newline="", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(row for row in rows if row["split"] == split)
        os.replace(temporary, manifests / f"{split}.csv")
    errors = [x for x in records if x["status"] == "error"]
    result = {
        "preprocess_version": PREPROCESS_VERSION, "worker_world_size": worker_world_size,
        "total": len(cases), "written": sum(x["status"] == "written" for x in records),
        "cached": sum(x["status"] == "cached" for x in records), "errors": len(errors),
        "discovery": discovery, "config": asdict(config),
    }
    _atomic_json(manifests / "summary.json", result)
    _atomic_json(manifests / "errors.json", errors)
    return result
