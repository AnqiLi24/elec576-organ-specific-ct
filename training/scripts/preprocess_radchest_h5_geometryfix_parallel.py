#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from organct.radchest_h5_parallel_geometryfix import merge_workers, run_worker  # noqa: E402
from organct.stage1_preprocessing import Stage1CacheConfig  # noqa: E402

def main():
    p=argparse.ArgumentParser(); p.add_argument("command",choices=("worker","merge")); p.add_argument("--worker-world-size",type=int,required=True); p.add_argument("--worker-rank",type=int)
    p.add_argument("--image-root",type=Path,default=Path("/path/to/data/RAD-ChestCT/nii")); p.add_argument("--seg-root",type=Path,default=Path("/path/to/data/RAD-ChestCT/seg_totalsegmentator"))
    labels=Path(__file__).resolve().parents[2]/"radchestct_downstream_v2"/"generated_labels"
    p.add_argument("--train-csv",type=Path,default=labels/"train_labels.csv"); p.add_argument("--valid-csv",type=Path,default=labels/"valid_labels.csv"); p.add_argument("--test-csv",type=Path,default=labels/"test_labels.csv")
    p.add_argument("--output-root",type=Path,default=Path("/path/to/cache/RAD-ChestCT/organct_axial_hu_seg_h5_512_1mm_geometryfix_v2")); a=p.parse_args(); cfg=Stage1CacheConfig()
    common=dict(worker_world_size=a.worker_world_size,image_root=a.image_root,seg_root=a.seg_root,train_csv=a.train_csv,valid_csv=a.valid_csv,test_csv=a.test_csv,output_root=a.output_root,config=cfg)
    result=run_worker(worker_rank=a.worker_rank,**common) if a.command=="worker" else merge_workers(**common); print(json.dumps(result,indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
