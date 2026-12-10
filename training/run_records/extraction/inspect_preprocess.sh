#!/bin/bash
# INSPECT CTPA -> axial HU cache on a GPU server: 16 workers over 4 GPUs (4 per GPU), then merge. Resumable (cached cases skipped).
REPO=/path/to/repo/training; PY=python
OUT=/path/to/cache/INSPECT/organct_axial_hu_h5_512_1mm; W=16; LOG=/path/to/cache/INSPECT/logs; mkdir -p $LOG
cd $REPO; export HDF5_USE_FILE_LOCKING=FALSE OMP_NUM_THREADS=4
echo "$(date -Is) inventory" >> $LOG/chain.log
$PY scripts/preprocess_inspect_axial_h5_parallel.py inventory --output-root $OUT > $LOG/inventory.log 2>&1 || { echo "inventory failed" >> $LOG/chain.log; exit 1; }
echo "$(date -Is) workers start" >> $LOG/chain.log
pids=()
for ((r=0; r<W; r++)); do gpu=$((r % 4)); CUDA_VISIBLE_DEVICES=$gpu nohup $PY scripts/preprocess_inspect_axial_h5_parallel.py worker --output-root $OUT --worker-world-size $W --worker-rank $r > $LOG/worker_$r.log 2>&1 & pids+=($!); done
echo "${pids[@]}" > $LOG/worker_pids
for p in "${pids[@]}"; do wait $p; done
echo "$(date -Is) workers done" >> $LOG/chain.log
$PY scripts/preprocess_inspect_axial_h5_parallel.py merge --output-root $OUT --worker-world-size $W > $LOG/merge.log 2>&1; echo "$(date -Is) merge rc=$?" >> $LOG/chain.log
