#!/bin/bash
# CT-adapted DINOv3 (Stage-1 teacher, iteration 99,999) whole-scan CLS for RAD-ChestCT and INSPECT on a GPU server, one GPU shared by
# NW ranks (reading is the bottleneck). Resumable: rerun as is.  GPU=3 NW=6 bash fm_cls_extract.sh [smoke]
REPO=/path/to/repo/training; PY=python
S1=/path/to/outputs/organct_stage1; OUT=/path/to/outputs/organ_runs/stage1_ct_dinov3_i99999/embeddings
HR=/path/to/cache/RAD-ChestCT/organct_axial_hu_seg_h5_512_1mm_geometryfix_v2; L=/path/to/code/radchestct_downstream_v2/generated_labels
HI=/path/to/cache/INSPECT/organct_axial_hu_h5_512_1mm
cd $REPO; export HDF5_USE_FILE_LOCKING=FALSE OL_DIST_BACKEND=gloo MASTER_ADDR=127.0.0.1 CUDA_VISIBLE_DEVICES=${GPU:-3}; NW=${NW:-6}
COMMON="--config $S1/config.yaml --checkpoint $S1/eval/training_99999/teacher_checkpoint.pth --checkpoint-iteration 99999"
SFX=""; EXTRA_R=""; EXTRA_I=""
if [[ "$1" == smoke ]]; then SFX=_smoke; EXTRA_R="--max-cases-per-split 8"; EXTRA_I="--max-cases 16"; NW=2; fi
run() {  # NW ranks on the one GPU
  local port=$((29600 + RANDOM % 300)) pids=() r rc=0
  for r in $(seq 0 $((NW - 1))); do RANK=$r LOCAL_RANK=0 WORLD_SIZE=$NW MASTER_PORT=$port $PY "$@" --frame-batch-size 128 & pids+=($!); done
  for r in "${pids[@]}"; do wait $r || rc=1; done; return $rc
}
mkdir -p $OUT/radchest$SFX $OUT/inspect$SFX; LOG=$OUT/extract_external$SFX.log
echo "$(date -Is) RAD-ChestCT start, GPU $CUDA_VISIBLE_DEVICES, $NW ranks" >> $LOG
run scripts/extract_cls_radchest_h5.py $COMMON --h5-root $HR --train-manifest $HR/manifests/train.csv --valid-manifest $HR/manifests/valid.csv --test-manifest $HR/manifests/test.csv \
  --train-label-csv $L/train_labels.csv --valid-label-csv $L/valid_labels.csv --test-label-csv $L/test_labels.csv --output-dir $OUT/radchest$SFX $EXTRA_R >> $OUT/radchest$SFX/extract.log 2>&1
echo "$(date -Is) RAD-ChestCT rc=$?" >> $LOG
run scripts/extract_cls_h5.py nlst $COMMON --h5-root $HI --manifest $HI/manifests/all.csv --output-dir $OUT/inspect$SFX $EXTRA_I >> $OUT/inspect$SFX/extract.log 2>&1
echo "$(date -Is) INSPECT rc=$?" >> $LOG
