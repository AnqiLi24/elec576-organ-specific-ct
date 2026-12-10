#!/bin/bash
# INSPECT organ embeddings of the frozen encoders and the adaptation variants, as a pool of (model, part) units that any
# number of single-GPU workers can take.  The INSPECT manifest is split into NP parts; a worker claims a unit with a lock
# directory, extracts it (world size 1) and moves on.  Resumable: a unit whose worker died is retaken after its lock is
# removed (rmdir $EXT/locks/<model>_part<k>).        GPU=3 bash ablation_inspect_worker.sh
REPO=/path/to/repo/training; PY=python
H=/path/to/cache/INSPECT/organct_axial_hu_h5_512_1mm; NP=${NP:-8}; MP=$H/manifests/parts$NP
A=/path/to/outputs/organ_runs/organct_organs17_i199999; RUN=/path/to/outputs/organct-dinov3/stage2/organs17clinical_gray_t99999_g512l112_uniform_pos75_negq15_null10_w0_jw12500_blr1e-4_nlr2e-4_s200k_bs128_g4-7
C11=/path/to/outputs/organct-dinov3/ablation/organct_dinov3_core11_t99999_g512l112_target1pct_bbox75_none_w0_jw12500_blr1e-4_nlr2e-4_factorized_a0p13_m0p992_s200k_bs64/eval/final/teacher_checkpoint.pth
EXT=/path/to/outputs/organ_runs/external_embeddings; LOG=$EXT/ablation_inspect.log; mkdir -p $EXT/locks
declare -A CK=( [frozen_17organs]=$RUN/eval/training_199999/teacher_checkpoint.pth [frozen_11organs]=$C11
                [shared_head]=$A/age_finetune/predmask_stopgrad_uniform64_5ep_g4b2/checkpoints/epoch_005.pth
                [finding_supervision]=$A/age_finetune/v2_perorgan_concept_g4b2/checkpoints/epoch_005.pth )
if [[ ! -f $MP/part0.csv ]]; then   # split the manifest once (header kept in every part)
  mkdir -p $MP.tmp$$ && awk -v n=$NP -v d=$MP.tmp$$ 'NR==1{h=$0; for(i=0;i<n;i++) print h > d"/part"i".csv"; next}{print > d"/part"((NR-2)%n)".csv"}' $H/manifests/all.csv && mv $MP.tmp$$ $MP 2>/dev/null || rm -rf $MP.tmp$$
fi
[[ -n "$WAIT_FOR" ]] && until grep -q "$WAIT_FOR" ${WAIT_FILE}; do sleep 120; done
cd $REPO; export HDF5_USE_FILE_LOCKING=FALSE CUDA_VISIBLE_DEVICES=${GPU:-3}
for m in ${MODELS:-frozen_17organs frozen_11organs shared_head finding_supervision}; do
  for k in $(seq 0 $((NP - 1))); do
    OUT=$EXT/$m/inspect/part$k
    mkdir $EXT/locks/${m}_part$k 2>/dev/null || continue
    mkdir -p $OUT; echo "$(date -Is) $m part$k start on $(hostname) GPU $CUDA_VISIBLE_DEVICES" >> $LOG
    if [[ $m == frozen_11organs ]]; then SCRIPT="scripts/extract_nlst_core11_h5.py"; CFG=$REPO/dinov3/configs/train/organct_dinov3_core11_gray_g512.yaml
    else SCRIPT="scripts/extract_organs17_h5.py nlst"; CFG=$RUN/config.yaml; fi
    $PY $SCRIPT --config $CFG --checkpoint ${CK[$m]} --checkpoint-iteration 199999 --h5-root $H --manifest $MP/part$k.csv --output-dir $OUT ${EXTRA:-} >> $OUT/extract.log 2>&1
    rc=$?; echo "$(date -Is) $m part$k rc=$rc" >> $LOG
    [[ $rc == 0 ]] || rmdir $EXT/locks/${m}_part$k
  done
done
echo "$(date -Is) worker on GPU $CUDA_VISIBLE_DEVICES finished" >> $LOG
