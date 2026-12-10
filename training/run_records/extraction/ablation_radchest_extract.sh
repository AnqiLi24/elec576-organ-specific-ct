#!/bin/bash
# Organ embeddings of the frozen 17-organ encoder and two adaptation variants for RAD-ChestCT (one GPU, sequential).
# One rank per GPU of $GPU (comma list); same path on both servers. Resumable with the same GPU count: rerun as is.
#   GPU=0,7 bash ablation_radchest_extract.sh        (WAIT_CLS=1 waits for the whole-scan CLS job first)
REPO=/path/to/repo/training; PY=python
H=/path/to/cache/RAD-ChestCT/organct_axial_hu_seg_h5_512_1mm_geometryfix_v2; L=/path/to/code/radchestct_downstream_v2/generated_labels
A=/path/to/outputs/organ_runs/organct_organs17_i199999; RUN=/path/to/outputs/organct-dinov3/stage2/organs17clinical_gray_t99999_g512l112_uniform_pos75_negq15_null10_w0_jw12500_blr1e-4_nlr2e-4_s200k_bs128_g4-7
EXT=/path/to/outputs/organ_runs/external_embeddings; LOG=$EXT/ablation_radchest.log; mkdir -p $EXT
declare -A CK=( [frozen_17organs]=$RUN/eval/training_199999/teacher_checkpoint.pth
                [shared_head]=$A/age_finetune/predmask_stopgrad_uniform64_5ep_g4b2/checkpoints/epoch_005.pth
                [finding_supervision]=$A/age_finetune/v2_perorgan_concept_g4b2/checkpoints/epoch_005.pth )
[[ -n "$WAIT_CLS" ]] && until grep -q "INSPECT rc=" /path/to/outputs/organ_runs/stage1_ct_dinov3_i99999/embeddings/extract_external.log 2>/dev/null; do sleep 120; done
NG=$(awk -F, '{print NF}' <<< "${GPU:-3}")
cd $REPO; export HDF5_USE_FILE_LOCKING=FALSE OL_DIST_BACKEND=gloo CUDA_VISIBLE_DEVICES=${GPU:-3}
for m in ${MODELS:-frozen_17organs shared_head finding_supervision}; do
  OUT=$EXT/$m/radchest; mkdir -p $OUT; echo "$(date -Is) $m start on $(hostname) GPU $CUDA_VISIBLE_DEVICES" >> $LOG
  $PY -m torch.distributed.run --standalone --nproc_per_node=$NG scripts/extract_organs17_radchest_h5.py --config $RUN/config.yaml --checkpoint ${CK[$m]} --checkpoint-iteration 199999 \
    --h5-root $H --train-manifest $H/manifests/train.csv --valid-manifest $H/manifests/valid.csv --test-manifest $H/manifests/test.csv \
    --train-label-csv $L/train_labels.csv --valid-label-csv $L/valid_labels.csv --test-label-csv $L/test_labels.csv --output-dir $OUT ${EXTRA:-} >> $OUT/extract.log 2>&1
  echo "$(date -Is) $m rc=$?" >> $LOG
done
