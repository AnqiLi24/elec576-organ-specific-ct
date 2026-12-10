#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/path/to/repo/training
OUTPUT_DIR=/path/to/outputs/organct-dinov3/phase_b/gray_from_g256_lr5e-5_i74999_g512_lr1e-5_s50000_total125k_bs64
SOURCE_TEACHER=/path/to/outputs/organct-dinov3/two_stage/g0p0_pl50-25-25_gc32-100_lc05-32x8_cr8-bestfb_sbf0p01_cbf0p05_bth-900_g256l112_lr5e-5_minlr1e-6_wu5_s125000_bs64__g512l112_lr1e-5_minlr1e-6_wu1_s15000_bs64/phase_a/eval/training_74999/teacher_checkpoint.pth

exec env \
  PYTHON_BIN=python \
  CUDA_DEVICES=0,1,2,3,4,5,6,7 \
  NPROC_PER_NODE=8 \
  REPORT_TO=wandb \
  WANDB_VERIFY_LOGIN=1 \
  WANDB_PROJECT=organct-dinov3 \
  CONFIG_PATH="${REPO_ROOT}/dinov3/configs/train/organct_vitl16_g0_p0_highres.yaml" \
  OUTPUT_DIR="${OUTPUT_DIR}" \
  INIT_MODE=teacher \
  STAGE1_TEACHER="${SOURCE_TEACHER}" \
  bash "${REPO_ROOT}/scripts/train_stage1_dinov3.sh" \
    train.max_iter=50000 \
    train.iteration_offset=75000 \
    train.teacher_checkpoint_period=12500 \
    train.wandb_project=organct-dinov3 \
    train.wandb_group=stage1-hparam-search \
    train.wandb_run_name=organct-dinov3-gray-b-from75k-g512-lr1e-5-s50k-total125k-bs64 \
    train.wandb_tags=stage1,hparam,phase-b,grayscale,native-rgb,global512,from75000,steps50000,total125000,lr1e-5,bs64,sbf0p01_cbf0p05_bth-900 \
    ct.input_mode=grayscale \
    ct.augmentation_profile=native_rgb \
    ct.min_slice_body_fraction=0.01 \
    ct.min_body_fraction=0.05 \
    ct.body_threshold_hu=-900 \
    crops.global_crops_size=512 \
    crops.local_crops_size=112 \
    teacher.momentum_teacher=0.999 \
    teacher.final_momentum_teacher=1.0 \
    teacher.warmup_teacher_temp=0.07 \
    teacher.warmup_teacher_temp_epochs=0 \
    optim.epochs=40 \
    optim.lr=1e-5 \
    optim.min_lr=1e-6 \
    optim.warmup_epochs=1 \
    optim.freeze_last_layer_epochs=0
