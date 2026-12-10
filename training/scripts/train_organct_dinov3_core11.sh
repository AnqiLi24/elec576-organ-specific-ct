#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SHARED_ROOT="${SHARED_ROOT:-/path/to/home}"

export CONCEPT_SET="core11"
export CONFIG_PATH="${CONFIG_PATH:-${SCRIPT_DIR}/../dinov3/configs/train/organct_dinov3_core11_gray_g512.yaml}"
export OUTPUT_DIR="${OUTPUT_DIR:-${SHARED_ROOT}/outputs/organct-dinov3/ablation/organct_dinov3_core11_t99999_g512l112_target1pct_bbox75_none_w0_jw12500_blr1e-4_nlr2e-4_factorized_a0p13_m0p992_s200k_bs64}"

exec "${SCRIPT_DIR}/train_stage2_organct.sh" "$@"
