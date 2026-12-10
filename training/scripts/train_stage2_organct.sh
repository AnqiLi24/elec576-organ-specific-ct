#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SHARED_ROOT="${SHARED_ROOT:-/path/to/home}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
ALLOW_NON_8_GPU="${ALLOW_NON_8_GPU:-0}"
CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/dinov3/configs/train/organct_stage2_scratch_gray_g512.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-${SHARED_ROOT}/outputs/organct-dinov3/stage2/scratch_gray_t99999_g512l112_seen18_c70p30_pos75_negq15_null10_mass025_target1pct_bbox75_none_w0_jw12500_blr1e-4_nlr2e-4_factorized_a0p13_m0p992_s200k_bs64}"
REPORT_TO="${REPORT_TO:-wandb}"
WANDB_VERIFY_LOGIN="${WANDB_VERIFY_LOGIN:-1}"
CACHE_ROOT="${CACHE_ROOT:-/path/to/cache/CTRATE/organct_stage1_hu_seg_h5_512_1mm_3plane}"
MANIFEST="${MANIFEST:-${CACHE_ROOT}/manifests/train.csv}"
SIDECAR_ROOT="${SIDECAR_ROOT:-${SHARED_ROOT}/outputs/organct-dinov3/stage2_index_exact_v1}"
CONCEPT_SET="${CONCEPT_SET:-expanded18}"
CONCEPT_SAMPLING="${CONCEPT_SAMPLING:-auto}"
STAGE1_TEACHER="${STAGE1_TEACHER:-${SHARED_ROOT}/outputs/organct-dinov3/phase_b/gray_from_g256_lr5e-5_i74999_g512_lr1e-5_s50000_total125k_bs64/eval/training_99999/teacher_checkpoint.pth}"

IFS=',' read -r -a CUDA_DEVICE_LIST <<< "${CUDA_DEVICES}"
if [[ "${ALLOW_NON_8_GPU}" != "1" && ( "${NPROC_PER_NODE}" != "8" || "${#CUDA_DEVICE_LIST[@]}" != "8" ) ]]; then
  echo "production Stage2 requires exactly eight GPUs" >&2
  exit 2
fi
if [[ "${NPROC_PER_NODE}" != "${#CUDA_DEVICE_LIST[@]}" ]]; then
  echo "NPROC_PER_NODE does not match CUDA_DEVICES" >&2
  exit 2
fi
for required in "${CONFIG_PATH}" "${MANIFEST}" "${STAGE1_TEACHER}" "${SIDECAR_ROOT}/metadata.json" "${SIDECAR_ROOT}/eligible_bits.npy" "${SIDECAR_ROOT}/eligible_counts.npy"; do
  if [[ ! -e "${required}" ]]; then
    echo "required Stage2 input is missing: ${required}" >&2
    exit 2
  fi
done
if [[ "${REPORT_TO}" == "wandb" && "${WANDB_VERIFY_LOGIN}" == "1" ]]; then
  case "${WANDB_MODE:-online}" in
    offline|disabled) ;;
    *) "${PYTHON_BIN}" -m wandb login --verify ;;
  esac
fi

DATASET_SPEC="CTRateOrganH5:csv_path=${MANIFEST}:root=${CACHE_ROOT}:sidecar_root=${SIDECAR_ROOT}:split=train:plane_weights=0.5,0.25,0.25:handle_cache_size=8:concept_set=${CONCEPT_SET}:concept_sampling=${CONCEPT_SAMPLING}"
mkdir -p "${OUTPUT_DIR}/logs"

exec env \
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" \
  PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="${NPROC_PER_NODE}" \
  "${REPO_ROOT}/dinov3/train/train.py" \
  --config-file "${CONFIG_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  train.dataset_path="${DATASET_SPEC}" \
  train.report_to="${REPORT_TO}" \
  student.pretrained_weights= \
  student.resume_from_teacher_chkpt="${STAGE1_TEACHER}" \
  "$@"
