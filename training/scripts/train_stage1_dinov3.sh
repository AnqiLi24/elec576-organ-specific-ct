#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
ALLOW_NON_8_GPU="${ALLOW_NON_8_GPU:-0}"
CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/dinov3/configs/train/organct_vitl16_g0_p0.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-/path/to/outputs/organct_stage1}"
REPORT_TO="${REPORT_TO:-wandb}"
WANDB_VERIFY_LOGIN="${WANDB_VERIFY_LOGIN:-1}"
export WANDB_PROJECT="${WANDB_PROJECT:-organct-stage1}"
DINOV3_WEIGHTS="${DINOV3_WEIGHTS:-/path/to/code/headCT/weights/dinov3-vitl16-pretrain-lvd1689m/model.safetensors}"
INIT_MODE="${INIT_MODE:-backbone}"
STAGE1_TEACHER="${STAGE1_TEACHER:-}"
CACHE_ROOT_DEFAULT="/path/to/cache/CTRATE/organct_stage1_hu_seg_h5_512_1mm_3plane"
MANIFEST="${MANIFEST:-${CACHE_ROOT_DEFAULT}/manifests/train.csv}"
HU_ROOT="${HU_ROOT:-${CACHE_ROOT_DEFAULT}}"
VOLUME_LAYOUT="${VOLUME_LAYOUT:-DHW}"
REQUIRE_INT16="${REQUIRE_INT16:-true}"

IFS=',' read -r -a CUDA_DEVICE_LIST <<< "${CUDA_DEVICES}"
if [[ "${ALLOW_NON_8_GPU}" != "1" ]]; then
  if [[ "${NPROC_PER_NODE}" != "8" || "${#CUDA_DEVICE_LIST[@]}" != "8" ]]; then
    echo "production Stage 1 requires exactly 8 GPUs; set ALLOW_NON_8_GPU=1 only for smoke tests" >&2
    exit 2
  fi
fi
if [[ "${NPROC_PER_NODE}" != "${#CUDA_DEVICE_LIST[@]}" ]]; then
  echo "NPROC_PER_NODE=${NPROC_PER_NODE} does not match CUDA_DEVICES count ${#CUDA_DEVICE_LIST[@]}" >&2
  exit 2
fi
case "${REPORT_TO}" in
  wandb|none) ;;
  *) echo "REPORT_TO must be wandb or none, got: ${REPORT_TO}" >&2; exit 2 ;;
esac
if [[ "${REPORT_TO}" == "wandb" && "${WANDB_VERIFY_LOGIN}" == "1" ]]; then
  case "${WANDB_MODE:-online}" in
    offline|disabled) ;;
    *) "${PYTHON_BIN}" -m wandb login --verify ;;
  esac
fi

if [[ ! -f "${MANIFEST}" ]]; then
  echo "manifest not found: ${MANIFEST}" >&2
  exit 2
fi
if [[ ! -d "${HU_ROOT}" ]]; then
  echo "HU cache root not found: ${HU_ROOT}" >&2
  exit 2
fi
case "${INIT_MODE}" in
  backbone)
    if [[ ! -f "${DINOV3_WEIGHTS}" ]]; then
      echo "DINOv3 weights not found: ${DINOV3_WEIGHTS}" >&2
      exit 2
    fi
    INIT_OVERRIDES=(
      "student.pretrained_weights=${DINOV3_WEIGHTS}"
      "student.resume_from_teacher_chkpt="
    )
    ;;
  teacher)
    if [[ -z "${STAGE1_TEACHER}" || ! -f "${STAGE1_TEACHER}" ]]; then
      echo "INIT_MODE=teacher requires an existing STAGE1_TEACHER: ${STAGE1_TEACHER:-<unset>}" >&2
      exit 2
    fi
    INIT_OVERRIDES=(
      "student.pretrained_weights="
      "student.resume_from_teacher_chkpt=${STAGE1_TEACHER}"
    )
    ;;
  *)
    echo "INIT_MODE must be backbone or teacher, got: ${INIT_MODE}" >&2
    exit 2
    ;;
esac

DATASET_SPEC="CTRateHUCSV:csv_path=${MANIFEST}:root=${HU_ROOT}:split=train:volume_layout=${VOLUME_LAYOUT}:require_int16=${REQUIRE_INT16}"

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
  "${INIT_OVERRIDES[@]}" \
  "$@"
