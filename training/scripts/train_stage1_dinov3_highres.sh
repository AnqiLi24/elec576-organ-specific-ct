#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

export CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/dinov3/configs/train/organct_vitl16_g0_p0_highres.yaml}"
export OUTPUT_DIR="${OUTPUT_DIR:-/path/to/outputs/organct_stage1_g0_p0_highres512}"
export INIT_MODE="${INIT_MODE:-teacher}"

if [[ "${INIT_MODE}" == "teacher" && -z "${STAGE1_TEACHER:-}" ]]; then
  echo "Set STAGE1_TEACHER to the completed 256-stage eval/final/teacher_checkpoint.pth" >&2
  exit 2
fi

exec "${REPO_ROOT}/scripts/train_stage1_dinov3.sh" "$@"
