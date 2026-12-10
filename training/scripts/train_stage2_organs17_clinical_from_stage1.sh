#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SHARED_ROOT="${SHARED_ROOT:-/path/to/home}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CACHE_ROOT="${CACHE_ROOT:-/path/to/cache/CTRATE/organct_stage1_hu_seg_h5_512_1mm_3plane}"
MANIFEST="${MANIFEST:-${CACHE_ROOT}/manifests/train.csv}"
SIDECAR_ROOT="${SIDECAR_ROOT:-${SHARED_ROOT}/outputs/organct-dinov3/stage2_index_organs17_clinical_v1}"
CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/dinov3/configs/train/organct_stage2_organs17_clinical_gray_g512.yaml}"
STAGE1_TEACHER="${STAGE1_TEACHER:-${SHARED_ROOT}/outputs/organct-dinov3/phase_b/gray_from_g256_lr5e-5_i74999_g512_lr1e-5_s50000_total125k_bs64/eval/training_99999/teacher_checkpoint.pth}"
OUTPUT_DIR="${OUTPUT_DIR:-${SHARED_ROOT}/outputs/organct-dinov3/stage2/organs17clinical_gray_t99999_g512l112_uniform_pos75_negq15_null10_w0_jw12500_blr1e-4_nlr2e-4_s200k_bs128_g4-7}"
NUM_WORKERS="${NUM_WORKERS:-8}"

for required in \
  "${PYTHON_BIN}" \
  "${CONFIG_PATH}" \
  "${MANIFEST}" \
  "${STAGE1_TEACHER}" \
  "${SIDECAR_ROOT}/metadata.json" \
  "${SIDECAR_ROOT}/eligible_bits.npy" \
  "${SIDECAR_ROOT}/eligible_counts.npy"; do
  if [[ ! -e "${required}" ]]; then
    echo "organs15 Stage-2 input missing: ${required}" >&2
    exit 2
  fi
done

"${PYTHON_BIN}" - "${SIDECAR_ROOT}/metadata.json" <<'PY'
import json
import sys

path = sys.argv[1]
metadata = json.load(open(path, encoding="utf-8"))
names = [entry["name"] for entry in metadata["concepts"]]
if not metadata.get("complete") or metadata.get("concept_set") != "organs17_clinical":
    raise SystemExit(f"not a complete organs17_clinical sidecar: {path}")
if len(names) != 17 or len(set(names)) != 17:
    raise SystemExit(f"organs17_clinical sidecar must contain 17 unique concepts, got {len(names)}")
PY

export SHARED_ROOT PYTHON_BIN CACHE_ROOT MANIFEST SIDECAR_ROOT CONFIG_PATH
export STAGE1_TEACHER OUTPUT_DIR NUM_WORKERS
export CONCEPT_SET=organs17_clinical
export CONCEPT_SAMPLING=uniform

echo "initializing organs15 Stage 2 from Stage-1 EMA teacher"
echo "teacher=${STAGE1_TEACHER}"
echo "sidecar=${SIDECAR_ROOT}"
echo "output=${OUTPUT_DIR}"

exec "${REPO_ROOT}/scripts/train_stage2_organct.sh" \
  train.num_workers="${NUM_WORKERS}" \
  "$@"
