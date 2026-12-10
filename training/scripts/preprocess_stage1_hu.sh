#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/path/to/cache/CTRATE/organct_stage1_hu_seg_h5_512_1mm_3plane}"

exec env \
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" \
  PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  HDF5_USE_FILE_LOCKING=FALSE \
  "${PYTHON_BIN}" -m torch.distributed.run \
  --standalone \
  --nproc_per_node="${NPROC_PER_NODE}" \
  "${REPO_ROOT}/scripts/preprocess_stage1_hu.py" \
  --output-root "${OUTPUT_ROOT}" \
  "$@"
