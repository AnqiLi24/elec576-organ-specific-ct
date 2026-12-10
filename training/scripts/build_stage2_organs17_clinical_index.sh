#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
SHARED_ROOT="${SHARED_ROOT:-/path/to/home}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CACHE_ROOT="${CACHE_ROOT:-/path/to/cache/CTRATE/organct_stage1_hu_seg_h5_512_1mm_3plane}"
MANIFEST="${MANIFEST:-${CACHE_ROOT}/manifests/train.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-${SHARED_ROOT}/outputs/organct-dinov3/stage2_index_organs17_clinical_v1}"
WORLD_SIZE="${WORLD_SIZE:-32}"
RETRY_ERRORS="${RETRY_ERRORS:-1}"
BUILDER="${REPO_ROOT}/scripts/build_stage2_eligible_slice_index.py"

for required in "${PYTHON_BIN}" "${MANIFEST}" "${BUILDER}"; do
  if [[ ! -e "${required}" ]]; then
    echo "organs17_clinical index input missing: ${required}" >&2
    exit 2
  fi
done
if (( WORLD_SIZE <= 0 )); then
  echo "WORLD_SIZE must be positive" >&2
  exit 2
fi

mkdir -p "${OUTPUT_DIR}/logs"
pids=()
cleanup() {
  for pid in "${pids[@]:-}"; do
    kill -TERM "${pid}" 2>/dev/null || true
  done
}
trap cleanup INT TERM

echo "building organs17_clinical eligible index with ${WORLD_SIZE} resumable workers"
for (( rank=0; rank<WORLD_SIZE; rank++ )); do
  worker_args=(
    --cache-root "${CACHE_ROOT}"
    --manifest "${MANIFEST}"
    --output-dir "${OUTPUT_DIR}"
    --concept-set organs17_clinical
    --rank "${rank}"
    --world-size "${WORLD_SIZE}"
  )
  if [[ "${RETRY_ERRORS}" == "1" ]]; then
    worker_args+=(--retry-errors)
  fi
  "${PYTHON_BIN}" -u "${BUILDER}" "${worker_args[@]}" \
    > "${OUTPUT_DIR}/logs/rank_${rank}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
pids=()
if [[ "${status}" != "0" ]]; then
  echo "at least one organs17_clinical index worker failed; inspect ${OUTPUT_DIR}/logs" >&2
  exit "${status}"
fi

"${PYTHON_BIN}" -u "${BUILDER}" \
  --cache-root "${CACHE_ROOT}" \
  --manifest "${MANIFEST}" \
  --output-dir "${OUTPUT_DIR}" \
  --concept-set organs17_clinical \
  --merge \
  > "${OUTPUT_DIR}/logs/merge.log" 2>&1

"${PYTHON_BIN}" - "${OUTPUT_DIR}/metadata.json" <<'PY'
import json
import sys

path = sys.argv[1]
metadata = json.load(open(path, encoding="utf-8"))
names = [entry["name"] for entry in metadata["concepts"]]
if not metadata.get("complete") or metadata.get("concept_set") != "organs17_clinical":
    raise SystemExit(f"invalid organs17_clinical metadata: {path}")
# Derive the expected count from the registry. Hard-coding it here is how a
# copy-pasted launcher ends up asserting the previous vocabulary's size.
sys.path.insert(0, "/path/to/repo/training")
from dinov3.data.organ_concepts import get_stage2_concept_set

expected = len(get_stage2_concept_set(metadata["concept_set"]))
if len(names) != expected or len(set(names)) != expected:
    raise SystemExit(f"expected {expected} unique concepts, got {len(names)}/{len(set(names))}")
print(f"validated organs17_clinical sidecar: volumes={metadata['volumes']} concepts={len(names)}")
PY

echo "organs17_clinical eligible index ready: ${OUTPUT_DIR}"
