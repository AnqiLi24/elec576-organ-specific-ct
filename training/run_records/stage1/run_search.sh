#!/usr/bin/env bash
set -euo pipefail

# organct Stage 1 clean strong-baseline and one-axis search runner.
#
# Clean means that Phase A always starts from the official DINOv3 backbone and
# uses the validated CT signal policy from iteration zero: exact -1024 canvas
# rejection, >=1% non-air tissue per selected slice, and >=5% per native crop.
# Teachers produced with the exact-only policy are negative controls and must
# not initialize a new Phase B trajectory.
#
# The paper-facing schedule is expressed in optimizer steps, not the arbitrary
# local DINO "official epoch" (1,250 steps here):
#   center = 100k steps at 256 global resolution + 10k steps at 512.
# This is the literature-aligned starting center, not a forced final answer.
# Select the strongest DINOv3 baseline from CT-RATE downstream performance;
# lock the resulting pretraining recipe before evaluating external tasks.

ACTION="${1:-plan}"

SEARCH_ROOT="${SEARCH_ROOT:-/path/to/outputs/organct-dinov3}"
REPO_ROOT="${REPO_ROOT:-/path/to/repo/training}"
LAUNCHER="${LAUNCHER:-${REPO_ROOT}/scripts/train_stage1_dinov3.sh}"
PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG_A="${CONFIG_A:-${REPO_ROOT}/dinov3/configs/train/organct_vitl16_g0_p0.yaml}"
CONFIG_B="${CONFIG_B:-${REPO_ROOT}/dinov3/configs/train/organct_vitl16_g0_p0_highres.yaml}"

CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
REPORT_TO="${REPORT_TO:-wandb}"
WANDB_VERIFY_LOGIN="${WANDB_VERIFY_LOGIN:-0}"
WANDB_PROJECT="${WANDB_PROJECT:-organct-dinov3}"
WANDB_GROUP="${WANDB_GROUP:-stage1-hparam-search}"
ORCHESTRATOR_STATUS_FILE=""

OFFICIAL_EPOCH_LENGTH=1250

# The center is a checkpoint candidate inside one longer fixed-schedule
# trajectory. This avoids retraining each duration with a different scheduler.
CENTER_A_STEPS=100000
CENTER_A_LR=5e-5
CENTER_B_STEPS=10000
CENTER_B_LR=1e-5
PHASE_A_TRAJECTORY_STEPS=125000
PHASE_B_TRAJECTORY_STEPS=15000
A_BATCH_PER_GPU="${A_BATCH_PER_GPU:-64}"
A_NUM_WORKERS="${A_NUM_WORKERS:-8}"
MIN_LR="${MIN_LR:-1e-6}"
MIN_SLICE_BODY_FRACTION="${MIN_SLICE_BODY_FRACTION:-0.01}"
MIN_CROP_BODY_FRACTION="${MIN_CROP_BODY_FRACTION:-0.05}"
BODY_THRESHOLD_HU="${BODY_THRESHOLD_HU:--900}"
SLICE_BODY_TOKEN="${MIN_SLICE_BODY_FRACTION//./p}"
CROP_BODY_TOKEN="${MIN_CROP_BODY_FRACTION//./p}"
BODY_POLICY_TAG="sbf${SLICE_BODY_TOKEN}_cbf${CROP_BODY_TOKEN}_bth${BODY_THRESHOLD_HU}"
VIEW_POLICY_TAG="g0p0_pl50-25-25_gc32-100_lc05-32x8_cr8-bestfb"

# One-axis search neighborhoods; these arrays are documentation and are not
# launched automatically.
PHASE_A_LR_AXIS=(2e-5 5e-5 1e-4)
PHASE_A_STEP_AXIS=(75000 100000 125000)
PHASE_A_REFINEMENT_STEPS=(87500 112500)
PHASE_B_LR_AXIS=(5e-6 1e-5 2e-5)
PHASE_B_STEP_AXIS=(5000 10000 15000)

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "required file not found: $1" >&2
    exit 2
  fi
}

epochs_for_steps() {
  local steps="$1"
  if (( steps <= 0 || steps % OFFICIAL_EPOCH_LENGTH != 0 )); then
    echo "steps must be a positive multiple of ${OFFICIAL_EPOCH_LENGTH}: ${steps}" >&2
    exit 2
  fi
  echo $((steps / OFFICIAL_EPOCH_LENGTH))
}

run_phase_a() {
  local lr="$1"
  local steps="$2"
  local tag="${3:-lr${lr}_steps${steps}_bs${A_BATCH_PER_GPU}}"
  local output_override="${4:-}"
  local schedule_steps="${5:-${steps}}"
  local epochs
  local output_dir
  epochs="$(epochs_for_steps "${schedule_steps}")"
  output_dir="${output_override:-${SEARCH_ROOT}/phase_a/${tag}}"
  mkdir -p "${output_dir}"

  if (( steps > schedule_steps )); then
    echo "phase-a execution steps cannot exceed scheduler horizon: steps=${steps} schedule_steps=${schedule_steps}" >&2
    exit 2
  fi
  echo "[phase-a] output=${output_dir} steps=${steps} schedule_steps=${schedule_steps} epochs=${epochs} lr=${lr} batch_per_gpu=${A_BATCH_PER_GPU} workers=${A_NUM_WORKERS}"
  env \
    PYTHON_BIN="${PYTHON_BIN}" \
    CUDA_DEVICES="${CUDA_DEVICES}" \
    NPROC_PER_NODE="${NPROC_PER_NODE}" \
    REPORT_TO="${REPORT_TO}" \
    WANDB_VERIFY_LOGIN="${WANDB_VERIFY_LOGIN}" \
    WANDB_PROJECT="${WANDB_PROJECT}" \
    CONFIG_PATH="${CONFIG_A}" \
    OUTPUT_DIR="${output_dir}" \
    INIT_MODE=backbone \
    bash "${LAUNCHER}" \
      train.batch_size_per_gpu="${A_BATCH_PER_GPU}" \
      train.num_workers="${A_NUM_WORKERS}" \
      train.max_iter="${steps}" \
      train.iteration_offset=0 \
      train.teacher_checkpoint_period=12500 \
      train.wandb_project="${WANDB_PROJECT}" \
      train.wandb_group="${WANDB_GROUP}" \
      train.wandb_run_name="organct-dinov3-a-${tag}" \
      train.wandb_tags="stage1,hparam,phase-a,global256,runsteps${steps},schedsteps${schedule_steps},lr${lr},bs${A_BATCH_PER_GPU},${BODY_POLICY_TAG}" \
      ct.min_slice_body_fraction="${MIN_SLICE_BODY_FRACTION}" \
      ct.min_body_fraction="${MIN_CROP_BODY_FRACTION}" \
      ct.body_threshold_hu="${BODY_THRESHOLD_HU}" \
      optim.epochs="${epochs}" \
      optim.lr="${lr}" \
      optim.min_lr="${MIN_LR}"
}

run_phase_b() {
  local teacher="$1"
  local offset="$2"
  local lr="$3"
  local steps="$4"
  local tag="${5:-from${offset}_lr${lr}_steps${steps}}"
  local output_override="${6:-}"
  local teacher_output="${teacher%%/eval/*}"
  local epochs
  local output_dir
  require_file "${teacher}"
  if [[ "${teacher}" == /path/to/outputs/organct_stage1* ]]; then
    echo "legacy-crop teacher is forbidden in the clean search: ${teacher}" >&2
    echo "select a teacher produced under ${SEARCH_ROOT}/phase_a instead" >&2
    exit 2
  fi
  if [[ -f "${teacher_output}/NEGATIVE_EXPERIMENT.md" ]]; then
    echo "negative-experiment teacher is forbidden: ${teacher}" >&2
    echo "marker: ${teacher_output}/NEGATIVE_EXPERIMENT.md" >&2
    exit 2
  fi
  epochs="$(epochs_for_steps "${steps}")"
  output_dir="${output_override:-${SEARCH_ROOT}/phase_b/${tag}}"
  mkdir -p "${output_dir}"

  echo "[phase-b] output=${output_dir} source=${teacher} offset=${offset} steps=${steps} epochs=${epochs} lr=${lr}"
  env \
    PYTHON_BIN="${PYTHON_BIN}" \
    CUDA_DEVICES="${CUDA_DEVICES}" \
    NPROC_PER_NODE="${NPROC_PER_NODE}" \
    REPORT_TO="${REPORT_TO}" \
    WANDB_VERIFY_LOGIN="${WANDB_VERIFY_LOGIN}" \
    WANDB_PROJECT="${WANDB_PROJECT}" \
    CONFIG_PATH="${CONFIG_B}" \
    OUTPUT_DIR="${output_dir}" \
    INIT_MODE=teacher \
    STAGE1_TEACHER="${teacher}" \
    bash "${LAUNCHER}" \
      train.max_iter="${steps}" \
      train.iteration_offset="${offset}" \
      train.teacher_checkpoint_period=2500 \
      train.wandb_project="${WANDB_PROJECT}" \
      train.wandb_group="${WANDB_GROUP}" \
      train.wandb_run_name="organct-dinov3-b-${tag}" \
      train.wandb_tags="stage1,hparam,phase-b,global512,steps${steps},lr${lr},bs64,${BODY_POLICY_TAG}" \
      ct.min_slice_body_fraction="${MIN_SLICE_BODY_FRACTION}" \
      ct.min_body_fraction="${MIN_CROP_BODY_FRACTION}" \
      ct.body_threshold_hu="${BODY_THRESHOLD_HU}" \
      crops.global_crops_size=512 \
      teacher.momentum_teacher=0.999 \
      teacher.warmup_teacher_temp=0.07 \
      teacher.warmup_teacher_temp_epochs=0 \
      optim.epochs="${epochs}" \
      optim.lr="${lr}" \
      optim.min_lr="${MIN_LR}" \
      optim.warmup_epochs=1 \
      optim.freeze_last_layer_epochs=0
}

validate_completed_phase() {
  local output_dir="$1"
  local expected_iteration="$2"
  local metrics="${output_dir}/training_metrics.jsonl"
  local teacher="${output_dir}/eval/final/teacher_checkpoint.pth"
  local last_iteration
  require_file "${metrics}"
  require_file "${teacher}"
  last_iteration="$(tail -n 1 "${metrics}" | "${PYTHON_BIN}" -c 'import json, sys; print(json.load(sys.stdin)["iteration"])')"
  if [[ "${last_iteration}" != "${expected_iteration}" ]]; then
    echo "phase validation failed: expected final iteration ${expected_iteration}, got ${last_iteration}" >&2
    exit 2
  fi
  echo "[validate] output=${output_dir} final_iteration=${last_iteration} teacher=${teacher}"
}

run_two_stage() {
  local a_lr="${A_LR:-${CENTER_A_LR}}"
  local a_steps="${A_STEPS:-${PHASE_A_TRAJECTORY_STEPS}}"
  local a_schedule_steps="${A_SCHEDULE_STEPS:-${a_steps}}"
  local b_lr="${B_LR:-${CENTER_B_LR}}"
  local b_steps="${B_STEPS:-${PHASE_B_TRAJECTORY_STEPS}}"
  local a_epochs b_epochs experiment_tag experiment_root a_output b_output status_file
  a_epochs="$(epochs_for_steps "${a_schedule_steps}")"
  b_epochs="$(epochs_for_steps "${b_steps}")"
  experiment_tag="${EXPERIMENT_TAG:-${VIEW_POLICY_TAG}_${BODY_POLICY_TAG}_g256l112_lr${a_lr}_minlr${MIN_LR}_wu5_s${a_steps}_bs${A_BATCH_PER_GPU}__g512l112_lr${b_lr}_minlr${MIN_LR}_wu1_s${b_steps}_bs64}"
  experiment_root="${SEARCH_ROOT}/two_stage/${experiment_tag}"
  a_output="${experiment_root}/phase_a"
  b_output="${experiment_root}/phase_b"
  status_file="${experiment_root}/orchestrator.status"
  ORCHESTRATOR_STATUS_FILE="${status_file}"

  if [[ -e "${experiment_root}" ]]; then
    echo "refusing to reuse two-stage experiment root: ${experiment_root}" >&2
    exit 2
  fi
  mkdir -p "${experiment_root}"
  printf 'running phase_a\n' > "${status_file}"
  trap 'rc=$?; if (( rc != 0 )); then printf "failed rc=%s\n" "${rc}" > "${ORCHESTRATOR_STATUS_FILE}"; fi' EXIT

  echo "[two-stage] experiment=${experiment_tag}"
  echo "[two-stage] phase-a g=256 l=112 lr=${a_lr} min_lr=${MIN_LR} steps=${a_steps} schedule_steps=${a_schedule_steps} epochs=${a_epochs} bs=${A_BATCH_PER_GPU} ${BODY_POLICY_TAG}"
  run_phase_a "${a_lr}" "${a_steps}" "${experiment_tag}-phase-a" "${a_output}" "${a_schedule_steps}"
  validate_completed_phase "${a_output}" "$((a_steps - 1))"

  printf 'running phase_b\n' > "${status_file}"
  echo "[two-stage] phase-b g=512 l=112 lr=${b_lr} min_lr=${MIN_LR} steps=${b_steps} epochs=${b_epochs} bs=64 source_step=${a_steps} ${BODY_POLICY_TAG}"
  run_phase_b \
    "${a_output}/eval/final/teacher_checkpoint.pth" \
    "${a_steps}" \
    "${b_lr}" \
    "${b_steps}" \
    "${experiment_tag}-phase-b" \
    "${b_output}"
  validate_completed_phase "${b_output}" "$((a_steps + b_steps - 1))"

  printf 'complete final_iteration=%s\n' "$((a_steps + b_steps - 1))" > "${status_file}"
  trap - EXIT
  echo "[two-stage] complete experiment=${experiment_tag}"
}

print_plan() {
  cat <<EOF
Organct-DINOv3 Stage 1 search root: ${SEARCH_ROOT}

Efficient fixed-schedule trajectory search:
  Phase A: one NEW 125,000-step trajectory (100 x 1,250), initialized from the
           official DINOv3 backbone, global/local 256/112, global batch 512, peak LR 5e-5
           primary EMA comparison at 75k, 100k, and 125k; if the curve is too
           close, refine for free with the already-saved 87.5k and 112.5k teachers
  Phase B: from the selected Phase A teacher, one 15,000-step trajectory
           (12 x 1,250), global/local 512/112, peak LR 1e-5
           evaluate EMA teachers at 5k, 10k, and 15k

Fixed CT signal policy:
  slice: HU > ${BODY_THRESHOLD_HU}, non-air fraction >= ${MIN_SLICE_BODY_FRACTION}
         one plane + one slice RNG fast path; exhaustive fallback only if invalid
  crop:  HU > ${BODY_THRESHOLD_HU}, non-air fraction >= ${MIN_CROP_BODY_FRACTION}, 8 attempts
  fallback: retain the highest-signal native RRC candidate; never emit all-padding

The nominal paper center remains the 100k + 10k checkpoint pair. Its LR values
come from the 125k and 15k trajectory schedules; no checkpoint is reverse-resumed.
All legacy outputs/organct_stage1* teachers are excluded because they were
trained with the previous crop sampler. They remain pilot evidence only.

One-axis neighborhoods (never Cartesian by default):
  Phase A LR:    ${PHASE_A_LR_AXIS[*]}
  Phase A steps: ${PHASE_A_STEP_AXIS[*]}
  Optional refinement steps: ${PHASE_A_REFINEMENT_STEPS[*]}
  Phase B LR:    ${PHASE_B_LR_AXIS[*]}
  Phase B steps: ${PHASE_B_STEP_AXIS[*]}

Commands:
  $0 phase-a
  SOURCE_TEACHER=/path/selected_teacher_checkpoint.pth B_OFFSET=100000 $0 phase-b
  $0 two-stage
  A_LR=2e-5 A_STEPS=125000 A_TAG=a_lr_low $0 phase-a

Selection rule:
  Choose the strongest baseline by mean CT-RATE downstream performance.
  Use at least three downstream-head seeds per candidate, then lock the recipe.
  External datasets are evaluated only after baseline selection.
EOF
}

require_file "${LAUNCHER}"
require_file "${CONFIG_A}"
require_file "${CONFIG_B}"
require_file "${PYTHON_BIN}"
mkdir -p "${SEARCH_ROOT}"

case "${ACTION}" in
  plan)
    print_plan
    ;;
  phase-a)
    a_lr="${A_LR:-${CENTER_A_LR}}"
    a_steps="${A_STEPS:-${PHASE_A_TRAJECTORY_STEPS}}"
    a_schedule_steps="${A_SCHEDULE_STEPS:-${a_steps}}"
    run_phase_a \
      "${a_lr}" \
      "${a_steps}" \
      "${A_TAG:-g256_l112_${BODY_POLICY_TAG}_lr${a_lr}_minlr${MIN_LR}_sched${a_schedule_steps}_stop${a_steps}_bs${A_BATCH_PER_GPU}}" \
      "" \
      "${a_schedule_steps}"
    ;;
  phase-b)
    if [[ -z "${SOURCE_TEACHER:-}" || -z "${B_OFFSET:-}" ]]; then
      echo "phase-b requires SOURCE_TEACHER and its completed-step B_OFFSET" >&2
      exit 2
    fi
    source_teacher="${SOURCE_TEACHER}"
    b_offset="${B_OFFSET}"
    b_lr="${B_LR:-${CENTER_B_LR}}"
    b_steps="${B_STEPS:-${PHASE_B_TRAJECTORY_STEPS}}"
    run_phase_b \
      "${source_teacher}" \
      "${b_offset}" \
      "${b_lr}" \
      "${b_steps}" \
      "${B_TAG:-from${b_offset}_lr${b_lr}_steps${b_steps}}"
    ;;
  two-stage)
    run_two_stage
    ;;
  *)
    echo "usage: $0 {plan|phase-a|phase-b|two-stage}" >&2
    exit 2
    ;;
esac
