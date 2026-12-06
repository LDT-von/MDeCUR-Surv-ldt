#!/usr/bin/env bash
# Queue driver for one GPU.
#
# The arm-2 five-fold queue is embarrassingly parallel across folds: each fold
# builds its own plan, trains its own stage-0 and owns its own output
# directory, and the plan does not record the device.  This scheduler keeps
# one fold per GPU busy and skips a fold whose output directory already
# exists, so an interrupted queue can be restarted with the same command.
#
# Usage:
#   bash scripts/run_multicancer_arm2_parallel.sh [--workers N] [--dry-run]
#
# Environment overrides:
#   CANCERS  space separated cancer list  (default "kirc luad hnsc skcm")
#   FOLDS    space separated fold list    (default "0 1 2 3 4")
#   ROOT     run output root               (default /data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD)
#   DEVICE   CUDA device                   (default cuda:0)
#   PY       interpreter                   (default /data1/venv_cu128/bin/python)
set -uo pipefail

cd /data1/decur_runs/worktree_arm2_3530594
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

CANCERS=${CANCERS:-"kirc luad hnsc skcm"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
ROOT=${ROOT:-/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD}
DEVICE=${DEVICE:-cuda:0}
PY=${PY:-/data1/venv_cu128/bin/python}
LOGDIR=/data1/decur_runs/arm2_logs
QUEUE=${QUEUE:-/data1/decur_runs/arm2_remaining_queue.log}
WORKERS=1
DRY_RUN=0

while (( $# )); do
  case "$1" in
    --workers) WORKERS=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done
(( WORKERS >= 1 )) || { echo 'workers must be at least 1' >&2; exit 2; }

mkdir -p "$LOGDIR" "$ROOT"

tasks=()
for cancer in $CANCERS; do
  for fold in $FOLDS; do
    tasks+=("$cancer $fold")
  done
done

if (( DRY_RUN )); then
  for task in "${tasks[@]}"; do echo "would run: $task"; done
  exit 0
fi

printf '=== queue start %s workers=%s device=%s ===\n' "$(date -Is)" "$WORKERS" "$DEVICE" >> "$QUEUE"

run_fold() {
  local cancer=$1 fold=$2
  local out="$ROOT/${cancer}_fold${fold}"
  if [[ -d "$out" ]]; then
    printf '[skip] %s fold%s already has an output directory\n' "$cancer" "$fold" >> "$QUEUE"
    return 0
  fi
  printf '[start] %s fold%s %s\n' "$cancer" "$fold" "$(date -Is)" >> "$QUEUE"
  DEVICE="$DEVICE" EPOCHS="${EPOCHS:-35}" VARIANTS="${VARIANTS:-adaptive}" \
    bash scripts/run_multicancer_fivefold_arm2.sh "$cancer" "$fold" "$ROOT" \
    > "$LOGDIR/${cancer}_fold${fold}.log" 2>&1
  local status=$?
  if (( status == 0 )); then
    printf '[done]  %s fold%s %s\n' "$cancer" "$fold" "$(date -Is)" >> "$QUEUE"
  else
    printf '[FAIL]  %s fold%s status=%s %s\n' "$cancer" "$fold" "$status" "$(date -Is)" >> "$QUEUE"
  fi
  return $status
}

running=0
for task in "${tasks[@]}"; do
  read -r cancer fold <<< "$task"
  run_fold "$cancer" "$fold" &
  running=$((running+1))
  if (( running >= WORKERS )); then
    wait -n 2>/dev/null || wait
    running=$((running-1))
  fi
done
wait

failed=()
for cancer in $CANCERS; do
  for fold in $FOLDS; do
    [[ -f "$ROOT/${cancer}_fold${fold}/summary.json" ]] || failed+=("$cancer fold$fold")
  done
done
if (( ${#failed[@]} )); then
  printf '[queue] incomplete folds: %s\n' "${failed[*]}" >> "$QUEUE"
  printf 'queue finished with %d incomplete fold(s): %s\n' "${#failed[@]}" "${failed[*]}"
  exit 1
fi
printf '=== queue finished %s ===\n' "$(date -Is)" >> "$QUEUE"
printf 'queue finished: all %d folds complete under %s\n' "${#tasks[@]}" "$ROOT"
