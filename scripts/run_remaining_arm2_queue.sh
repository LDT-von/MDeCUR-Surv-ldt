#!/usr/bin/env bash
# Scheduler for the remaining multi-cancer five-fold runs of the main method.
#
# The main method is routed_ru_aux (adaptive decomposition, "2 R/U + 8 aux"):
# a stage-0 warmup followed by 35 supervised continuation epochs.  The
# protocol is the one the archived BLCA five-fold run used, so the numbers
# are comparable with the BLCA rows already in the summary.
#
# The queue is resumable.  A fold whose output directory already exists is
# skipped, so an interrupted queue can be restarted with the same command.
#
# The queue keeps a fixed number of folds busy per GPU.  Each fold owns its
# own directory, its own plan and its own stage-0, and the plan does not
# record the device, so folds on the same device never share state.
#
# Usage:
#   bash scripts/run_remaining_arm2_queue.sh [--workers N] [--dry-run]
#
# Environment overrides:
#   CANCERS  space separated cancer list (default "kirc luad hnsc skcm")
#   FOLDS    space separated fold list   (default "0 1 2 3 4")
#   ROOT     run output root (default /data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD)
#   VARIANTS space separated variants    (default "adaptive")
#   EPOCHS   supervised epoch budget     (default 35)
set -uo pipefail

cd /data1/decur_runs/worktree_arm2_3530594
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

CANCERS=${CANCERS:-"kirc luad hnsc skcm"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
ROOT=${ROOT:-/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD}
# The historical runner matches the variant list by padded substring, so the
# list has to carry the trailing space it compares against.
VARIANTS=${VARIANTS:-"adaptive "}
EPOCHS=${EPOCHS:-35}
LOGDIR=/data1/decur_runs/arm2_logs
QUEUE=/data1/decur_runs/arm2_remaining_queue.log
WORKERS=2
DRY_RUN=0

while (( $# )); do
  case "$1" in
    --workers) WORKERS=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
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

printf '=== queue start %s workers=%s variants=%s epochs=%s ===\n' \
  "$(date -Is)" "$WORKERS" "$VARIANTS" "$EPOCHS" >> "$QUEUE"

run_fold() {
  local cancer=$1 fold=$2
  local out="$ROOT/${cancer}_fold${fold}"
  if [[ -d "$out" ]] && [[ -f "$out/summary.json" ]]; then
    printf '[skip] %s fold%s already complete\n' "$cancer" "$fold" >> "$QUEUE"
    return 0
  fi
  if [[ -d "$out" ]]; then
    printf '[FAIL] %s fold%s has an output directory without a summary; inspect it\n' \
      "$cancer" "$fold" >> "$QUEUE"
    return 1
  fi
  printf '[start] %s fold%s %s\n' "$cancer" "$fold" "$(date -Is)" >> "$QUEUE"
  # The device is assigned by the worker, so the fold does not record a
  # machine-specific choice in the plan.
  DEVICE="$DEVICE" EPOCHS="$EPOCHS" VARIANTS="$VARIANTS" \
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

# Worker N owns GPU N.  A worker takes the next pending fold, runs it to
# completion and then takes the next one, so a slow fold never blocks the
# other GPU.
worker() {
  local dev=$1
  local idx=$2
  local total=${#tasks[@]}
  local i
  for (( i = idx; i < total; i += WORKERS )); do
    read -r cancer fold <<< "${tasks[i]}"
    local out="$ROOT/${cancer}_fold${fold}"
    if [[ -d "$out" ]]; then
      printf '[skip] %s fold%s already has an output directory\n' "$cancer" "$fold" >> "$QUEUE"
      continue
    fi
    DEVICE="cuda:$dev" run_fold "$cancer" "$fold"
  done
}

for (( w = 0; w < WORKERS; w++ )); do
  worker "$w" "$w" &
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
