#!/usr/bin/env bash
# Keep exactly one nested fold per GPU busy.
#
# The nested outer-test evaluation is embarrassingly parallel across folds:
# each fold builds its own plan, trains its own stage-0 and owns its own
# output directory, and the plan does not record the device.  Two folds can
# therefore run at the same time, one per GPU, without sharing any state.
#
# A pair starts on both GPUs, waits for both to finish, then starts the next
# pair.  A fold whose directory already exists is skipped, so an interrupted
# queue can be restarted with the same command.
#
# The deterministic environment is exported here so every process sees the same
# hash seed and the same cuBLAS workspace configuration.
set -uo pipefail

cd /data1/MDeCUR-Surv-ldt-1-arm2fixed
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

OUT_ROOT=${OUT_ROOT:-/data1/decur_runs/BLCA_NESTED_ARM2_RUNS}
LOGDIR=${LOGDIR:-/data1/decur_runs/blca_nested_arm2_logs}
mkdir -p "$LOGDIR"

# The folds to run.  The default is the whole five-fold schedule.
folds=${1:-"0 1 2 3 4"}

run_pair() {
  local f_a=$1 f_b=$2
  local pids=()
  for spec in "$f_a:0" "${f_b}:1"; do
    local fold=${spec%%:*} dev=${spec##*:}
    [[ -n "$fold" ]] || continue
    local out="$OUT_ROOT/blca_fold${fold}"
    if [[ -e "$out" ]]; then
      echo "[scheduler] fold$fold already has $out, skipping"
      continue
    fi
    if pgrep -f "run_nested_arm2_fold.sh ${fold} " > /dev/null; then
      echo "[scheduler] fold$fold is already running, skipping"
      continue
    fi
    echo "[scheduler] starting fold$fold on cuda:$dev"
    DEVICE="cuda:$dev" OUT_ROOT="$OUT_ROOT" \
      bash scripts/run_nested_arm2_fold.sh "$fold" "$OUT_ROOT" \
      > "$LOGDIR/fold${fold}.log" 2>&1 &
    pids+=($!)
  done
  if (( ${#pids[@]} == 0 )); then
    echo "[scheduler] nothing to run for pair $f_a $f_b"
    return 0
  fi
  local rc=0
  for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
  done
  echo "[scheduler] pair $f_a $f_b finished with rc=$rc"
  return $rc
}

# The pairs are read from the fold list, two folds per pair.  An odd last fold
# runs alone on one GPU.
read -r -a fold_array <<< "$folds"
index=0
while (( index < ${#fold_array[@]} )); do
  a=${fold_array[index]}
  b=${fold_array[index+1]:-}
  run_pair "$a" "$b" || true
  index=$((index+2))
done
echo "[scheduler] done"
