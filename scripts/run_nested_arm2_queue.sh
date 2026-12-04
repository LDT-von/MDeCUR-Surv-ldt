#!/usr/bin/env bash
# Keep exactly one nested fold per GPU busy.
#
# The nested outer-test evaluation is embarrassingly parallel across folds:
# each fold builds its own plan, trains its own stage-0 and owns its own
# output directory, and the plan does not record the device.  Two folds can
# therefore run at the same time, one per GPU, without sharing any state.
#
# A pair starts on both GPUs, waits for both to finish, then starts the next
# pair.
#
# The queue is restartable.  A fold that already produced its selection
# record is finished and is never trained again.  A fold that died part way
# through left a partial output directory; the partial directory is moved
# aside and the fold is retried, because a partial directory is never a
# result.  Every fold gets three attempts, and a fold that is still unfinished
# after the last attempt is reported rather than silently dropped.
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
# The number of attempts per fold.
attempts=${ATTEMPTS:-3}

# Move a partial output directory aside, so that a retry starts from a clean
# directory.  A finished fold is never touched.
clear_partial() {
  local fold=$1
  local out="$OUT_ROOT/blca_fold${fold}"
  if [[ -f "$out/run/selection.json" ]]; then
    return 0
  fi
  if [[ -e "$out" ]]; then
    local archive="$OUT_ROOT/blca_fold${fold}_INTERRUPTED_$(date +%Y%m%d_%H%M%S)_$$"
    echo "[scheduler] fold$fold left a partial directory, moving it to $archive"
    mv "$out" "$archive"
  fi
}

# Train one fold on one device.  Returns non-zero when the fold did not
# finish.
attempt_fold() {
  local fold=$1 dev=$2
  local out="$OUT_ROOT/blca_fold${fold}"
  if [[ -f "$out/run/selection.json" ]]; then
    echo "[scheduler] fold$fold already produced its selection, skipping"
    return 0
  fi
  clear_partial "$fold"
  echo "[scheduler] starting fold$fold on cuda:$dev"
  DEVICE="cuda:$dev" OUT_ROOT="$OUT_ROOT" \
    bash scripts/run_nested_arm2_fold.sh "$fold" "$OUT_ROOT" \
    > "$LOGDIR/fold${fold}.log" 2>&1
}

finished() {
  [[ -f "$OUT_ROOT/blca_fold$1/run/selection.json" ]]
}

# The folds of one pair, each with its device.
pair_specs() {
  local a=$1 b=$2
  [[ -n "$a" ]] && echo "$a:0"
  [[ -n "$b" ]] && echo "$b:1"
}

read -r -a fold_array <<< "$folds"
index=0
while (( index < ${#fold_array[@]} )); do
  a=${fold_array[index]}
  b=${fold_array[index+1]:-}
  for (( attempt=1; attempt<=attempts; attempt++ )); do
    pids=()
    specs=()
    while IFS=: read -r fold dev; do
      [[ -n "$fold" ]] || continue
      if finished "$fold"; then
        echo "[scheduler] fold$fold already finished, skipping"
        continue
      fi
      specs+=("$fold:$dev")
    done < <(pair_specs "$a" "$b")
    (( ${#specs[@]} == 0 )) && break
    for spec in "${specs[@]}"; do
      fold=${spec%%:*}; dev=${spec##*:}
      attempt_fold "$fold" "$dev" &
      pids+=($!)
    done
    rc=0
    for pid in "${pids[@]}"; do
      wait "$pid" || rc=1
    done
    echo "[scheduler] pair $a $b attempt $attempt finished with rc=$rc"
    all_done=1
    while IFS=: read -r fold dev; do
      [[ -n "$fold" ]] || continue
      finished "$fold" || all_done=0
    done < <(pair_specs "$a" "$b")
    [[ "$all_done" == "1" ]] && break
  done
  while IFS=: read -r fold dev; do
    [[ -n "$fold" ]] || continue
    finished "$fold" || echo "[scheduler] fold$fold is UNFINISHED after $attempts attempts"
  done < <(pair_specs "$a" "$b")
  index=$((index+2))
done
echo "[scheduler] done"
