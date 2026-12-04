#!/usr/bin/env bash
# Keep exactly one arm-2 fold per GPU busy.
#
# The arm-2 five-fold queue is embarrassingly parallel across folds: each fold
# builds its own plan, trains its own stage-0 per variant and owns its own
# output directory, and the plan does not record the device.  Two processes can
# therefore run at the same time, one per GPU, without sharing any state.
#
# This scheduler runs fold pairs.  A pair starts on both GPUs, waits for both to
# finish, then starts the next pair.  A fold whose directory already exists is
# skipped, so an interrupted queue can be restarted with the same command.
#
# The deterministic environment is exported here so every process sees the same
# hash seed and the same cuBLAS workspace configuration.
set -uo pipefail

cd /data1/MDeCUR-Surv-ldt-1-arm2fixed
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

ROOT=/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD
LOGDIR=/data1/decur_runs/arm2_logs
mkdir -p "$LOGDIR"

# Folds already owned by another live process are not started again.
claimed_folds="${1:-3 4}"

run_pair() {
  local f_a=$1 f_b=$2
  local pids=()
  for spec in "$f_a:0" "$f_b:1"; do
    local fold=${spec%%:*} dev=${spec##*:}
    local out="$ROOT/blca_fold${fold}"
    if [[ -e "$out" ]]; then
      echo "[scheduler] fold$fold already has $out, skipping"
      continue
    fi
    if pgrep -f "run_multicancer_fivefold_arm2.sh blca ${fold} " > /dev/null; then
      echo "[scheduler] fold$fold is already running, skipping"
      continue
    fi
    echo "[scheduler] starting fold$fold on cuda:$dev"
    DEVICE="cuda:$dev" bash scripts/run_multicancer_fivefold_arm2.sh blca "$fold" "$ROOT" \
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

# Each pair is one GPU each.  The pairs run one after another so that at most
# two training processes share the machine at any time.
if [[ " $claimed_folds " == *" 3 "* || " $claimed_folds " == *" 4 "* ]]; then
  run_pair 3 4 || true
fi
echo "[scheduler] done"
