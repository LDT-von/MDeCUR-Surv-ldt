#!/usr/bin/env bash
# Keep the nested fold queue alive.
#
# The queue itself is started with setsid, so it survives the recycling of the
# session that launched it.  This watchdog is a second line of defence: it
# checks every few minutes whether the queue is still running and, when it is
# not and some fold is still unfinished, it restarts the queue.  The queue
# itself skips the folds that already produced their selection record, so a
# restart never trains a fold twice.
set -uo pipefail

cd /data1/MDeCUR-Surv-ldt-1-arm2fixed
OUT_ROOT=${OUT_ROOT:-/data1/decur_runs/BLCA_NESTED_ARM2_RUNS}
LOGDIR=${LOGDIR:-/data1/decur_runs/blca_nested_arm2_logs}
WATCHDOG_LOG=${WATCHDOG_LOG:-/data1/decur_runs/blca_nested_arm2_watchdog.log}
folds=${FOLDS:-"0 1 2 3 4"}
interval=${INTERVAL:-300}

mkdir -p "$LOGDIR"

all_finished() {
  local fold
  for fold in $folds; do
    [[ -f "$OUT_ROOT/blca_fold${fold}/run/selection.json" ]] || return 1
  done
  return 0
}

while true; do
  if all_finished; then
    echo "[watchdog] every fold produced its selection record, exiting"
    exit 0
  fi
  if pgrep -f "run_nested_arm2_queue.sh" > /dev/null; then
    sleep "$interval"
    continue
  fi
  echo "[watchdog] the queue is not running, restarting it at $(date -Is)"
  setsid nohup env OUT_ROOT="$OUT_ROOT" LOGDIR="$LOGDIR" \
    bash scripts/run_nested_arm2_queue.sh "$folds" \
    >> /data1/decur_runs/blca_nested_arm2_logs_scheduler.log 2>&1 < /dev/null &
  disown
  sleep "$interval"
done
