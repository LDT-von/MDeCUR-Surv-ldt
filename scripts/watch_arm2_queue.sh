#!/usr/bin/env bash
# Watchdog for the remaining multi-cancer five-fold queue.
#
# The queue is resumable: a fold whose output directory exists is skipped and
# a fold whose summary.json is missing is reported.  The watchdog only reports
# progress and the state of the machine; it never starts a second queue while
# one is running, so the training cannot be duplicated.
set -uo pipefail

QUEUE=/data1/decur_runs/arm2_remaining_queue.log
OUT=/data1/decur_runs/arm2_remaining_queue.out
ROOT=/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD
INTERVAL=${INTERVAL:-600}

while true; do
  printf '\n===== watchdog %s =====\n' "$(date -Is)"
  if pgrep -f "run_remaining_arm2_queue.sh" > /dev/null; then
    echo "queue: running"
  else
    echo "queue: NOT running"
  fi
  printf 'active training processes:\n'
  pgrep -af "comparison_fold0.py run" | sed 's/--plan-sha256 [^ ]*/--plan-sha256 .../' | cut -c1-200
  printf 'fold directories: '
  ls -d "$ROOT"/*_fold* 2>/dev/null | wc -l
  printf 'completed folds (summary.json):\n'
  for d in "$ROOT"/*_fold*; do
    [[ -f "$d/summary.json" ]] && echo "  $(basename "$d")"
  done
  printf 'latest queue lines:\n'
  tail -8 "$QUEUE" 2>/dev/null
  printf 'gpu:\n'
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
  sleep "$INTERVAL"
done
