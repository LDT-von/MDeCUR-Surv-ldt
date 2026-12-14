#!/usr/bin/env bash
# Run from the exported code directory. No checkout, download or weight update.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"
work="${DAMI_WORK:-$(dirname "$here")}"
mkdir -p "$work"
work="$(cd "$work" && pwd)"
out="$work/results"
plots="$work/figures"
export DAMI_BASE="${DAMI_BASE:-/data1/Screen_DAMI_3add857}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="${PY:-/data1/venv_cu128/bin/python}"
screen="${DAMI_SCREEN:-/data1/decur_runs/BLCA_screen_20261214_122610}"
data="${DAMI_INPUTS:-/data1/decur_runs/BLCA_fold0_screen_inputs_3add857}"
device="${DEVICE:-cuda:0}"
for item in "$out" "$plots" "$work/diagnostic_report.md"; do
  if [[ -e "$item" && ( ! -d "$item" || -n "$(ls -A "$item" 2>/dev/null)" ) ]]; then
    echo "Existing outputs found. Use a fresh DAMI_WORK directory." >&2
    exit 2
  fi
done
if [[ "$(git -C "$DAMI_BASE" rev-parse HEAD)" != 3add857a3a6dc04fdd214859a8ab36be806243cc ]]; then
  echo "Expected the original frozen 3add857 checkout at DAMI_BASE" >&2
  exit 2
fi
"$py" -B -c 'import torch, numpy, matplotlib, sksurv, sklearn'
args=(--base "$DAMI_BASE" --screen "$screen" --data "$data" --device "$device" --out "$out")
"$py" -B synthetic_controls.py --out "$out"
"$py" -B replay_diagnostics.py "${args[@]}"
"$py" -B attention_diagnostics.py "${args[@]}"
"$py" -B bootstrap_intervals.py --out "$out"
"$py" -B make_figures.py --results "$out" --out "$plots"
"$py" -B diagnostic_report.py --out "$out"
echo "Completed frozen replay. Report saved in $work/diagnostic_report.md"
