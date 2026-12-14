#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ -z "${PY:-}" ]]; then
  PY=python
  if [[ -x /data1/venv_cu128/bin/python ]]; then
    PY=/data1/venv_cu128/bin/python
  fi
fi
cmd=("$PY" -B -X utf8 "$root/screen_dami_pathways.py")
if [[ "${1:-}" == "--help" || "${1:-}" == "--dry-run" ]]; then
  exec "${cmd[@]}" "$@"
fi
if [[ -n "${INPUT_PLAN:-}" && -z "${DATA:-}" ]]; then
  inputs=(--input-plan "$INPUT_PLAN")
elif [[ -n "${DATA:-}" && -z "${INPUT_PLAN:-}" ]]; then
  inputs=(--manifest "$DATA/manifest.csv" --survival-reference "$DATA/survival_reference.csv"
          --genes "$DATA/genes.txt" --pathways "$DATA/pathways.gmt")
else
  echo "Set exactly one of INPUT_PLAN or DATA for BLCA fold 0." >&2
  exit 2
fi
: "${OUT:?Set OUT to a new screen directory or reuse it with --resume}"
exec "${cmd[@]}" "${inputs[@]}" --out "$OUT" --device "${DEVICE:-cuda:0}" "$@"
