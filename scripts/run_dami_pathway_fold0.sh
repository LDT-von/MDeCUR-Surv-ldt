#!/usr/bin/env bash
# Launch from any directory. Input and output paths may be absolute or relative to the caller.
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
if [[ "${1:-}" == "--help" ]]; then
  exec "$PY" -B -X utf8 "$root/dami_pathway_fold0.py" --help
fi
if [[ -n "${DATA:-}" && -n "${INPUT_PLAN:-}" ]]; then
  echo "Choose either DATA or INPUT_PLAN." >&2
  exit 2
elif [[ -n "${INPUT_PLAN:-}" ]]; then
  inputs=(--input-plan "$INPUT_PLAN")
elif [[ -n "${DATA:-}" ]]; then
  inputs=(--manifest "$DATA/manifest.csv" --survival-reference "$DATA/survival_reference.csv"
          --genes "$DATA/genes.txt" --pathways "$DATA/pathways.gmt")
else
  echo "Set INPUT_PLAN to the existing BLCA fold 0 comparison plan, or DATA to its input directory." >&2
  exit 2
fi
: "${OUT:?Set OUT to a new directory outside the repository or reuse it with --resume or --verify}"
exec "$PY" -B -X utf8 "$root/dami_pathway_fold0.py" "${inputs[@]}" \
  --out "$OUT" --device "${DEVICE:-cuda:0}" "$@"
