#!/usr/bin/env bash
# Run the second arm (routed_ru_aux) for one UNI2-h cancer and one fold.
#
# The UNI2-h cohort uses a different pathology encoder, so it has its own
# input root, its own fold membership and its own plans.  Everything else
# matches the UNI v1 protocol exactly: the same stage-0 warmup, the same 35
# supervised continuation epochs, the same eight auxiliary losses, the same
# seed, the same donor reservation and the same evaluation code.
#
# The script is the UNI v1 arm-2 runner with three differences: the input
# root, the reference root and the split name all carry the UNI2-h marker.
#
# Usage:
#   bash scripts/run_uni2h_arm2.sh <cancer> <fold> [output_root]
#
# Environment overrides:
#   PY       interpreter                       (default /data1/venv_cu128/bin/python)
#   INPUTS   input root with the fold inputs  (default /data1/decur_runs/UNI2H_5FOLD_INPUTS)
#   DEVICE   CUDA device                      (default cuda:0)
#   GMT      pathway GMT                       (default the BLCA reference copy)
#   EPOCHS   supervised epoch budget          (default 35)
#   REFERENCE_ROOT  root holding the reusable reference runs
#                                                  (default /data1/decur_runs/UNI2H_5FOLD_RUNS)
set -euo pipefail

if (( $# < 2 )); then
  echo "Usage: bash $0 <cancer> <fold> [output_root]" >&2
  exit 2
fi
cancer=$1
fold=$2
PY=${PY:-/data1/venv_cu128/bin/python}
INPUTS=${INPUTS:-/data1/decur_runs/UNI2H_5FOLD_INPUTS}
DEVICE=${DEVICE:-cuda:0}
GMT=${GMT:-/data1/decur_runs/PARITY_DCT_FOLD0/combine_signatures.gmt}
EPOCHS=${EPOCHS:-35}
REFERENCE_ROOT=${REFERENCE_ROOT:-/data1/decur_runs/UNI2H_5FOLD_RUNS}
ROOT=${3:-/data1/decur_runs/UNI2H_ARM2_RU_AUX_FIVEFOLD}

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

src="$INPUTS/${cancer}_fold${fold}"
[[ -d "$src" ]] || { echo "Missing fold inputs: $src" >&2; exit 2; }
for f in manifest.csv survival_reference.csv genes.txt; do
  [[ -r "$src/$f" ]] || { echo "Missing input: $src/$f" >&2; exit 2; }
done
[[ -r "$GMT" ]] || { echo "Missing pathway GMT: $GMT" >&2; exit 2; }

out="$ROOT/${cancer}_fold${fold}"
if [[ -e "$out" ]]; then
  echo "Refusing an existing run directory: $out" >&2
  exit 2
fi
mkdir -p "$out"
cp -- "$GMT" "$out/combine_signatures.gmt"

# The reference run supplies the model configuration, the train-fitted bin
# edges and the cohort input fingerprint for the plan.  It is reused when it
# already completed, so a restarted queue does not repeat the 30 epochs.
reference="$REFERENCE_ROOT/${cancer}_fold${fold}/reference"
if [[ ! -d "$reference" ]]; then
  reference="$out/reference"
fi
if "$PY" - "$reference" <<'PYCHECK'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
report = run / 'report.json'
if not report.is_file() or not (run / 'checkpoint.pt').is_file():
    raise SystemExit(1)
try:
    data = json.loads(report.read_text(encoding='utf-8'))
except (OSError, json.JSONDecodeError):
    raise SystemExit(1)
history = data.get('history')
if not isinstance(history, list) or len(history) != 30:
    raise SystemExit(1)
raise SystemExit(0)
PYCHECK
then
  echo "[$cancer fold$fold] reference run already complete, reusing it"
else
  echo "[$cancer fold$fold] reference run"
  "$PY" train_pathway_parity.py \
    --manifest "$src/manifest.csv" \
    --survival-reference "$src/survival_reference.csv" \
    --genes "$src/genes.txt" \
    --pathways "$out/combine_signatures.gmt" \
    --out "$out/reference" \
    --num-patches 4096 --n-bins 4 --alpha-surv 0.5 --epochs 30 \
    --patient-batch-size 8 --patch-chunk-size 4096 --disable-auxiliary \
    --legacy-architecture \
    --rna-scale-policy none --lr 0.0005 --weight-decay 0.0005 --seed 3 \
    --endpoint DSS --time-unit months \
    --split-name "5fold_uni2h/${cancer}/fold_${fold}" \
    --device "$DEVICE" > "$out/reference.log" 2>&1
  reference="$out/reference"
fi

echo "[$cancer fold$fold] plan"
"$PY" comparison_fold0.py plan \
  --routed-validation-curves \
  --epochs "$EPOCHS" \
  --decomposition adaptive \
  --manifest "$src/manifest.csv" \
  --survival-reference "$src/survival_reference.csv" \
  --reference-run "$reference" \
  --out "$out/plan_adaptive.json.new" > /dev/null
mv "$out/plan_adaptive.json.new" "$out/plan_adaptive.json"
plan_sha=$(sha256sum "$out/plan_adaptive.json" | cut -d ' ' -f 1)
common=(--plan "$out/plan_adaptive.json" --plan-sha256 "$plan_sha" --device "$DEVICE")

echo "[$cancer fold$fold] stage-0"
"$PY" -u comparison_fold0.py run "${common[@]}" --model routed_stage0 \
  --out "$out/stage0_adaptive" > "$out/stage0_adaptive.log" 2>&1
stage0="$out/stage0_adaptive/checkpoint.pt"
stage0_sha=$(sha256sum "$stage0" | cut -d ' ' -f 1)

echo "[$cancer fold$fold] routed_ru_aux"
"$PY" -u comparison_fold0.py run "${common[@]}" --model routed_ru_aux \
  --stage0 "$stage0" --stage0-sha256 "$stage0_sha" \
  --out "$out/routed_ru_aux" > "$out/routed_ru_aux.log" 2>&1

printf 'plan SHA256: %s\nstage-0 SHA256: %s\n' "$plan_sha" "$stage0_sha"
echo "[$cancer fold$fold] DONE"
