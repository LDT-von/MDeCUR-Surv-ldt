#!/usr/bin/env bash
# Run the second arm (routed_ru_aux: R/U encoder + the eight stage-0 auxiliary
# losses) for one cancer and one fold of the multi-cancer five-fold protocol.
#
# The arm numbering follows results/all_arms_curves_20261203, where arm 2 is
# "routed_ru_aux".  The other numbering in
# ARMS4_14_DEPENDENCY_FACTS_20261203.md calls routed_s_nll the second arm; this
# script runs routed_ru_aux and says so in its output, so the two conventions
# are never mixed.
#
# Two variants of that arm are run, and each one gets its own plan and its own
# stage-0:
#
#   adaptive  routed_ru_aux
#             the common/private partition weights and the donor gate choose
#             the split per patient
#   fixed     routed_ru_aux_fixed_decomposition
#             the first local_common coordinates are common and the rest are
#             private, for every patient and every view, and the routing never
#             consults the donor RNA bank
#
# The two variants differ in the architecture, so they cannot share a stage-0
# checkpoint: the checkpoint records the model configuration and the run
# refuses to start when the configuration does not match.  The two variants do
# share everything else: the cohort, the fold split, the train-fitted bin
# edges, the donor reservation, the batch schedule, the patch sampling, the
# optimizer and the evaluation code.  The difference between the two numbers
# is therefore the decomposition policy alone.
#
# The epoch budget travels with the plan.  The runner refuses to override it,
# so the plan is always regenerated here and the budget is locked in it.
#
# The reference run is the legacy parity training that supplies the model
# configuration, the train-fitted bin edges and the cohort input fingerprint.
# It is NOT an arm and NOT a checkpoint this arm consumes.  It is reused when
# it is already complete, so a restarted queue does not repeat 30 epochs.
#
# Usage:
#   bash scripts/run_multicancer_fivefold_arm2.sh <cancer> <fold> [output_root]
#
# Environment overrides:
#   PY       interpreter                       (default /data1/venv_cu128/bin/python)
#   INPUTS   input root with the fold inputs  (default /data1/decur_runs/MULTICANCER_5FOLD_INPUTS)
#   DEVICE   CUDA device                      (default cuda:0)
#   GMT      pathway GMT                       (default the BLCA reference copy)
#   EPOCHS   supervised epoch budget          (default 35)
#   VARIANTS space separated variant names    (default "adaptive fixed")
#   REFERENCE_ROOT  root holding the reusable reference runs
#                                                  (default /data1/decur_runs/MULTICANCER_5FOLD_RUNS)
#   SKIP_REFERENCE  reuse an existing reference run instead of retraining it
set -euo pipefail

if (( $# < 2 )); then
  echo "Usage: bash $0 <cancer> <fold> [output_root]" >&2
  exit 2
fi
cancer=$1
fold=$2
PY=${PY:-/data1/venv_cu128/bin/python}
INPUTS=${INPUTS:-/data1/decur_runs/MULTICANCER_5FOLD_INPUTS}
DEVICE=${DEVICE:-cuda:0}
GMT=${GMT:-/data1/decur_runs/PARITY_DCT_FOLD0/combine_signatures.gmt}
EPOCHS=${EPOCHS:-35}
VARIANTS=${VARIANTS:-"adaptive fixed"}
REFERENCE_ROOT=${REFERENCE_ROOT:-/data1/decur_runs/MULTICANCER_5FOLD_RUNS}
ROOT=${3:-/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD}

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# The variant list is validated element by element.  The historical runner
# required both variants to be present at once, which forced the fixed
# decomposition ablation to run whenever the main method ran.  The main
# method is routed_ru_aux, so a queue that asks only for "adaptive" must be
# able to run without the ablation.
for variant in $VARIANTS; do
  case "$variant" in
    adaptive|fixed) ;;
    *) echo "Unknown variant: $variant" >&2; exit 2 ;;
  esac
done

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

# The pathway GMT is copied next to the fold so the run directory records the
# exact pathway set that produced it.
cp -- "$GMT" "$out/combine_signatures.gmt"

# The reference run is reused when it already completed.  The reference is
# complete when its report carries the full 30 epoch history and the
# checkpoint the plan needs for the input fingerprint.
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
elif [[ "${SKIP_REFERENCE:-0}" == "1" ]]; then
  echo "[$cancer fold$fold] reference run is incomplete and SKIP_REFERENCE=1" >&2
  exit 2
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
    --split-name "5fold/${cancer}/fold_${fold}" \
    --device "$DEVICE" > "$out/reference.log" 2>&1
  reference="$out/reference"
fi

# Every variant gets its own plan and its own stage-0.  The plan records the
# decomposition policy, and the runner refuses to start when the arm name and
# the plan disagree, so a variant can never be trained under the other one's
# name.
run_variant() {
  local variant=$1 arm=$2
  echo "[$cancer fold$fold] plan ($variant)"
  # The plan is always regenerated.  It records the source hash of the code
  # that will run, and the run refuses to start when the current source no
  # longer matches the plan, so a plan left over from an earlier revision
  # must not be reused.  The generator refuses to overwrite an existing file,
  # so the new plan is written beside it and then moved into place.
  "$PY" comparison_fold0.py plan \
    --routed-validation-curves \
    --epochs "$EPOCHS" \
    --decomposition "$variant" \
    --manifest "$src/manifest.csv" \
    --survival-reference "$src/survival_reference.csv" \
    --reference-run "$reference" \
    --out "$out/plan_${variant}.json.new" > /dev/null
  mv "$out/plan_${variant}.json.new" "$out/plan_${variant}.json"
  local plan_sha
  plan_sha=$(sha256sum "$out/plan_${variant}.json" | cut -d ' ' -f 1)
  local common=(--plan "$out/plan_${variant}.json" --plan-sha256 "$plan_sha" --device "$DEVICE")

  echo "[$cancer fold$fold] stage-0 ($variant)"
  "$PY" -u comparison_fold0.py run "${common[@]}" --model routed_stage0 \
    --out "$out/stage0_${variant}" > "$out/stage0_${variant}.log" 2>&1
  local stage0="$out/stage0_${variant}/checkpoint.pt"
  local stage0_sha
  stage0_sha=$(sha256sum "$stage0" | cut -d ' ' -f 1)

  echo "[$cancer fold$fold] $arm"
  "$PY" -u comparison_fold0.py run "${common[@]}" --model "$arm" \
    --stage0 "$stage0" --stage0-sha256 "$stage0_sha" \
    --out "$out/$arm" > "$out/$arm.log" 2>&1
  printf '%s plan SHA256: %s\n%s stage-0 SHA256: %s\n' "$variant" "$plan_sha" "$variant" "$stage0_sha"
}

for variant in $VARIANTS; do
  case "$variant" in
    adaptive) run_variant adaptive routed_ru_aux ;;
    fixed) run_variant fixed routed_ru_aux_fixed_decomposition ;;
    *) echo "Unknown variant: $variant" >&2; exit 2 ;;
  esac
done

echo "[$cancer fold$fold] summary"
# The general comparison summary refuses a single arm, because it compares the
# arms against each other and expects the full five arm set.  This queue runs
# only the second arm and its fixed decomposition variant, so the fold
# summary is built from those arms' own reports.
"$PY" scripts/summarize_multicancer_arm2.py \
  --root "$ROOT" --out "$ROOT/summary.csv" > /dev/null
printf 'Summary: %s/summary.csv\n' "$ROOT"
echo "[$cancer fold$fold] DONE"
