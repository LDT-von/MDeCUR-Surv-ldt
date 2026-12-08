#!/usr/bin/env bash
# Run the NLL-only continuation control (routed_ru_nll) for one fold of the
# multi-cancer five-fold protocol.
#
# The control answers a single question: does the eight auxiliary loss
# constraint cause the degradation that the second arm shows in the 35 epoch
# continuation, or does the continuation degrade on its own?
#
# The control is matched to the second arm in everything that the protocol
# fixes: the same plan, the same stage-0 checkpoint, the same R/U initial
# weights, the same patch sampling, the same batch schedule and the same
# number of optimizer steps.  The only difference is the training branch:
# routed_ru_aux adds the eight auxiliary losses to the patientwise NLL, and
# routed_ru_nll uses the patientwise NLL alone.
#
# Because the two arms start from the same stage-0, the comparison isolates
# the objective and not the initialization, the cohort, the bin edges or the
# schedule.  A paired comparison at the final epoch of each arm is the
# comparison this script is meant to enable.
#
# The plan and the stage-0 checkpoint are reused in place.  Nothing is
# regenerated, so the inputs are provably the ones the main run consumed, and
# the runner's own checks on the plan SHA256, the stage-0 SHA256 and the
# checkpoint contract all apply unchanged.
#
# Usage:
#   bash scripts/run_multicancer_fivefold_arm2_nll.sh <cancer> <fold> [output_root]
#
# Environment overrides:
#   PY       interpreter                       (default /data1/venv_cu128/bin/python)
#   DEVICE   CUDA device                      (default cuda:0)
#
# The device must be the one the stage-0 checkpoint records.  The checkpoint
# contract carries the runtime of the stage-0 run, and the runner refuses a
# continuation whose runtime differs from it, so the fold that was trained on
# cuda:0 has to continue on cuda:0.
set -euo pipefail

if (( $# < 2 )); then
  echo "Usage: bash $0 <cancer> <fold> [output_root]" >&2
  exit 2
fi
cancer=$1
fold=$2
PY=${PY:-/data1/venv_cu128/bin/python}
DEVICE=${DEVICE:-cuda:0}
ROOT=${3:-/data1/decur_runs/MULTICANCER_ARM2_RU_AUX_FIVEFOLD}

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

run="$ROOT/${cancer}_fold${fold}"
[[ -d "$run" ]] || { echo "Missing fold run directory: $run" >&2; exit 2; }

plan="$run/plan_adaptive.json"
stage0="$run/stage0_adaptive/checkpoint.pt"
for f in "$plan" "$stage0"; do
  [[ -r "$f" ]] || { echo "Missing input: $f" >&2; exit 2; }
done

plan_sha=$(sha256sum "$plan" | cut -d ' ' -f 1)
stage0_sha=$(sha256sum "$stage0" | cut -d ' ' -f 1)

out="$run/routed_ru_nll"
if [[ -e "$out" ]]; then
  echo "Refusing an existing run directory: $out" >&2
  exit 2
fi

echo "[$cancer fold$fold] NLL-only continuation control (device $DEVICE)"
"$PY" -u comparison_fold0.py run \
  --plan "$plan" --plan-sha256 "$plan_sha" --device "$DEVICE" \
  --model routed_ru_nll \
  --stage0 "$stage0" --stage0-sha256 "$stage0_sha" \
  --out "$out" > "$run/routed_ru_nll.log" 2>&1

echo "[$cancer fold$fold] DONE  plan SHA256: $plan_sha  stage-0 SHA256: $stage0_sha"
