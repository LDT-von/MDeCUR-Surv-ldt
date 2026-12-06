#!/usr/bin/env bash
# Build the UNI2-h five-fold parity inputs for the selected cohorts.
#
# The UNI2-h cohort uses a different encoder, so it needs its own input
# root, its own folds and its own plans.  Nothing here is shared with the
# UNI v1 inputs except the clinical table, the RNA matrix and the pathway
# GMT, because those do not depend on the pathology encoder.
#
# The feature directory holds the converted torch tensors, one per slide.
# The split directory holds the UNI2-h splits, so a UNI2-h run never reuses a
# UNI v1 fold membership by accident.
#
# Usage: bash scripts/build_uni2h_fivefold_inputs.sh [output_root]
set -euo pipefail

PY=${PY:-/data1/venv_cu128/bin/python}
ROOT=${1:-/data1/decur_runs/UNI2H_5FOLD_INPUTS}
mkdir -p "$ROOT"
ROOT=$(realpath -e "$ROOT")
SPLITS=${SPLITS:-/data1/dataset_csv/splits/5fold_uni2h}
CLINICAL=${CLINICAL:-/data1/dataset_csv/clinical/all}
RNA=${RNA:-/data1/dataset_csv/raw_rna_data_inter}
FEATURES=${FEATURES:-/data1/decur_runs/UNI2H_FEATURES}
CANCERS=${CANCERS:-"blca brca coadread hnsc kirc luad lusc skcm stad ucec"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
ENDPOINT=${ENDPOINT:-dss}

for cancer in $CANCERS; do
  for fold in $FOLDS; do
    out="$ROOT/${cancer}_fold${fold}"
    if [[ -f "$out/metadata.json" ]]; then
      echo "[skip] $cancer fold$fold already built"
      continue
    fi
    echo "[build] $cancer fold$fold"
    "$PY" scripts/build_parity_manifest.py \
      --clinical "$CLINICAL/${cancer}.csv" \
      --split "$SPLITS/${cancer}/fold_${fold}.csv" \
      --rna "$RNA/${cancer}_rna_inter.csv" \
      --feature-dir "$FEATURES/${cancer}/pt_files" \
      --endpoint "$ENDPOINT" --out "$out" \
      --drop-patients-without-features
  done
done
echo "[done] inputs under $ROOT"
