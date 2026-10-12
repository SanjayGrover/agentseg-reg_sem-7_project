#!/usr/bin/env bash
# Plan, preprocess, and train the boring, unmodified nnU-Net baseline.
# This number is what every later agentic modification gets compared against —
# resist tuning it by hand; the whole point is that nnU-Net self-configures.
#
# Usage: bash scripts/train_baseline.sh <dataset_id> <configuration> <fold>
#   e.g. bash scripts/train_baseline.sh 001 3d_fullres 0
set -euo pipefail

DATASET_ID="${1:?Usage: train_baseline.sh <dataset_id> <configuration> <fold>}"
CONFIGURATION="${2:?Usage: train_baseline.sh <dataset_id> <configuration> <fold>}"
FOLD="${3:?Usage: train_baseline.sh <dataset_id> <configuration> <fold>}"

if [ -z "${nnUNet_raw:-}" ]; then
  echo "nnUNet_raw is not set. Run: source scripts/setup_nnunet_env.sh" >&2
  exit 1
fi

# If this dataset has already been plan_and_preprocess'd (preprocessed dir
# exists) but has no splits_final.json yet, stop here rather than let nnU-Net
# silently generate its own random split on the next line. This matters for
# the LUMIERE route, where several case IDs can be the same patient at
# different visits — a random split can leak a patient across train/val and
# inflate validation Dice. See data/scripts/make_patient_grouped_splits.py.
# If you're training on plain BraTS (one scan per case, this doesn't apply),
# bypass with SKIP_SPLIT_CHECK=1.
for d in "${nnUNet_preprocessed}"/Dataset"${DATASET_ID}"_*; do
  if [ -d "$d" ] && [ ! -f "$d/splits_final.json" ] && [ -z "${SKIP_SPLIT_CHECK:-}" ]; then
    echo "WARNING: $d exists but has no splits_final.json yet." >&2
    echo "If this is the LUMIERE dataset, run scripts/prepare_lumiere_baseline.sh" >&2
    echo "(or data/scripts/make_patient_grouped_splits.py directly) FIRST — otherwise" >&2
    echo "nnU-Net will generate a random split that can leak a patient's visits across" >&2
    echo "train/val and inflate your validation Dice." >&2
    echo "If you're training on single-scan-per-case BraTS instead, this doesn't apply" >&2
    echo "— rerun with: SKIP_SPLIT_CHECK=1 bash scripts/train_baseline.sh ..." >&2
    exit 1
  fi
done

echo "== Step 1/3: extract fingerprint + plan + preprocess =="
nnUNetv2_plan_and_preprocess -d "$DATASET_ID" --verify_dataset_integrity

echo "== Step 2/3: train =="
echo "(this is the long part — hours, on a single fold, even on a decent GPU;"
echo " start with one fold, not the full 5-fold cross-validation, until the"
echo " whole pipeline is confirmed to work end-to-end)"
nnUNetv2_train "$DATASET_ID" "$CONFIGURATION" "$FOLD"

echo "== Step 3/3: done =="
echo "Trained model + logs are under \$nnUNet_results. Note the validation"
echo "Dice/HD95 it reports per sub-region (WT/TC/ET) — that is the baseline"
echo "number for the project report."
