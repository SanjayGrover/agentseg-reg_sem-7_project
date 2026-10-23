#!/usr/bin/env bash
# Validate the trained 2D model with nnU-Net's built-in --val mode and print
# the path to the resulting summary.json (Dice + HD95 per region WT/TC/ET).
# This is the 2D baseline metric file to compare against the 3D track.
#
# Prerequisite: the 2D fold-0 model must be trained first
# (bash scripts/train_baseline_2d.sh). Until it exists, this will fail to
# find the checkpoint.
#
# No preprocessing is run here — the 2d plan already exists. See docs/2d_track.md.
#
# Usage: bash scripts/evaluate_baseline_2d.sh [fold]
#   e.g. bash scripts/evaluate_baseline_2d.sh        # fold 0 (default)
set -euo pipefail

DATASET_ID="002"
CONFIGURATION="2d"
FOLD="${1:-0}"

if [ -z "${nnUNet_raw:-}" ]; then
  echo "nnUNet_raw is not set. Run: source scripts/setup_nnunet_env.sh" >&2
  exit 1
fi

# Same patient-grouped-split guard as the train script.
for d in "${nnUNet_preprocessed}"/Dataset"${DATASET_ID}"_*; do
  if [ -d "$d" ] && [ ! -f "$d/splits_final.json" ] && [ -z "${SKIP_SPLIT_CHECK:-}" ]; then
    echo "WARNING: $d exists but has no splits_final.json yet." >&2
    echo "If this is the LUMIERE dataset, run scripts/prepare_lumiere_baseline.sh" >&2
    echo "(or data/scripts/make_patient_grouped_splits.py directly) FIRST." >&2
    echo "If you're training on single-scan-per-case BraTS instead, bypass with:" >&2
    echo "  SKIP_SPLIT_CHECK=1 bash scripts/evaluate_baseline_2d.sh ..." >&2
    exit 1
  fi
done

echo "== Validate nnU-Net 2d on dataset ${DATASET_ID} (fold ${FOLD}) =="
nnUNetv2_train "$DATASET_ID" "$CONFIGURATION" "$FOLD" --val

summary_path="${nnUNet_results}/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__2d/fold_${FOLD}/validation/summary.json"
echo "== Done =="
echo "Validation summary written to:"
echo "  ${summary_path}"
echo "Open it for the per-region Dice + HD95 (WT/TC/ET) — the 2D baseline"
echo "number to compare against the 3D track."
