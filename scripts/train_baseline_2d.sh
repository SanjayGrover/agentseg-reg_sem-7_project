#!/usr/bin/env bash
# Train the parallel 2D track: nnU-Net v2's NATIVE 2d configuration on the SAME
# Dataset002_LUMIEREBaseline as the 3D track. This is the additive 2D baseline
# number to compare against the 3d_fullres baseline.
#
# No preprocessing is run here — nnU-Net already planned the 2d configuration
# for this dataset (nnUNet_preprocessed/Dataset002_LUMIEREBaseline/nnUNetPlans_2d/
# already exists on disk), so the 2D track trains on the same dataset id 002
# with no new dataset and no re-run of nnUNetv2_plan_and_preprocess. See
# docs/2d_track.md.
#
# Usage: bash scripts/train_baseline_2d.sh <fold>
#   e.g. bash scripts/train_baseline_2d.sh        # fold 0 (default)
#        bash scripts/train_baseline_2d.sh 1      # a different fold
# Resume an interrupted run: nnUNetv2_train 002 2d 0 --c
set -euo pipefail

DATASET_ID="002"
CONFIGURATION="2d"
FOLD="${1:-0}"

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
    echo "— rerun with: SKIP_SPLIT_CHECK=1 bash scripts/train_baseline_2d.sh ..." >&2
    exit 1
  fi
done

echo "== Train nnU-Net 2d on dataset ${DATASET_ID} (fold ${FOLD}) =="
echo "(this is the long part — 2D is slice-based so it trains materially faster"
echo " per epoch than 3d_fullres, but it still runs for hours on a single fold;"
echo " start with fold 0, not the full 5-fold cross-validation, until the whole"
echo " pipeline is confirmed to work end-to-end)"
nnUNetv2_train "$DATASET_ID" "$CONFIGURATION" "$FOLD"

echo "== Done =="
echo "Trained 2D model + logs are under:"
echo "  \${nnUNet_results}/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__2d/fold_${FOLD}/"
echo "Note the validation Dice/HD95 it reports per sub-region (WT/TC/ET) — that is"
echo "the 2D baseline number to compare against the 3D track. To get them as a"
echo "standalone summary.json, run: bash scripts/evaluate_baseline_2d.sh"
