#!/usr/bin/env bash
# Everything needed before training the LUMIERE baseline except the actual
# GPU-heavy training run itself (that's train_baseline.sh, kept separate so
# you can re-run just that part without reconverting data).
#
# Usage: bash scripts/prepare_lumiere_baseline.sh <dataset_id> <dataset_name> [n_folds]
#   e.g. bash scripts/prepare_lumiere_baseline.sh 002 LUMIEREBaseline 5
set -euo pipefail

DATASET_ID="${1:?Usage: prepare_lumiere_baseline.sh <dataset_id> <dataset_name> [n_folds]}"
DATASET_NAME="${2:?Usage: prepare_lumiere_baseline.sh <dataset_id> <dataset_name> [n_folds]}"
N_FOLDS="${3:-5}"

if [ -z "${nnUNet_raw:-}" ]; then
  echo "nnU-Net env vars not set. Run: source scripts/setup_nnunet_env.sh" >&2
  exit 1
fi

echo "== Step 1/3: convert LUMIERE visits to nnU-Net raw format =="
python data/scripts/convert_lumiere_to_nnunet.py \
    --lumiere_index data/lumiere_index.json \
    --dataset_id "$DATASET_ID" --dataset_name "$DATASET_NAME"

echo ""
echo "== Step 2/3: plan + preprocess =="
nnUNetv2_plan_and_preprocess -d "$DATASET_ID" --verify_dataset_integrity

echo ""
echo "== Step 3/3: patient-grouped splits (MUST run before training — see"
echo "   the comment at the top of make_patient_grouped_splits.py for why) =="
python data/scripts/make_patient_grouped_splits.py \
    --case_map "$nnUNet_raw/Dataset${DATASET_ID}_${DATASET_NAME}/case_to_patient.json" \
    --preprocessed_dir "$nnUNet_preprocessed/Dataset${DATASET_ID}_${DATASET_NAME}" \
    --n_folds "$N_FOLDS"

echo ""
echo "Done. Now run: bash scripts/train_baseline.sh $DATASET_ID 3d_fullres 0"
echo "(splits_final.json is already in place, so nnU-Net will use the"
echo " patient-grouped folds instead of generating its own random split)"
