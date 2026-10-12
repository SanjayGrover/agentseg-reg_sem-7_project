#!/usr/bin/env bash
# Fast-start route: pulls a public Kaggle mirror of BraTS 2020.
# Requires: pip install kaggle, and a valid ~/.kaggle/kaggle.json API token.
# Verify the dataset slug is still live before relying on this — Kaggle mirrors
# occasionally get renamed or removed; search "BraTS" on Kaggle if this fails.
set -euo pipefail

DATASET_SLUG="awsaf49/brats20-dataset-training-validation"
OUT_DIR="${1:-./data/raw}"

mkdir -p "$OUT_DIR"
echo "Downloading $DATASET_SLUG into $OUT_DIR ..."
kaggle datasets download -d "$DATASET_SLUG" -p "$OUT_DIR" --unzip

echo "Done. Inspect $OUT_DIR to confirm the per-case folder structure described in data/README.md"
echo "before running convert_to_nnunet_format.py — Kaggle mirrors sometimes nest folders differently"
echo "than the official release."
