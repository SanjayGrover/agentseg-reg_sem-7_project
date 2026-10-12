#!/usr/bin/env bash
# Downloads a public Kaggle mirror of LUMIERE (91 GBM patients, longitudinal,
# no DUA/license gate — unlike Burdenko or UCSF-ALPTDG).
# Requires: pip install kaggle, and a valid ~/.kaggle/kaggle.json API token.
#
# If this mirror is ever taken down, fall back to the official source:
#   https://springernature.figshare.com/collections/The_LUMIERE_Dataset_Longitudinal_Glioblastoma_MRI_with_Expert_RANO_Evaluation/5904905
# (no registration required, just a direct download — larger since it's not
# Kaggle-compressed, and you'll unzip it yourself).
set -euo pipefail

DATASET_SLUG="rodschermitg/lumiere-dataset"
OUT_DIR="${1:-./data/raw/lumiere}"

mkdir -p "$OUT_DIR"
echo "Downloading $DATASET_SLUG into $OUT_DIR ..."
kaggle datasets download -d "$DATASET_SLUG" -p "$OUT_DIR" --unzip

echo "Done. Next step — DO NOT assume the folder structure, verify it:"
echo "  python data/scripts/inspect_lumiere_structure.py --lumiere_dir $OUT_DIR"
