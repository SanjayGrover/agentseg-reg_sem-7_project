#!/usr/bin/env bash
# nnU-Net v2 needs these three env vars set every session (or export them from
# your .bashrc / .env). Run with `source scripts/setup_nnunet_env.sh` — not
# `bash scripts/setup_nnunet_env.sh` — so the exports affect your current shell.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export nnUNet_raw="${REPO_ROOT}/nnUNet_raw"
export nnUNet_preprocessed="${REPO_ROOT}/nnUNet_preprocessed"
export nnUNet_results="${REPO_ROOT}/nnUNet_results"

mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"

echo "nnUNet_raw          = $nnUNet_raw"
echo "nnUNet_preprocessed = $nnUNet_preprocessed"
echo "nnUNet_results      = $nnUNet_results"
echo "(these three dirs are git-ignored — do not commit imaging data or weights)"
