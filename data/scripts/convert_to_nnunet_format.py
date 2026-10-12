"""
Convert a BraTS-style raw folder (one directory per case, four modalities +
segmentation label per case) into nnU-Net v2's expected raw-dataset layout.

Follows the same region-based labeling convention nnU-Net's own official BraTS
conversion example uses (Dataset137_BraTS21 in the nnU-Net repo), rather than
plain multiclass labels. This matters: BraTS evaluates three *overlapping*
regions (Whole Tumor, Tumor Core, Enhancing Tumor), not three mutually
exclusive classes, so nnU-Net is told to train with region-based labels and
sigmoid output instead of the default softmax multiclass setup.

BraTS raw labels: 0=background, 1=necrotic/non-enhancing core, 2=edema, 4=enhancing.
Label 4 is remapped to 3 here because nnU-Net expects contiguous integer labels
with no gaps (there is no "3" in the raw BraTS convention).

Usage:
    python convert_to_nnunet_format.py \
        --brats_dir /path/to/BraTS_raw \
        --dataset_id 001 \
        --dataset_name BraTSBaseline \
        [--output_dir ./nnUNet_raw]   # defaults to $nnUNet_raw env var

Expected input layout (see data/README.md):
    BraTS_raw/<case_id>/<case_id>_t1.nii.gz
    BraTS_raw/<case_id>/<case_id>_t1ce.nii.gz
    BraTS_raw/<case_id>/<case_id>_t2.nii.gz
    BraTS_raw/<case_id>/<case_id>_flair.nii.gz
    BraTS_raw/<case_id>/<case_id>_seg.nii.gz   (omit for unlabeled/test cases)
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

MODALITY_SUFFIXES = {
    0: "t1",
    1: "t1ce",
    2: "t2",
    3: "flair",
}


def remap_label(seg_path: Path, out_path: Path) -> None:
    """Copy a BraTS seg volume, remapping label 4 (enhancing tumor) -> 3
    so labels are contiguous (0,1,2,3), which nnU-Net requires."""
    img = sitk.ReadImage(str(seg_path))
    arr = sitk.GetArrayFromImage(img)
    remapped = np.where(arr == 4, 3, arr).astype(arr.dtype)
    out_img = sitk.GetImageFromArray(remapped)
    out_img.CopyInformation(img)
    sitk.WriteImage(out_img, str(out_path))


def find_modality_file(case_dir: Path, case_id: str, suffix: str) -> Path:
    candidates = list(case_dir.glob(f"*{suffix}.nii.gz"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one '*{suffix}.nii.gz' file in {case_dir}, "
            f"found {len(candidates)}. Check data/README.md for the expected layout."
        )
    return candidates[0]


def convert(brats_dir: Path, out_dataset_dir: Path, has_labels: bool) -> int:
    images_tr = out_dataset_dir / ("imagesTr" if has_labels else "imagesTs")
    labels_tr = out_dataset_dir / "labelsTr"
    images_tr.mkdir(parents=True, exist_ok=True)
    if has_labels:
        labels_tr.mkdir(parents=True, exist_ok=True)

    case_dirs = sorted([d for d in brats_dir.iterdir() if d.is_dir()])
    if not case_dirs:
        print(f"No case subdirectories found in {brats_dir}. Nothing to convert.", file=sys.stderr)
        return 0

    n_converted = 0
    for case_dir in case_dirs:
        case_id = case_dir.name
        try:
            for channel_idx, suffix in MODALITY_SUFFIXES.items():
                src = find_modality_file(case_dir, case_id, suffix)
                dst = images_tr / f"{case_id}_{channel_idx:04d}.nii.gz"
                shutil.copy(src, dst)

            if has_labels:
                seg_src = find_modality_file(case_dir, case_id, "seg")
                seg_dst = labels_tr / f"{case_id}.nii.gz"
                remap_label(seg_src, seg_dst)

            n_converted += 1
        except FileNotFoundError as e:
            print(f"[skip] {case_id}: {e}", file=sys.stderr)

    return n_converted


def write_dataset_json(out_dataset_dir: Path, n_training_cases: int) -> None:
    # Deferred import so this script's file-conversion part can be reused/tested
    # even in an environment where nnunetv2 isn't installed yet.
    from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json

    generate_dataset_json(
        str(out_dataset_dir),
        channel_names={0: "T1", 1: "T1ce", 2: "T2", 3: "FLAIR"},
        labels={
            "background": 0,
            "whole tumor": (1, 2, 3),
            "tumor core": (1, 3),
            "enhancing tumor": (3,),
        },
        regions_class_order=(1, 2, 3),
        num_training_cases=n_training_cases,
        file_ending=".nii.gz",
        dataset_name=out_dataset_dir.name,
        reference="BraTS challenge",
        description="Converted via convert_to_nnunet_format.py — region-based labels "
                     "(WT/TC/ET), label 4 remapped to 3 for contiguity.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--brats_dir", required=True, type=Path, help="Path to raw BraTS case folders")
    parser.add_argument("--dataset_id", required=True, help="3-digit nnU-Net dataset ID, e.g. 001")
    parser.add_argument("--dataset_name", required=True, help="Short name, e.g. BraTSBaseline")
    parser.add_argument("--output_dir", type=Path, default=None,
                         help="Defaults to $nnUNet_raw env var (set via scripts/setup_nnunet_env.sh)")
    parser.add_argument("--no_labels", action="store_true",
                         help="Set this for a test/inference-only set with no _seg files")
    args = parser.parse_args()

    base_out = args.output_dir or os.environ.get("nnUNet_raw")
    if base_out is None:
        print("ERROR: no --output_dir given and $nnUNet_raw is not set. "
              "Run `source scripts/setup_nnunet_env.sh` first, or pass --output_dir.", file=sys.stderr)
        sys.exit(1)

    out_dataset_dir = Path(base_out) / f"Dataset{args.dataset_id}_{args.dataset_name}"
    has_labels = not args.no_labels

    n = convert(args.brats_dir, out_dataset_dir, has_labels)
    print(f"Converted {n} case(s) into {out_dataset_dir}")

    if has_labels and n > 0:
        write_dataset_json(out_dataset_dir, n_training_cases=n)
        print(f"Wrote dataset.json ({n} training cases, region-based WT/TC/ET labels)")
    elif not has_labels:
        print("Skipped dataset.json (no_labels set — this is a test-only conversion; "
              "run the labeled conversion first to create dataset.json for the dataset).")


if __name__ == "__main__":
    main()
