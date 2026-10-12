"""
Run this before kicking off a real training job. Checks the cheap things first
(env vars, imports, GPU visibility) so a typo doesn't cost you hours of compute.

Usage: python scripts/sanity_check.py [--dataset_id 001]
"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

REQUIRED_PACKAGES = ["torch", "nnunetv2", "SimpleITK", "nibabel", "numpy"]
REQUIRED_ENV_VARS = ["nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"]


def check_packages():
    print("-- Packages --")
    ok = True
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
            print(f"  [ok] {pkg}")
        except ImportError:
            print(f"  [MISSING] {pkg} — did you activate the conda env / pip install -r requirements.txt?")
            ok = False
    return ok


def check_gpu():
    print("-- GPU --")
    try:
        import torch
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            name = torch.cuda.get_device_name(0)
            print(f"  [ok] {n} GPU(s) visible, device 0 = {name}")
            return True
        else:
            print("  [WARNING] No CUDA GPU visible. nnU-Net will run, but 3d_fullres training "
                  "on CPU is impractically slow — expect this to matter before you launch train_baseline.sh.")
            return False
    except Exception as e:
        print(f"  [error] could not query torch/CUDA: {e}")
        return False


def check_env_vars():
    print("-- nnU-Net environment variables --")
    ok = True
    for var in REQUIRED_ENV_VARS:
        val = os.environ.get(var)
        if val:
            print(f"  [ok] {var} = {val}")
        else:
            print(f"  [MISSING] {var} — run: source scripts/setup_nnunet_env.sh")
            ok = False
    return ok


def check_dataset(dataset_id: str):
    print(f"-- Dataset {dataset_id} --")
    raw = os.environ.get("nnUNet_raw")
    if not raw:
        print("  [skip] nnUNet_raw not set, can't check")
        return False
    raw_path = Path(raw)
    matches = list(raw_path.glob(f"Dataset{dataset_id}_*")) if raw_path.exists() else []
    if not matches:
        print(f"  [MISSING] no Dataset{dataset_id}_* folder under {raw}. "
              f"Run a data converter script first.")
        return False

    dataset_dir = matches[0]
    images_tr = dataset_dir / "imagesTr"
    labels_tr = dataset_dir / "labelsTr"
    dataset_json = dataset_dir / "dataset.json"

    ok = True
    if images_tr.exists():
        n_images = len(list(images_tr.glob("*.nii.gz")))
        print(f"  [ok] imagesTr has {n_images} files (expect 4x number of cases)")
    else:
        print("  [MISSING] imagesTr/")
        ok = False

    if labels_tr.exists():
        n_labels = len(list(labels_tr.glob("*.nii.gz")))
        print(f"  [ok] labelsTr has {n_labels} files (expect 1x number of cases)")
        if images_tr.exists() and n_images != n_labels * 4:
            print(f"  [WARNING] {n_images} image files vs {n_labels} label files — "
                  f"expected exactly 4:1. Check for a case with a missing modality.")
    else:
        print("  [MISSING] labelsTr/")
        ok = False

    if dataset_json.exists():
        with open(dataset_json) as f:
            meta = json.load(f)
        print(f"  [ok] dataset.json present — {meta.get('numTraining', '?')} training cases declared, "
              f"labels: {list(meta.get('labels', {}).keys())}")
    else:
        print("  [MISSING] dataset.json")
        ok = False

    case_map = dataset_dir / "case_to_patient.json"
    if case_map.exists():
        with open(case_map) as f:
            mapping = json.load(f)
        n_patients = len(set(mapping.values()))
        print(f"  [ok] case_to_patient.json present — {len(mapping)} cases, {n_patients} patients "
              f"(LUMIERE route — remember to run make_patient_grouped_splits.py before training)")

    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_id", default=None, help="e.g. 001 — checks the converted dataset too")
    args = parser.parse_args()

    results = [check_packages(), check_env_vars(), check_gpu()]
    if args.dataset_id:
        results.append(check_dataset(args.dataset_id))

    print()
    if all(results):
        print("All checks passed. Safe to run scripts/train_baseline.sh.")
    else:
        print("Some checks failed or warned — read above before launching a training job.")
        sys.exit(1)


if __name__ == "__main__":
    main()
