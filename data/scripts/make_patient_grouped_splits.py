"""
Builds nnU-Net's splits_final.json with patient-grouped folds, instead of
letting nnU-Net generate its own random-by-case split.

Why this matters: nnU-Net only generates splits_final.json itself the first
time training runs, splitting by case ID with no idea that several case IDs
(different visits) belong to the same patient. For LUMIERE converted via
convert_lumiere_to_nnunet.py, that means the same patient's anatomy can
appear in both the training and validation portion of a fold — the model
partially memorizes that patient rather than generalizing, and validation
Dice comes out inflated versus what you'd see on a genuinely unseen patient.
This script assigns every case to a fold by assigning its *patient* to a
fold, so a patient's visits are always entirely in-fold together.

Balancing: patients have very different visit counts (LUMIERE ranges from a
handful to 10+ visits per patient), so naive round-robin-by-patient can still
leave folds with very different total case counts. This uses a simple greedy
bin-packing instead: sort patients by visit count descending, repeatedly
assign the next patient's whole visit list to whichever fold currently has
the fewest total cases. Not optimal, but far better balanced than ignoring
the problem, and simple enough to read and defend in a project report
without pulling in scikit-learn's GroupKFold as a dependency.

Usage:
    python make_patient_grouped_splits.py \
        --case_map ./nnUNet_raw/Dataset002_LUMIEREBaseline/case_to_patient.json \
        --preprocessed_dir ./nnUNet_preprocessed/Dataset002_LUMIEREBaseline \
        --n_folds 5

Run this AFTER nnUNetv2_plan_and_preprocess (which creates --preprocessed_dir)
and BEFORE nnUNetv2_train (which otherwise writes its own random split there
on first run).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def build_patient_groups(case_to_patient: dict[str, str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for case_id, patient_id in case_to_patient.items():
        groups[patient_id].append(case_id)
    return dict(groups)


def greedy_balanced_folds(patient_groups: dict[str, list[str]], n_folds: int) -> list[list[str]]:
    # Sort patients by visit count, largest first — placing big groups early
    # gives the greedy bin-packer the most room to balance around them.
    patients_sorted = sorted(patient_groups.items(), key=lambda kv: len(kv[1]), reverse=True)

    fold_cases: list[list[str]] = [[] for _ in range(n_folds)]
    fold_sizes = [0] * n_folds

    for patient_id, case_ids in patients_sorted:
        target_fold = fold_sizes.index(min(fold_sizes))
        fold_cases[target_fold].extend(case_ids)
        fold_sizes[target_fold] += len(case_ids)

    return fold_cases


def write_splits_final(fold_cases: list[list[str]], out_path: Path) -> None:
    n_folds = len(fold_cases)
    splits = []
    for val_fold_idx in range(n_folds):
        val_cases = sorted(fold_cases[val_fold_idx])
        train_cases = sorted(c for i, fold in enumerate(fold_cases) if i != val_fold_idx for c in fold)
        splits.append({"train": train_cases, "val": val_cases})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(splits, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case_map", required=True, type=Path, help="case_to_patient.json from the converter")
    parser.add_argument("--preprocessed_dir", required=True, type=Path,
                         help="nnU-Net's preprocessed dataset dir, e.g. $nnUNet_preprocessed/Dataset002_LUMIEREBaseline "
                              "(must already exist — run nnUNetv2_plan_and_preprocess first)")
    parser.add_argument("--n_folds", type=int, default=5)
    args = parser.parse_args()

    if not args.preprocessed_dir.exists():
        print(f"ERROR: {args.preprocessed_dir} doesn't exist. Run nnUNetv2_plan_and_preprocess "
              f"first — this script edits nnU-Net's own preprocessed-dataset folder.", file=sys.stderr)
        sys.exit(1)

    with open(args.case_map) as f:
        case_to_patient = json.load(f)

    patient_groups = build_patient_groups(case_to_patient)
    n_patients = len(patient_groups)
    if n_patients < args.n_folds:
        print(f"ERROR: only {n_patients} patients but {args.n_folds} folds requested — "
              f"reduce --n_folds.", file=sys.stderr)
        sys.exit(1)

    fold_cases = greedy_balanced_folds(patient_groups, args.n_folds)

    out_path = args.preprocessed_dir / "splits_final.json"
    existing_warning = ""
    if out_path.exists():
        existing_warning = " (overwriting an existing splits_final.json — hope that was intentional)"
    write_splits_final(fold_cases, out_path)

    print(f"Wrote {out_path}{existing_warning}")
    print(f"\n{n_patients} patients, {sum(len(c) for c in fold_cases)} cases, {args.n_folds} folds:")
    for i, cases in enumerate(fold_cases):
        fold_patients = {case_to_patient[c] for c in cases}
        print(f"  fold {i}: {len(cases)} cases from {len(fold_patients)} patients")

    sizes = [len(c) for c in fold_cases]
    if max(sizes) - min(sizes) > max(sizes) * 0.3:
        print(f"\n[warning] fold sizes are fairly imbalanced ({min(sizes)}-{max(sizes)} cases) — "
              f"likely one or two patients with unusually many visits. Still correct (no patient "
              f"leakage), just worth a one-line mention in the report if you're comparing fold-wise "
              f"Dice directly.")


if __name__ == "__main__":
    main()
