"""
Converts LUMIERE visits (from lumiere_index.json) into nnU-Net v2's raw
dataset format, treating every visit as one training case.

Uses the same region-based WT/TC/ET labeling as convert_to_nnunet_format.py
(BraTS route) — LUMIERE's seg_mask.nii already uses the same contiguous
0/1/2/3 convention (confirmed against real downloaded data: background,
necrotic/non-enhancing core, edema, enhancing tumor), so no label remap is
needed here, unlike the raw-BraTS route which remaps 4->3.

Critically, this also writes a case_to_patient.json mapping every case back
to its patient — make_patient_grouped_splits.py needs this to build
cross-validation folds that don't split one patient's visits across train
and validation. Do not run nnU-Net training on this converted dataset
without running that script first (see data/README.md) — nnU-Net's default
split is random by case, which would leak patient identity across folds
here and inflate your validation Dice.

Usage:
    python convert_lumiere_to_nnunet.py \
        --lumiere_index data/lumiere_index.json \
        --dataset_id 002 --dataset_name LUMIEREBaseline \
        [--output_dir ./nnUNet_raw]   # defaults to $nnUNet_raw env var
        [--min_visits 1]              # visits to include; use the same
                                        # value as lumiere_loader's default (2)
                                        # if you only want patients usable for
                                        # growth tracking later — but for a
                                        # segmentation baseline, more data
                                        # (min_visits=1) is usually better
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import SimpleITK as sitk

MODALITY_CHANNELS = {0: "t1", 1: "t1c", 2: "t2", 3: "flair"}


def normalize_path(p: str) -> str:
    """lumiere_index.json may have been built on a different OS than this
    script is running on right now — e.g. built via native Windows Python
    (PowerShell), consumed from WSL, or vice versa. A path stored as
    'data\\raw\\...' is only a valid directory path on Windows; on Linux '\\'
    is just a literal character, so Path() treats the whole string as one
    filename and the file "doesn't exist". Forward slashes work as path
    separators on BOTH Windows and Linux, so normalizing to '/' here makes
    the index readable regardless of which OS built it or is reading it —
    no need to rebuild an existing lumiere_index.json after this fix."""
    return p.replace("\\", "/")


def convert_nii_to_niigz(src: Path, dst: Path) -> None:
    """Read + rewrite so output is reliably gzip-compressed regardless of
    whether the source was plain .nii or already .nii.gz."""
    img = sitk.ReadImage(str(src))
    sitk.WriteImage(img, str(dst))


def load_index(index_path: Path) -> dict:
    with open(index_path) as f:
        return json.load(f)


def convert(index: dict, out_dataset_dir: Path, min_visits: int) -> tuple[list[str], dict[str, str]]:
    images_tr = out_dataset_dir / "imagesTr"
    labels_tr = out_dataset_dir / "labelsTr"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    case_ids: list[str] = []
    case_to_patient: dict[str, str] = {}
    n_skipped_incomplete = 0
    n_skipped_too_few_visits = 0

    for patient_id, record in index.items():
        visits = record["visits"]
        if len(visits) < min_visits:
            n_skipped_too_few_visits += len(visits)
            continue

        for visit in visits:
            required = ["t1", "t1c", "t2", "flair", "seg"]
            if any(not visit.get(m) for m in required):
                n_skipped_incomplete += 1
                continue

            visit_id = Path(normalize_path(visit["visit_dir"])).name
            case_id = f"{patient_id}_{visit_id}"

            for channel_idx, modality in MODALITY_CHANNELS.items():
                src = Path(normalize_path(visit[modality]))
                dst = images_tr / f"{case_id}_{channel_idx:04d}.nii.gz"
                convert_nii_to_niigz(src, dst)

            seg_src = Path(normalize_path(visit["seg"]))
            seg_dst = labels_tr / f"{case_id}.nii.gz"
            convert_nii_to_niigz(seg_src, seg_dst)

            case_ids.append(case_id)
            case_to_patient[case_id] = patient_id

    if n_skipped_incomplete:
        print(f"Skipped {n_skipped_incomplete} visit(s) missing a modality or seg_mask.", file=sys.stderr)
    if n_skipped_too_few_visits:
        print(f"Skipped {n_skipped_too_few_visits} visit(s) from patients with fewer than "
              f"{min_visits} visit(s).", file=sys.stderr)

    return case_ids, case_to_patient


def write_dataset_json(out_dataset_dir: Path, n_training_cases: int) -> None:
    # Deferred import, same reasoning as convert_to_nnunet_format.py: lets the
    # file-conversion part of this script be tested without nnunetv2 installed.
    from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json

    generate_dataset_json(
        str(out_dataset_dir),
        channel_names={0: "T1", 1: "T1c", 2: "T2", 3: "FLAIR"},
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
        reference="LUMIERE dataset",
        description="Converted via convert_lumiere_to_nnunet.py from lumiere_index.json. "
                     "Region-based labels (WT/TC/ET), no remap needed — seg_mask.nii is already "
                     "contiguous 0/1/2/3. IMPORTANT: run make_patient_grouped_splits.py before "
                     "training — do not rely on nnU-Net's default random case split.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lumiere_index", required=True, type=Path)
    parser.add_argument("--dataset_id", required=True, help="3-digit nnU-Net dataset ID, e.g. 002")
    parser.add_argument("--dataset_name", required=True, help="Short name, e.g. LUMIEREBaseline")
    parser.add_argument("--output_dir", type=Path, default=None,
                         help="Defaults to $nnUNet_raw env var (set via scripts/setup_nnunet_env.sh)")
    parser.add_argument("--min_visits", type=int, default=1,
                         help="Skip patients with fewer visits than this (default 1 — include everyone; "
                              "a segmentation baseline doesn't need multiple visits per patient the way "
                              "growth tracking does)")
    args = parser.parse_args()

    base_out = args.output_dir or os.environ.get("nnUNet_raw")
    if base_out is None:
        print("ERROR: no --output_dir given and $nnUNet_raw is not set. "
              "Run `source scripts/setup_nnunet_env.sh` first, or pass --output_dir.", file=sys.stderr)
        sys.exit(1)

    out_dataset_dir = Path(base_out) / f"Dataset{args.dataset_id}_{args.dataset_name}"
    index = load_index(args.lumiere_index)

    case_ids, case_to_patient = convert(index, out_dataset_dir, args.min_visits)
    print(f"Converted {len(case_ids)} case(s) from {len(set(case_to_patient.values()))} patient(s) "
          f"into {out_dataset_dir}")

    if not case_ids:
        print("Nothing converted — check --min_visits and the index content.", file=sys.stderr)
        sys.exit(1)

    case_map_path = out_dataset_dir / "case_to_patient.json"
    with open(case_map_path, "w") as f:
        json.dump(case_to_patient, f, indent=2)
    print(f"Wrote {case_map_path} (needed by make_patient_grouped_splits.py — don't skip that step)")

    write_dataset_json(out_dataset_dir, n_training_cases=len(case_ids))
    print(f"Wrote dataset.json ({len(case_ids)} training cases, region-based WT/TC/ET labels)")


if __name__ == "__main__":
    main()
