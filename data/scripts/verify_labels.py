"""
Standalone label-sanity-check script for the LUMIERE dataset.

Loads every seg_mask.nii referenced by the LUMIERE index and confirms that the
unique label values are a subset of {0, 1, 2, 3}. Prints a per-patient table
showing the visit count, any unexpected label values found, and the baseline
visit's WT/TC/ET voxel counts. Exits with code 1 if any unexpected labels are
found, so it can be used as a gating check (e.g. `verify_labels.py && ...`).

LUMIERE label convention:
  0 = background
  1 = necrotic core / non-enhancing tumour (NCR/NET)  -> part of TC
  2 = peritumoral oedema                               -> WT outer ring
  3 = GD-enhancing tumour (ET)
  WT = labels 1+2+3  |  TC = labels 1+3  |  ET = label 3
  (BraTS uses label 4 for ET, distinct from LUMIERE's 3 -> flagged below.)

Usage:
  python data/scripts/verify_labels.py                                   # defaults
  python data/scripts/verify_labels.py --index data/lumiere_index.json
  python data/scripts/verify_labels.py --lumiere_dir data/raw/lumiere/train/train
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


# ── Workspace discovery ───────────────────────────────────────────────────────

def _find_workspace() -> Path:
    """Walk up from __file__ until we find a directory with data/lumiere_index.json."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data" / "lumiere_index.json").exists():
            return parent
    return Path.cwd()


def _resolve(raw_path: str, workspace: Path) -> Path:
    """Resolve an index path (possibly relative, with backslashes) to an absolute Path."""
    p = Path(raw_path.replace("\\", "/"))
    if p.is_absolute():
        return p
    return workspace / p


def _voxel_counts(data: np.ndarray) -> tuple[int, int, int]:
    """Return (WT, TC, ET) voxel counts. WT=labels 1+2+3, TC=labels 1+3, ET=label 3."""
    wt = int(np.count_nonzero(data > 0))
    tc = int(np.count_nonzero((data == 1) | (data == 3)))
    et = int(np.count_nonzero(data == 3))
    return wt, tc, et


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    workspace = _find_workspace()

    parser = argparse.ArgumentParser(description="Verify LUMIERE segmentation label values.")
    parser.add_argument(
        "--lumiere_dir",
        type=Path,
        default=workspace / "data" / "raw" / "lumiere" / "train" / "train",
        help="Path to data/raw/lumiere/train/train/ (default: auto-detected). "
             "Seg paths are resolved from the index relative to the repo root.",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=workspace / "data" / "lumiere_index.json",
        help="Path to lumiere_index.json (default: auto-detected repo-root index).",
    )
    args = parser.parse_args()

    index_path = args.index
    if not index_path.exists():
        print(f"ERROR: index not found at {index_path}", file=sys.stderr)
        return 1

    with open(index_path, "r") as fh:
        index = json.load(fh)

    EXPECTED_LABELS = {0, 1, 2, 3}
    BRATS_ET_LABEL = 4  # BraTS convention differs from LUMIERE

    n_patients = 0
    n_visits_checked = 0
    n_unexpected = 0  # number of masks (visits) with an unexpected label set

    print("LUMIERE label verification")
    print(f"  index:       {index_path}")
    print(f"  lumiere_dir: {args.lumiere_dir}")
    print(f"  expected:    {sorted(EXPECTED_LABELS)} (0=bg, 1=NCR, 2=edema, 3=ET)")
    print()
    header = f"{'Patient':<12} {'Visits':>6} {'Checked':>7} {'Unexpected':<24} {'Baseline WT/TC/ET (voxels)':<28}"
    print(header)
    print("-" * len(header) + "-" * 12)

    for patient_id in sorted(index.keys()):
        visits = index[patient_id].get("visits", [])
        if not visits:
            continue
        n_patients += 1

        # Per-patient counter: reset for each patient so the "Checked" column
        # shows this patient's own visit count, not a running cumulative total.
        # n_visits_checked (module-level) keeps the global count for the summary.
        patient_visits_checked = 0

        patient_unexpected: set[int] = set()
        patient_unexpected_visits: list[tuple[str, set[int]]] = []
        baseline_counts: tuple[int, int, int] | None = None
        baseline_label = "?"

        for i, visit in enumerate(visits):
            seg_raw = visit.get("seg", "")
            visit_label = f"week-{visit.get('week', '?')}"
            if i == 0:
                baseline_label = visit_label

            if not seg_raw:
                print(f"  [SKIP] {patient_id} {visit_label}: no seg path in index")
                continue

            seg_path = _resolve(seg_raw, workspace)
            if not seg_path.exists():
                print(f"  [WARN] {patient_id} {visit_label}: seg file not found -> {seg_path}")
                continue

            n_visits_checked += 1
            patient_visits_checked += 1
            data = np.asarray(nib.load(str(seg_path)).dataobj)

            unique_labels = set(int(v) for v in np.unique(data))
            unexpected = unique_labels - EXPECTED_LABELS

            if i == 0:
                baseline_counts = _voxel_counts(data)

            if unexpected:
                n_unexpected += 1
                patient_unexpected |= unexpected
                patient_unexpected_visits.append((visit_label, unexpected))

        unexpected_str = "-"
        if patient_unexpected:
            if BRATS_ET_LABEL in patient_unexpected:
                unexpected_str = f"{sorted(patient_unexpected)} (BraTS ET=4)"
            else:
                unexpected_str = f"{sorted(patient_unexpected)}"

        if baseline_counts is not None:
            wt, tc, et = baseline_counts
            baseline_str = f"{wt} / {tc} / {et}"
        else:
            baseline_str = "N/A (baseline seg missing)"

        print(f"{patient_id:<12} {len(visits):>6} {patient_visits_checked:>7} "
              f"{unexpected_str:<24} {baseline_str:<28}")

        # Per-visit breakdown for patients with non-standard labels.
        for visit_label, unexpected in patient_unexpected_visits:
            if BRATS_ET_LABEL in unexpected:
                note = "BraTS label 4 found -- ET should be 3 in LUMIERE"
            else:
                note = f"unexpected labels: {sorted(unexpected)}"
            print(f"              -> {visit_label}: {note}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print()
    print(f"SUMMARY: {n_patients} patients checked, "
          f"{n_visits_checked} visits checked, "
          f"{n_unexpected} unexpected label sets found")

    return 1 if n_unexpected > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
