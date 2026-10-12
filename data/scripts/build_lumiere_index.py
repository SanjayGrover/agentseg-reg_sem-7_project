"""
Builds lumiere_index.json: {patient_id: [{visit_id, week, t1, t1c, t2, flair,
seg_dir_or_file (if found)}, ...]} sorted by week/visit order per patient.

This is the file the growth-tracking orchestrator will actually load — one
patient -> an ordered list of visits, with the earliest treated as baseline
and the rest as follow-ups (matching PipelineContext's baseline_scan_dir /
followup_scan_dir shape, extended to a list).

Deliberately does NOT hardcode LUMIERE's folder layout. It walks each
top-level patient folder, treats any subfolder matching a visit pattern (see
configs/lumiere_modality_patterns.json) as a visit, and within it matches
files to modalities by substring. Anything it can't confidently match is
reported, not silently dropped or guessed at — check the warnings before
trusting the index for a training run.

Usage:
    python data/scripts/build_lumiere_index.py \
        --lumiere_dir ./data/raw/lumiere/train/train \
        --patterns_file configs/lumiere_modality_patterns.json \
        --out data/lumiere_index.json
"""
import argparse
import json
import re
import sys
from pathlib import Path


def load_patterns(patterns_file: Path) -> dict:
    with open(patterns_file) as f:
        return json.load(f)


def is_excluded(name: str, patterns: dict) -> bool:
    lname = name.lower()
    return any(p in lname for p in patterns["exclude_patterns"])


def match_modality(filename: str, patterns: dict) -> str | None:
    lname = filename.lower()
    for modality in patterns["modality_check_order"]:
        if any(sub in lname for sub in patterns["modality_patterns"][modality]):
            return modality
    return None


def find_visit_dirs(patient_dir: Path, patterns: dict) -> list[Path]:
    visit_dirs = []
    for d in sorted(patient_dir.iterdir()):
        if not d.is_dir():
            continue
        if is_excluded(d.name, patterns):
            continue
        if any(sub in d.name.lower() for sub in patterns["segmentation_folder_patterns"]):
            continue  # segmentation folders handled separately, not as a visit
        if any(sub in d.name.lower() for sub in patterns["visit_folder_patterns"]):
            visit_dirs.append(d)
    return visit_dirs


def extract_week_number(visit_name: str) -> int | None:
    match = re.search(r"(\d+)", visit_name)
    return int(match.group(1)) if match else None


REQUIRED_MODALITIES = ["t1", "t1c", "t2", "flair"]
OPTIONAL_MODALITIES = ["seg"]  # present in this mirror, but don't fail a visit for lacking it


def index_visit(visit_dir: Path, patterns: dict, warnings: list[str]) -> dict:
    found = {}
    # Two separate globs, not one "*.nii*" — deliberately, so a stray file like
    # "notes.nii.something.txt" can't accidentally match. LUMIERE mirrors have
    # shown up with both plain .nii (this Kaggle mirror) and .nii.gz (figshare
    # original), so both are checked every time rather than guessing which.
    candidate_files = sorted(visit_dir.rglob("*.nii")) + sorted(visit_dir.rglob("*.nii.gz"))
    for f in candidate_files:
        if is_excluded(f.name, patterns):
            continue
        modality = match_modality(f.name, patterns)
        if modality is None:
            warnings.append(f"[unmatched file] {f} — doesn't match any modality pattern; "
                             f"add a substring to configs/lumiere_modality_patterns.json if this is real data.")
            continue
        if modality in found:
            warnings.append(f"[duplicate match] {f} also matches '{modality}', already have {found[modality]}. "
                             f"Patterns may be ambiguous for this visit — check manually.")
            continue
        # .as_posix(), not str() — always forward slashes in the JSON, regardless
        # of which OS built the index. A path string round-tripped through JSON
        # and read back on a DIFFERENT OS (e.g. built on native Windows, consumed
        # from WSL, or vice versa) needs to not depend on that OS's separator.
        found[modality] = f.as_posix()

    visit_record = {
        "visit_dir": visit_dir.as_posix(),
        "week": extract_week_number(visit_dir.name),
        **{m: found.get(m) for m in REQUIRED_MODALITIES + OPTIONAL_MODALITIES},
    }
    missing_required = [m for m in REQUIRED_MODALITIES if visit_record[m] is None]
    if missing_required:
        warnings.append(f"[incomplete visit] {visit_dir} missing required modalities: {missing_required}")
    if visit_record["seg"] is None:
        warnings.append(f"[no seg] {visit_dir} has no seg_mask — fine to proceed, "
                         f"but this visit can't be used to sanity-check your own Segmentation agent's output.")
    return visit_record


def find_segmentation_dirs(patient_dir: Path, patterns: dict) -> dict:
    seg_dirs = {}
    for d in sorted(patient_dir.rglob("*")):
        if d.is_dir() and any(sub in d.name.lower() for sub in patterns["segmentation_folder_patterns"]):
            seg_dirs[d.name] = d.as_posix()
    return seg_dirs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lumiere_dir", required=True, type=Path)
    parser.add_argument("--patterns_file", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    patterns = load_patterns(args.patterns_file)
    warnings: list[str] = []
    index: dict = {}

    patient_dirs = [d for d in sorted(args.lumiere_dir.iterdir())
                     if d.is_dir() and not is_excluded(d.name, patterns)]

    if not patient_dirs:
        print(f"No patient folders found under {args.lumiere_dir}. "
              f"Run inspect_lumiere_structure.py first to see what's actually there.", file=sys.stderr)
        sys.exit(1)

    for patient_dir in patient_dirs:
        visit_dirs = find_visit_dirs(patient_dir, patterns)
        if not visit_dirs:
            warnings.append(f"[no visits found] {patient_dir} — visit_folder_patterns in "
                             f"configs/lumiere_modality_patterns.json may not match this patient's subfolder names.")
            continue

        visits = [index_visit(v, patterns, warnings) for v in visit_dirs]
        visits.sort(key=lambda v: (v["week"] is None, v["week"]))  # unknown week sorts last

        index[patient_dir.name] = {
            "segmentation_dirs": find_segmentation_dirs(patient_dir, patterns),
            "visits": visits,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(index, f, indent=2)

    n_patients = len(index)
    n_visits = sum(len(p["visits"]) for p in index.values())
    n_complete = sum(1 for p in index.values() for v in p["visits"]
                      if all(v[m] for m in ["t1", "t1c", "t2", "flair"]))

    print(f"Indexed {n_patients} patients, {n_visits} visits total, {n_complete} with all 4 modalities.")
    print(f"Wrote {args.out}")

    if warnings:
        print(f"\n{len(warnings)} warning(s) — review before trusting this index:")
        for w in warnings[:30]:
            print(f"  {w}")
        if len(warnings) > 30:
            print(f"  ... and {len(warnings) - 30} more")
    else:
        print("No warnings.")


if __name__ == "__main__":
    main()
