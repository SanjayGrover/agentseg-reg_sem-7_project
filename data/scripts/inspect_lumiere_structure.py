"""
Run this FIRST, right after downloading LUMIERE, before trusting anything
else in this folder. LUMIERE's exact file-naming convention isn't reliably
documented outside the raw download itself (Kaggle mirrors in particular
sometimes restructure the original figshare layout), so rather than assume
a fixed pattern, this script prints what's actually on disk for a couple of
patients so you can eyeball it and confirm (or fix) the glob patterns in
build_lumiere_index.py before running it on the full 91-patient set.

Usage:
    python data/scripts/inspect_lumiere_structure.py --lumiere_dir ./data/raw/lumiere [--n_patients 3]
"""
import argparse
from pathlib import Path


def print_tree(path: Path, prefix: str = "", max_depth: int = 4, depth: int = 0, max_entries: int = 15) -> None:
    if depth > max_depth:
        return
    try:
        entries = sorted(path.iterdir())
    except (PermissionError, NotADirectoryError):
        return

    shown = entries[:max_entries]
    for i, entry in enumerate(shown):
        is_last = i == len(shown) - 1
        connector = "└── " if is_last else "├── "
        print(f"{prefix}{connector}{entry.name}")
        if entry.is_dir():
            extension = "    " if is_last else "│   "
            print_tree(entry, prefix + extension, max_depth, depth + 1, max_entries)
    if len(entries) > max_entries:
        print(f"{prefix}    ... and {len(entries) - max_entries} more")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lumiere_dir", required=True, type=Path)
    parser.add_argument("--n_patients", type=int, default=3, help="How many patient folders to print in full")
    args = parser.parse_args()

    root = args.lumiere_dir
    if not root.exists():
        print(f"ERROR: {root} does not exist.")
        return

    print(f"Top level of {root}:")
    print_tree(root, max_depth=1)

    candidates = [d for d in sorted(root.iterdir()) if d.is_dir()]
    if not candidates:
        print("\nNo subdirectories found at the top level — the real patient "
              "folders may be nested one level deeper than expected, or this "
              "is a flat file dump. Check the top-level listing above.")
        return

    print(f"\nFound {len(candidates)} top-level subdirectories. "
          f"Printing full structure of the first {min(args.n_patients, len(candidates))}:\n")

    for d in candidates[: args.n_patients]:
        print(f"=== {d.name} ===")
        print_tree(d, max_depth=4)
        print()

    print(
        "What to check against configs/lumiere_modality_patterns.json:\n"
        "  1. Is each patient a separate folder, and is each visit/timepoint a\n"
        "     separate subfolder under it (e.g. something week- or date-based)?\n"
        "  2. What do the four-modality filenames actually contain — 't1'/'ct1',\n"
        "     't1c', 't2', 'flair'? Case-sensitive or not?\n"
        "  3. Where do the DeepBraTumIA / HD-GLIO-AUTO automated segmentation\n"
        "     masks live — per-visit, or in a separate top-level folder?\n"
        "  4. Is there a CSV/JSON with the RANO expert ratings, and where?\n"
        "If build_lumiere_index.py's patterns don't match what you see here,\n"
        "edit configs/lumiere_modality_patterns.json (not the script) to fix them."
    )


if __name__ == "__main__":
    main()
