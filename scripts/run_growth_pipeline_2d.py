"""
2D track: runs the growth-tracking pipeline (Triage -> Registration ->
Segmentation -> Verification per visit, then Growth Quantification ->
Reporting per patient) over patients loaded from lumiere_index.json, using
the native nnU-Net 2d segmentation model instead of 3d_fullres.

This is an ADDITIVE parallel track — scripts/run_growth_pipeline.py (the 3D
entry point) is untouched. The only difference from it is the orchestrator:
Orchestrator2D swaps in SegmentationAgent2D, which loads the nnU-Net 2d
checkpoint from nnUNet_results/Dataset002_LUMIEREBaseline/
nnUNetTrainer__nnUNetPlans__2d/fold_0/. See docs/2d_track.md.

Usage:
    # One patient, for debugging:
    python scripts/run_growth_pipeline_2d.py --index data/lumiere_index.json --patient_id Patient-001

    # First N patients from the cohort:
    python scripts/run_growth_pipeline_2d.py --index data/lumiere_index.json --limit 5

    # Whole cohort (slow once Segmentation is real — start with --limit):
    python scripts/run_growth_pipeline_2d.py --index data/lumiere_index.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentseg_reg import load_patient, load_patients
from agentseg_reg.orchestrator_2d import Orchestrator2D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True, help="Path to lumiere_index.json")
    parser.add_argument("--patient_id", default=None, help="Run just this one patient")
    parser.add_argument("--limit", type=int, default=None, help="Run at most this many patients")
    parser.add_argument("--report_dir", default="./reports")
    args = parser.parse_args()

    orchestrator = Orchestrator2D(report_dir=args.report_dir)

    if args.patient_id:
        patients = [load_patient(args.index, args.patient_id)]
    else:
        patients = load_patients(args.index)
        if args.limit:
            patients = patients[: args.limit]

    print(f"Running growth-tracking pipeline (2D track) on {len(patients)} patient(s)...\n")

    summary = []
    for patient_ctx in patients:
        result_ctx = orchestrator.run_patient(patient_ctx)
        summary.append((result_ctx.patient_id, len(result_ctx.visits), result_ctx.growth_result.status.value))

    print("\n== Summary ==")
    for patient_id, n_visits, growth_status in summary:
        print(f"  {patient_id:15s} {n_visits} visits   growth: {growth_status}")


if __name__ == "__main__":
    main()
