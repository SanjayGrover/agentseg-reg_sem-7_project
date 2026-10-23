"""
2D track: entry point that proves the five-agent pipeline wires together
end-to-end using the native nnU-Net 2d segmentation model instead of
3d_fullres.

This is an ADDITIVE parallel track — scripts/run_pipeline.py (the 3D entry
point) is untouched. The only difference from it is the orchestrator:
Orchestrator2D swaps in SegmentationAgent2D, which loads the nnU-Net 2d
checkpoint. See docs/2d_track.md.

In Phase 1, this exercises the orchestrator's control flow and logging —
Triage will pass (if modality files exist), Registration/Segmentation will
report FAILED/NotImplementedError cleanly, and Reporting will still write a
JSON report capturing that. That's the expected, useful output of this phase.

Usage:
    python scripts/run_pipeline_2d.py --case_id BraTS20_Training_001 \
        --baseline_dir data/raw/BraTS20_Training_001 \
        [--followup_dir <path>]  # omit for a single-timepoint case
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentseg_reg.agents.base import PipelineContext
from agentseg_reg.orchestrator_2d import Orchestrator2D


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case_id", required=True)
    parser.add_argument("--baseline_dir", required=True)
    parser.add_argument("--followup_dir", default=None)
    parser.add_argument("--report_dir", default="./reports")
    args = parser.parse_args()

    ctx = PipelineContext(
        case_id=args.case_id,
        baseline_scan_dir=args.baseline_dir,
        followup_scan_dir=args.followup_dir,
    )

    orchestrator = Orchestrator2D(report_dir=args.report_dir)
    ctx = orchestrator.run_case(ctx)

    print("\n== Summary ==")
    for name, result in ctx.results.items():
        print(f"  {name:14s} {result.status.value:8s} {result.message}")


if __name__ == "__main__":
    main()
