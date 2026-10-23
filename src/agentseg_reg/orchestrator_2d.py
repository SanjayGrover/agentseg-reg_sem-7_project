"""
Orchestrator2D — the parallel 2D track's orchestrator.

This is a thin subclass of Orchestrator (orchestrator.py is NOT modified —
the 3D track stays byte-for-byte unchanged). The only difference is that the
segmentation agent is swapped for the native nnU-Net 2d configuration. Every
other part of the six-agent flow — Triage -> Registration -> Segmentation ->
Verification (retry loop, max 2) -> Growth Quantification -> Reporting, the
per-visit retry loop in _run_visit_agents, and the per-patient loop in
run_patient — is inherited unchanged from Orchestrator.

See docs/2d_track.md for how to train and run the 2D track.
"""
from __future__ import annotations

import logging

from .agents.segmentation_2d import SegmentationAgent2D
from .orchestrator import Orchestrator

logger = logging.getLogger("orchestrator_2d")


class Orchestrator2D(Orchestrator):
    """2D track orchestrator: identical six-agent flow as Orchestrator, but
    swaps the segmentation agent for the native nnU-Net 2d configuration.

    The swap happens in __init__: super().__init__() wires triage /
    registration / verification / growth / reporting exactly as the 3D
    orchestrator does (and also creates a 3D SegmentationAgent, which is then
    discarded when this line overwrites self.segmentation — it never runs,
    because all nnU-Net/torch loading is lazy inside run()). Only the
    segmentation model differs between the two tracks.

    SegmentationAgent2D keeps `name = "segmentation"` (the same identity as
    the 3D agent), so it is a transparent drop-in for the retry loop
    (orchestrator.py), verification (verification.py reads
    ctx.results.get("segmentation")), and growth quantification — all keyed
    on the agent name "segmentation" and the volume_wt_mm3 / volume_tc_mm3 /
    volume_et_mm3 metric keys plus the seg_mask artifact. See docs/2d_track.md.
    """

    def __init__(self, report_dir: str = "./reports"):
        super().__init__(report_dir=report_dir)
        self.segmentation = SegmentationAgent2D()
