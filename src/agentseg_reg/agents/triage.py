"""
Agent 1: Triage / QC.

Two ways to check a visit's modalities are present, chosen automatically:
  - ctx.baseline_modalities set (LUMIERE / any pre-resolved source) -> check
    those exact paths exist. No filename guessing.
  - ctx.baseline_modalities not set (raw BraTS folder, via
    scripts/run_pipeline.py) -> fall back to globbing baseline_scan_dir for
    *_t1ce.nii.gz-style filenames, as Phase 1 originally did.

Phase 2 TODO:
  - Coarse quality score (e.g. SNR estimate, skull-stripping check)
  - Decide which downstream config to route to (standard vs. conservative,
    for lower-quality scans per the BraTS-Africa generalisation gap noted
    in the literature review)
"""
from pathlib import Path

from .base import Agent, AgentResult, AgentStatus, PipelineContext

REQUIRED_GLOB_SUFFIXES = ["t1", "t1ce", "t2", "flair"]  # raw-BraTS-folder fallback path
REQUIRED_MODALITY_KEYS = ["t1", "t1c", "t2", "flair"]   # pre-resolved-paths path (e.g. LUMIERE)


class TriageAgent(Agent):
    name = "triage"

    def run(self, ctx: PipelineContext) -> AgentResult:
        if ctx.baseline_modalities is not None:
            return self._check_resolved_paths(ctx)
        return self._check_by_globbing(ctx)

    def _check_resolved_paths(self, ctx: PipelineContext) -> AgentResult:
        # The scan actually being processed this round: a follow-up if this
        # context has one, otherwise the baseline itself (see the comment in
        # orchestrator.run_patient() where these fields are populated —
        # baseline_modalities is always the patient's constant baseline,
        # follow-up_modalities is this specific visit when it isn't the
        # baseline). Triage checks that scan's completeness, not the
        # registration target's — the target was already validated in its
        # own visit_ctx when it was the baseline.
        target = ctx.followup_modalities if ctx.followup_modalities is not None else ctx.baseline_modalities
        missing_keys = [k for k in REQUIRED_MODALITY_KEYS if not target.get(k)]
        if missing_keys:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=f"{ctx.case_id}: index has no path for modalities {missing_keys}.",
            )

        missing_files = [k for k in REQUIRED_MODALITY_KEYS if not Path(target[k]).exists()]
        if missing_files:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=f"{ctx.case_id}: indexed path(s) don't exist on disk for {missing_files} "
                        f"— index may be stale, or data moved since build_lumiere_index.py ran.",
            )

        # TODO Phase 2: replace this placeholder with a real quality score.
        return AgentResult(
            status=AgentStatus.OK,
            message=f"All 4 modalities present for {ctx.case_id} (resolved paths). "
                    f"(Quality scoring not implemented yet — Phase 2.)",
            metrics={"quality_score": 1.0},
        )

    def _check_by_globbing(self, ctx: PipelineContext) -> AgentResult:
        scan_dir = Path(ctx.baseline_scan_dir)
        missing = [s for s in REQUIRED_GLOB_SUFFIXES if not list(scan_dir.glob(f"*{s}.nii.gz"))]

        if missing:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=f"Missing modalities for {ctx.case_id}: {missing}",
            )

        # TODO Phase 2: replace this placeholder with a real quality score.
        return AgentResult(
            status=AgentStatus.OK,
            message=f"All 4 modalities present for {ctx.case_id} (globbed). "
                    f"(Quality scoring not implemented yet — Phase 2.)",
            metrics={"quality_score": 1.0},
        )
