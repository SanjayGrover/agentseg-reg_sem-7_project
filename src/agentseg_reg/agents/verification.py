"""
Agent 4: Verification / Refinement — the agent that makes this "agentic"
rather than just a fixed pipeline with steps (see the project's black-box
walkthrough: this is where disproportionate design/evaluation effort should go).

Phase 1 (now): stub that always returns OK — there's no segmentation output to
check yet.

Phase 4 TODO:
  - Read the Segmentation agent's per-region confidence + plausibility checks
    (disconnected components, volume outliers vs. expected range).
  - For flagged regions only, call a promptable foundation model
    (SAM-Med3D / SAM-Brain3D) with auto-derived point/box prompts to correct
    just that region — not the whole volume.
  - If the Registration agent's Jacobian-determinant check failed, this is
    the agent that should set AgentStatus.FLAGGED and tell the orchestrator
    to retry Registration (see orchestrator.py's retry loop) rather than
    silently proceeding to Segmentation on a bad alignment.
"""
from .base import Agent, AgentResult, AgentStatus, PipelineContext


class VerificationAgent(Agent):
    name = "verification"

    def run(self, ctx: PipelineContext) -> AgentResult:
        seg_result = ctx.results.get("segmentation")
        reg_result = ctx.results.get("registration")

        # TODO Phase 4: real plausibility checks + SAM-Med3D refinement calls.
        # Placeholder logic below only demonstrates the FLAGGED/retry contract
        # the orchestrator expects — it doesn't inspect real masks yet.
        if reg_result is not None and reg_result.status == AgentStatus.FAILED:
            return AgentResult(
                status=AgentStatus.FLAGGED,
                message=f"{ctx.case_id}: registration failed upstream — flagging for retry "
                        f"(placeholder logic; not a real plausibility check yet).",
            )

        if seg_result is None:
            return AgentResult(
                status=AgentStatus.OK,
                message=f"{ctx.case_id}: nothing to verify yet (segmentation didn't run).",
            )

        return AgentResult(
            status=AgentStatus.OK,
            message=f"{ctx.case_id}: verification is a stub — no real plausibility "
                    f"checks implemented yet (Phase 4).",
        )
