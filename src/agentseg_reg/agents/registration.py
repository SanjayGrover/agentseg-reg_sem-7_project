"""
Agent 2: Registration.

Phase 1 (now): stub — if there's no follow-up scan, skips cleanly (OK, no-op).
If there is one, returns FAILED with a clear "not implemented" message rather
than pretending to register anything.

Phase 3 TODO (per the project timeline):
  - Wire in a deformable registration backbone (VoxelMorph-style or the
    ConvUNet-DIR pattern from the literature review) run on baseline vs.
    follow-up.
  - Compute the Jacobian determinant of the resulting deformation field as
    the self-check metric this agent reports — a negative/near-zero minimum
    Jacobian means physically implausible folding, which is exactly what
    should set AgentStatus.FLAGGED and trigger the Verification agent's
    retry loop back to this agent.
"""
from .base import Agent, AgentResult, AgentStatus, PipelineContext


class RegistrationAgent(Agent):
    name = "registration"

    def run(self, ctx: PipelineContext) -> AgentResult:
        if ctx.followup_scan_dir is None:
            return AgentResult(
                status=AgentStatus.OK,
                message=f"{ctx.case_id}: no follow-up scan provided — registration skipped (single-timepoint case).",
            )

        # TODO Phase 3: real deformable registration + Jacobian-determinant self-check.
        return AgentResult(
            status=AgentStatus.FAILED,
            message=f"{ctx.case_id}: follow-up scan provided but registration backbone "
                    f"is not implemented yet — Phase 3.",
        )
