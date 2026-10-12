"""
Orchestrator — two entry points now:

  run_case(ctx)     — original Phase 1 single-scan flow. Still here, unchanged
                       behavior, for testing one visit in isolation.
  run_patient(ctx)   — new growth-tracking flow. Runs the same four-agent
                       sequence once per visit (baseline gets followup=None
                       so Registration skips it; every other visit registers
                       against the baseline), then runs Growth Quantification
                       and the patient-level Reporting once, after all visits
                       are done.

Both share _run_visit_agents(), so the per-visit retry-loop logic (the one
feedback loop in the design: Verification FLAGGED -> retry Registration) only
exists in one place.

Phase 1 (now): still plain Python control flow, not an LLM planner — see the
note in the original version of this file. That's still deliberate: validate
the deterministic retry/logging contract, including now across a whole
patient's visit list, before asking an LLM to reason about it.
"""
from __future__ import annotations

import logging

from .agents.base import (
    Agent, AgentResult, AgentStatus, PatientContext, PipelineContext, Visit,
)
from .agents.growth_quantification import GrowthQuantificationAgent
from .agents.reporting import ReportingAgent
from .agents.registration import RegistrationAgent
from .agents.segmentation import SegmentationAgent
from .agents.triage import TriageAgent
from .agents.verification import VerificationAgent

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("orchestrator")

MAX_RETRIES = 2


class Orchestrator:
    def __init__(self, report_dir: str = "./reports"):
        self.triage = TriageAgent()
        self.registration = RegistrationAgent()
        self.segmentation = SegmentationAgent()
        self.verification = VerificationAgent()
        self.growth = GrowthQuantificationAgent()
        self.reporting = ReportingAgent(out_dir=report_dir)

    def _run_step(self, agent: Agent, ctx: PipelineContext) -> None:
        logger.info(f"[{ctx.case_id}] running {agent.name} ...")
        try:
            result = agent.run(ctx)
        except NotImplementedError as e:
            logger.warning(f"[{ctx.case_id}] {agent.name} not implemented yet: {e}")
            result = AgentResult(status=AgentStatus.FAILED, message=str(e))
        ctx.results[agent.name] = result
        logger.info(f"[{ctx.case_id}] {agent.name} -> {result.status.value}: {result.message}")

    def _run_visit_agents(self, ctx: PipelineContext) -> PipelineContext:
        """Triage -> [Registration -> Segmentation -> Verification, with the
        FLAGGED retry loop] for one visit. Shared by run_case() and
        run_patient() so there's exactly one place this logic lives."""
        self._run_step(self.triage, ctx)
        if ctx.results["triage"].status == AgentStatus.FAILED:
            logger.error(f"[{ctx.case_id}] triage failed, stopping before registration/segmentation.")
            return ctx

        self._run_step(self.registration, ctx)
        self._run_step(self.segmentation, ctx)
        self._run_step(self.verification, ctx)

        retries = 0
        while ctx.results["verification"].status == AgentStatus.FLAGGED and retries < MAX_RETRIES:
            retries += 1
            ctx.retry_counts["registration"] = ctx.retry_counts.get("registration", 0) + 1
            logger.info(f"[{ctx.case_id}] verification flagged an issue — retry {retries}/{MAX_RETRIES} "
                        f"of registration (Phase 4: verification should choose which step to retry).")
            self._run_step(self.registration, ctx)
            self._run_step(self.segmentation, ctx)
            self._run_step(self.verification, ctx)

        return ctx

    def run_case(self, ctx: PipelineContext) -> PipelineContext:
        """Original Phase 1 entry point — one visit, standalone. Still calls
        the reporting agent itself, unlike run_patient() which defers
        reporting until the whole patient's visits are done."""
        ctx = self._run_visit_agents(ctx)
        self._run_step(self.reporting, ctx)
        return ctx

    def run_patient(self, ctx: PatientContext) -> PatientContext:
        baseline = ctx.baseline
        logger.info(f"[{ctx.patient_id}] starting growth-tracking run: "
                    f"{len(ctx.visits)} visits, baseline={baseline.visit_id}")

        baseline_modalities = {"t1": baseline.t1, "t1c": baseline.t1c, "t2": baseline.t2, "flair": baseline.flair}

        for visit in ctx.visits:
            is_baseline = visit.visit_id == baseline.visit_id
            visit_modalities = {"t1": visit.t1, "t1c": visit.t1c, "t2": visit.t2, "flair": visit.flair}
            visit_ctx = PipelineContext(
                case_id=f"{ctx.patient_id}_{visit.visit_id}",
                baseline_scan_dir=baseline.visit_dir,
                followup_scan_dir=None if is_baseline else visit.visit_dir,
                # Mirrors *_scan_dir's own semantics exactly: baseline_modalities is
                # always the patient's baseline visit, constant across every visit_ctx;
                # followup_modalities is None when this IS the baseline, else this
                # visit's own paths. TriageAgent/SegmentationAgent read "whichever of
                # the two represents the scan actually being processed this round" —
                # see TriageAgent._check_resolved_paths.
                baseline_modalities=baseline_modalities,
                followup_modalities=None if is_baseline else visit_modalities,
            )
            visit_ctx = self._run_visit_agents(visit_ctx)
            ctx.per_visit_results[visit.visit_id] = visit_ctx.results

        logger.info(f"[{ctx.patient_id}] all visits done, running growth quantification ...")
        try:
            ctx.growth_result = self.growth.run_patient(ctx)
        except NotImplementedError as e:
            logger.warning(f"[{ctx.patient_id}] growth quantification not implemented yet: {e}")
            ctx.growth_result = AgentResult(status=AgentStatus.FAILED, message=str(e))
        logger.info(f"[{ctx.patient_id}] growth -> {ctx.growth_result.status.value}: {ctx.growth_result.message}")

        ctx.report_result = self.reporting.run_patient(ctx)
        logger.info(f"[{ctx.patient_id}] {ctx.report_result.message}")

        return ctx
