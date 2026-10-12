import json
from pathlib import Path

from .base import Agent, AgentResult, AgentStatus, PatientContext, PipelineContext


class ReportingAgent(Agent):
    name = "reporting"

    def __init__(self, out_dir: str = "./reports"):
        self.out_dir = Path(out_dir)

    def run(self, ctx: PipelineContext) -> AgentResult:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        report_path = self.out_dir / f"{ctx.case_id}_report.json"

        report = {
            "case_id": ctx.case_id,
            "steps": {
                name: {
                    "status": result.status.value,
                    "message": result.message,
                    "metrics": result.metrics,
                    "artifacts": result.artifacts,
                }
                for name, result in ctx.results.items()
            },
            "retry_counts": ctx.retry_counts,
        }

        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        return AgentResult(
            status=AgentStatus.OK,
            message=f"Report written to {report_path}",
            artifacts={"report": str(report_path)},
        )

    def run_patient(self, ctx: PatientContext) -> AgentResult:
        """Per-patient growth timeline report — this is the actual deliverable
        for the growth-tracking pipeline, not the per-visit run() above."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        report_path = self.out_dir / f"{ctx.patient_id}_growth_report.json"

        report = {
            "patient_id": ctx.patient_id,
            "n_visits": len(ctx.visits),
            "visits": [
                {
                    "visit_id": v.visit_id,
                    "week": v.week,
                    "is_baseline": v.visit_id == ctx.baseline.visit_id,
                    "steps": {
                        name: {
                            "status": result.status.value,
                            "message": result.message,
                            "metrics": result.metrics,
                            "artifacts": result.artifacts,
                        }
                        for name, result in ctx.per_visit_results.get(v.visit_id, {}).items()
                    },
                }
                for v in ctx.visits
            ],
            "growth": None if ctx.growth_result is None else {
                "status": ctx.growth_result.status.value,
                "message": ctx.growth_result.message,
                "metrics": ctx.growth_result.metrics,
            },
        }

        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        return AgentResult(
            status=AgentStatus.OK,
            message=f"Growth report written to {report_path}",
            artifacts={"report": str(report_path)},
        )
