"""
Base class every agent in the pipeline implements. Deliberately minimal for
Phase 1: the point right now is proving the orchestrator can call five agents
in sequence, pass state between them, and act on a failure — not that any
agent does real segmentation/registration work yet.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AgentStatus(Enum):
    OK = "ok"
    FAILED = "failed"
    FLAGGED = "flagged"  # ran, but wants a retry/refinement (e.g. Verification -> Registration)


@dataclass
class AgentResult:
    status: AgentStatus
    message: str = ""
    # Free-form metrics the orchestrator/report can read without touching raw data,
    # e.g. {"dice_wt": 0.91, "jacobian_min": 0.02}
    metrics: dict[str, float] = field(default_factory=dict)
    # Paths to files this agent produced (masks, deformation fields, reports),
    # not their contents — keeps the orchestrator's state light.
    artifacts: dict[str, str] = field(default_factory=dict)


@dataclass
class PipelineContext:
    """Shared state passed between agents for one visit. Grows as each agent runs.

    baseline_scan_dir / followup_scan_dir + glob-based modality detection is
    the original Phase 1 path, kept for the raw-BraTS-folder case (see
    scripts/run_pipeline.py) where filenames follow the *_t1ce.nii.gz
    convention convert_to_nnunet_format.py also assumes.

    baseline_modalities / followup_modalities is the newer, preferred path
    for any source that already resolved modality->file mappings itself (the
    LUMIERE indexer does this, since filenames vary too much to guess safely
    — see build_lumiere_index.py). When these are set, TriageAgent uses them
    directly instead of re-globbing a directory. orchestrator.run_patient()
    always sets these, never the *_scan_dir glob path."""
    case_id: str
    baseline_scan_dir: str
    followup_scan_dir: str | None = None  # None if this case has no registration step
    baseline_modalities: dict[str, str] | None = None  # {"t1": path, "t1c": path, "t2": path, "flair": path}
    followup_modalities: dict[str, str] | None = None
    results: dict[str, AgentResult] = field(default_factory=dict)
    retry_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class Visit:
    """One timepoint for one patient, as read from lumiere_index.json (or any
    other longitudinal source with the same shape)."""
    visit_id: str
    visit_dir: str
    week: int | None = None
    t1: str | None = None
    t1c: str | None = None
    t2: str | None = None
    flair: str | None = None
    seg: str | None = None  # dataset-provided reference segmentation, if any — not ground truth


@dataclass
class PatientContext:
    """Shared state for one patient's full visit history. visits[0] is always
    treated as the baseline (earliest week) — build this with visits already
    sorted; PatientContext itself doesn't re-sort."""
    patient_id: str
    visits: list[Visit]
    # visit_id -> {agent_name -> AgentResult}, filled in as the orchestrator
    # runs Triage/Registration/Segmentation/Verification once per visit.
    per_visit_results: dict[str, dict[str, AgentResult]] = field(default_factory=dict)
    growth_result: AgentResult | None = None
    report_result: AgentResult | None = None

    @property
    def baseline(self) -> Visit:
        return self.visits[0]

    @property
    def followups(self) -> list[Visit]:
        return self.visits[1:]


class Agent:
    name: str = "base_agent"

    def run(self, ctx: PipelineContext) -> AgentResult:
        raise NotImplementedError(f"{self.name}.run() not implemented yet — Phase 2+ work.")


class PatientAgent:
    """Base for agents that operate on a patient's whole visit history rather
    than one visit at a time (currently just Growth Quantification). Separate
    from Agent because the signature is genuinely different — trying to force
    both into one interface would mean every per-visit agent carrying an
    unused patient-level parameter, or vice versa."""
    name: str = "base_patient_agent"

    def run_patient(self, ctx: PatientContext) -> AgentResult:
        raise NotImplementedError(f"{self.name}.run_patient() not implemented yet.")
