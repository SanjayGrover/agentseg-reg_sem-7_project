"""
Agent 5 (new): Growth Quantification.

Runs once per patient, after all of that patient's visits have been through
Triage -> Registration -> Segmentation -> Verification. Reads back only the
Segmentation agent's per-region volumes from each visit — never raw voxels —
and computes:
  - absolute + percent volume change per region (WT/TC/ET), visit-over-visit
    and vs. baseline
  - a RANO-style progression call per follow-up visit (Tier 2, see the
    literature review's growth-tracking recommendation): >=25% increase in
    the sum of perpendicular tumor diameters, or a new lesion (a connected
    component in a follow-up mask with no corresponding component near the
    same location in the baseline mask), counts as progression.

Phase 1 (now): stub. Segmentation isn't real yet (see segmentation.py), so
there's nothing to compute growth from. This agent's job right now is just
to prove it gets called once per patient, after all visits, with the right
data — not to produce a real number.

Phase 4/5 TODO (once Segmentation + Verification are real):
  - Pull each visit's per-region voxel count from
    ctx.per_visit_results[visit_id]["segmentation"].metrics (e.g.
    "volume_wt_ml", "volume_tc_ml", "volume_et_ml" — define this contract
    when Segmentation agent is implemented, so this agent isn't guessing).
  - Implement the RANO sum-of-diameters rule and the new-lesion check
    (connected-component analysis comparing follow-up mask to baseline mask,
    not just a volume threshold).
  - Decide what "no segmentation available for this visit" should do to the
    growth timeline (skip the visit vs. flag the whole patient) — currently
    this stub always returns OK even if every visit's segmentation failed,
    which is intentionally wrong for Phase 5 to fix, not something to trust
    as-is.
"""
from .base import AgentResult, AgentStatus, PatientAgent, PatientContext


class GrowthQuantificationAgent(PatientAgent):
    name = "growth_quantification"

    def run_patient(self, ctx: PatientContext) -> AgentResult:
        n_visits = len(ctx.visits)
        n_with_seg_result = sum(
            1 for v in ctx.visits
            if ctx.per_visit_results.get(v.visit_id, {}).get("segmentation") is not None
        )

        # TODO Phase 4/5: replace this with the real per-region volume timeline
        # and RANO-style classification described above.
        return AgentResult(
            status=AgentStatus.OK,
            message=f"{ctx.patient_id}: growth quantification is a stub — "
                    f"{n_visits} visits seen, {n_with_seg_result} had a segmentation result "
                    f"(real or not) to read. No volumes computed yet (Phase 4/5).",
            metrics={"n_visits": n_visits, "n_visits_with_segmentation": n_with_seg_result},
        )
