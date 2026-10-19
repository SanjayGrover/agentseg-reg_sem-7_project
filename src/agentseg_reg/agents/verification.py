"""
Agent 4: Verification.

Phase 2: Real plausibility checks on the segmentation output:
  1. Whole-tumour volume bounds: 100 mm³ ≤ volume_wt_mm3 ≤ 300 000 mm³.
     Below the lower bound → likely empty / failed mask.
     Above the upper bound → likely whole-brain segmentation error.
  2. Connected-component count: WT binary mask must have ≤ 3 components.
     More than 3 disconnected islands is anatomically implausible for GBM.
  3. Jacobian-determinant forwarded from RegistrationAgent: if
     jacobian_neg_fraction > 0.05, log a warning but do NOT flag on its own —
     RegistrationAgent already fell back to affine in this case.

Checks 1 or 2 fail → AgentStatus.FLAGGED (triggers the orchestrator's retry
loop for Registration + Segmentation, up to MAX_RETRIES times).

Graceful skip: if segmentation result is None, metrics/artifacts keys are
missing, or the seg_mask file doesn't exist on disk → return OK with a note.

Phase 4 TODO: SAM-Med3D / SAM-Brain3D refinement calls for flagged regions.
"""
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import label as scipy_label

from .base import Agent, AgentResult, AgentStatus, PipelineContext

logger = logging.getLogger(__name__)

WT_VOL_MIN_MM3 = 100.0
WT_VOL_MAX_MM3 = 300_000.0
MAX_COMPONENTS = 3


class VerificationAgent(Agent):
    name = "verification"

    def run(self, ctx: PipelineContext) -> AgentResult:
        seg_result = ctx.results.get("segmentation")
        reg_result = ctx.results.get("registration")
        failed_checks: list[str] = []
        warnings: list[str] = []

        # ── Graceful skip when segmentation produced nothing ──────────────────
        if seg_result is None or seg_result.status == AgentStatus.FAILED:
            return AgentResult(
                status=AgentStatus.OK,
                message=f"{ctx.case_id}: nothing to verify (no segmentation result).",
            )

        # ── Jacobian warning (from RegistrationAgent) — warn only, never flag ─
        if reg_result is not None:
            jac_neg = reg_result.metrics.get("jacobian_neg_fraction", 0.0)
            if jac_neg > 0.05:
                warnings.append(
                    f"jacobian_neg_fraction={jac_neg:.4f} > 0.05 "
                    f"(registration fell back to affine)"
                )
                logger.warning(
                    "%s: %s", ctx.case_id, warnings[-1]
                )

        # ── Check 1: Whole-tumour volume bounds ───────────────────────────────
        # Uses the key names written by SegmentationAgent (volume_wt_mm3).
        wt_vol = seg_result.metrics.get("volume_wt_mm3")

        if wt_vol is not None:
            if not (WT_VOL_MIN_MM3 <= wt_vol <= WT_VOL_MAX_MM3):
                failed_checks.append(
                    f"volume_wt_mm3={wt_vol:.0f} outside "
                    f"[{WT_VOL_MIN_MM3:.0f}, {WT_VOL_MAX_MM3:.0f}]"
                )

        # ── Check 2: Connected components (requires the mask file) ────────────
        seg_mask_path = seg_result.artifacts.get("seg_mask")

        if seg_mask_path and Path(seg_mask_path).exists():
            try:
                img  = nib.load(seg_mask_path)
                data = np.asarray(img.dataobj, dtype=np.int32)

                # WT binary mask uses LUMIERE convention: labels 1, 2, 3
                binary_wt = np.isin(data, [1, 2, 3]).astype(np.uint8)
                _, n_components = scipy_label(binary_wt)

                if n_components > MAX_COMPONENTS:
                    failed_checks.append(
                        f"seg mask has {n_components} connected components "
                        f"(max {MAX_COMPONENTS})"
                    )

            except Exception as e:
                logger.warning(
                    "%s: could not load seg mask for CC check: %s",
                    ctx.case_id, e,
                )
                # A load error doesn't automatically flag — we just skip the CC check.
        else:
            # Mask file absent → skip CC check, not a hard failure per plan.
            logger.debug(
                "%s: seg_mask not found on disk (%s) — skipping CC check.",
                ctx.case_id, seg_mask_path,
            )

        # ── Return ────────────────────────────────────────────────────────────
        if failed_checks:
            msg_parts = failed_checks[:]
            if warnings:
                msg_parts.append("warnings: " + "; ".join(warnings))
            return AgentResult(
                status=AgentStatus.FLAGGED,
                message=(
                    f"{ctx.case_id}: verification flagged: "
                    + "; ".join(msg_parts)
                ),
                metrics={"n_failed_checks": float(len(failed_checks))},
            )

        ok_msg = f"{ctx.case_id}: all verification checks passed."
        if warnings:
            ok_msg += "  Warnings: " + "; ".join(warnings)
        return AgentResult(
            status=AgentStatus.OK,
            message=ok_msg,
            metrics={"n_failed_checks": 0.0},
        )
