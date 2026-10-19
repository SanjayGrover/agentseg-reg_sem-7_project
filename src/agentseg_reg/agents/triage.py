"""
Agent 1: Triage / QC.

Two ways to check a visit's modalities are present, chosen automatically:
  - ctx.baseline_modalities set (LUMIERE / any pre-resolved source) -> check
    those exact paths exist. No filename guessing.
  - ctx.baseline_modalities not set (raw BraTS folder, via
    scripts/run_pipeline.py) -> fall back to globbing baseline_scan_dir for
    *_t1ce.nii.gz-style filenames, as Phase 1 originally did.

Phase 2: Added _compute_quality_metrics() helper that estimates SNR from the
T1c volume.  SNR < 2.0 causes FAILED with a clear message; otherwise a
quality_score in [0,1] is included in the returned metrics.
"""
import logging
import os
from pathlib import Path

import nibabel as nib
import numpy as np

from .base import Agent, AgentResult, AgentStatus, PipelineContext

logger = logging.getLogger(__name__)

REQUIRED_GLOB_SUFFIXES = ["t1", "t1ce", "t2", "flair"]  # raw-BraTS-folder fallback path
REQUIRED_MODALITY_KEYS = ["t1", "t1c", "t2", "flair"]   # pre-resolved-paths path (e.g. LUMIERE)


class TriageAgent(Agent):
    name = "triage"

    def run(self, ctx: PipelineContext) -> AgentResult:
        if ctx.baseline_modalities is not None:
            return self._check_resolved_paths(ctx)
        return self._check_by_globbing(ctx)

    # ── Quality-metrics helper ────────────────────────────────────────────────

    def _compute_quality_metrics(self, t1c_path: str) -> dict[str, float]:
        """Compute SNR-based quality metrics from a T1c volume.

        Returns a dict with ``snr``, ``quality_score``, and ``brain_mask_used``.
        Never raises — catches IOError / value errors internally and returns
        ``{"snr": 0.0, "quality_score": 0.0, "brain_mask_used": 0.0}`` on failure
        so the caller can decide whether to abort.
        """
        try:
            data = nib.load(t1c_path).get_fdata(dtype=np.float32)
            t1c_dir = os.path.dirname(os.path.abspath(t1c_path))

            # Look for brain_mask.nii OR brain_mask.nii.gz in the same directory
            # as the T1c. If found, use it as the signal region mask instead of
            # the percentile heuristic.
            brain_mask_path = os.path.join(t1c_dir, "brain_mask.nii")
            if not os.path.exists(brain_mask_path):
                brain_mask_path = os.path.join(t1c_dir, "brain_mask.nii.gz")
            has_brain_mask = os.path.exists(brain_mask_path)

            if has_brain_mask:
                mask_data = nib.load(brain_mask_path).get_fdata()
                signal_region = data[mask_data > 0]
            else:
                # Brain signal region: voxels with intensity > 5th percentile of
                # non-zero voxels (avoids skull-strip artefacts at the boundary).
                nonzero_voxels = data[data > 0]
                if nonzero_voxels.size == 0:
                    return {"snr": 0.0, "quality_score": 0.0, "brain_mask_used": 0.0}
                threshold = float(np.percentile(nonzero_voxels, 5))
                signal_region = data[data > threshold]

            # Noise estimate: 10×10×10 corner patch (background air)
            bg_patch = data[:10, :10, :10].flatten()
            bg_std = float(np.std(bg_patch))
            if bg_std < 1e-6:
                bg_std = 1e-6

            mean_signal = float(np.mean(signal_region)) if signal_region.size > 0 else 0.0
            snr = mean_signal / bg_std

            # Logistic-like mapping: SNR 20 -> 0.5, SNR 40 -> 0.67, bounded [0,1]
            quality_score = float(snr / (snr + 20.0))

            return {
                "snr": float(snr),
                "quality_score": quality_score,
                "brain_mask_used": 1.0 if has_brain_mask else 0.0,
            }

        except Exception as e:
            logger.warning(f"quality metrics failed for {t1c_path}: {e}")
            return {"snr": 0.0, "quality_score": 0.0, "brain_mask_used": 0.0}

    # ── Pre-resolved path check (LUMIERE / orchestrator.run_patient path) ─────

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

        # Quality metrics
        t1c_path = target.get("t1c") or target.get("t1ce", "")
        metrics = (
            self._compute_quality_metrics(t1c_path)
            if t1c_path
            else {"quality_score": 1.0}
        )

        if "snr" in metrics and metrics["snr"] < 2.0:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=(
                    f"{ctx.case_id}: SNR={metrics['snr']:.1f} below threshold (< 2.0) "
                    f"- possible corrupted scan"
                ),
                metrics=metrics,
            )

        return AgentResult(
            status=AgentStatus.OK,
            message=(
                f"{ctx.case_id}: all 4 modalities present, "
                f"quality_score={metrics.get('quality_score', 1.0):.3f}"
            ),
            metrics=metrics,
        )

    # ── Glob-based check (raw BraTS folder path) ──────────────────────────────

    def _check_by_globbing(self, ctx: PipelineContext) -> AgentResult:
        scan_dir = Path(ctx.baseline_scan_dir)
        missing = [s for s in REQUIRED_GLOB_SUFFIXES if not list(scan_dir.glob(f"*{s}.nii.gz"))]

        if missing:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=f"Missing modalities for {ctx.case_id}: {missing}",
            )

        # Find T1c file for quality metrics — try t1ce, t1c, then ct1 patterns
        # (LUMIERE uses ct1_skull_strip.nii, caught by the *ct1*.nii glob).
        t1ce_files = (
            list(scan_dir.glob("*t1ce.nii.gz"))
            or list(scan_dir.glob("*t1c.nii.gz"))
            or list(scan_dir.glob("*ct1*.nii"))
        )
        if not t1ce_files:
            # No T1c-like file found — skip quality scoring. Don't fail just
            # because the glob found no T1c (the modality check above already
            # would have caught a missing t1ce).
            return AgentResult(
                status=AgentStatus.OK,
                message=(
                    f"{ctx.case_id}: all 4 modalities present, "
                    f"no T1c file found for quality scoring, quality_score=1.0"
                ),
                metrics={"quality_score": 1.0},
            )

        metrics = self._compute_quality_metrics(str(t1ce_files[0]))

        if "snr" in metrics and metrics["snr"] < 2.0:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=(
                    f"{ctx.case_id}: SNR={metrics['snr']:.1f} below threshold (< 2.0) "
                    f"- possible corrupted scan"
                ),
                metrics=metrics,
            )

        return AgentResult(
            status=AgentStatus.OK,
            message=(
                f"{ctx.case_id}: all 4 modalities present, "
                f"quality_score={metrics.get('quality_score', 1.0):.3f}"
            ),
            metrics=metrics,
        )
