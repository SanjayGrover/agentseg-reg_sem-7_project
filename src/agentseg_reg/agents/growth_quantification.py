"""
Agent 5: Growth Quantification.

Phase 2: Real longitudinal volume timeline + RANO-proxy classification.

For each visit that has a usable segmentation (either from the SegmentationAgent
or, as a fallback, from the LUMIERE ground-truth seg file at visit.seg), computes
WT / TC / ET volumes in mm³ and assigns a RANO-proxy class based on WT volume
relative to the patient's baseline.

LUMIERE label convention (confirmed in convert_lumiere_to_nnunet.py):
  0 = background
  1 = necrotic core / non-enhancing tumour (NCR/NET) — part of TC
  2 = peritumoral oedema — WT outer ring
  3 = GD-enhancing tumour (ET)
  WT = labels 1+2+3   (np.isin(mask, [1, 2, 3]))
  TC = labels 1+3     (np.isin(mask, [1, 3]))
  ET = label 3        (mask == 3)

RANO-proxy (volume-based, first-implementation baseline-relative rules):
  BASELINE    — the first (baseline) visit
  PROGRESSION — WT increase ≥ 25% vs. baseline WT
  RESPONSE    — WT decrease ≥ 50% vs. baseline WT
  STABLE      — otherwise

A matplotlib volume-timeline PNG is saved to:
  reports/<patient_id>_growth_timeline.png
"""
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from .base import AgentResult, AgentStatus, PatientAgent, PatientContext

logger = logging.getLogger(__name__)

# ── RANO status colour mapping ────────────────────────────────────────────────
_RANO_COLORS = {
    "BASELINE":    "blue",
    "RESPONSE":    "green",
    "STABLE":      "yellow",
    "PROGRESSION": "red",
}


def _compute_volumes(seg_path: str) -> dict | None:
    """Load a segmentation NIfTI and return WT/TC/ET volumes in mm³.

    Uses the LUMIERE label convention:
      WT = np.isin(mask, [1, 2, 3])
      TC = np.isin(mask, [1, 3])
      ET = (mask == 3)

    Returns None on failure (logs a warning).
    """
    try:
        img = nib.load(seg_path)
        mask = np.asarray(img.dataobj)
        vox = float(np.prod(img.header.get_zooms()[:3]))
        wt = np.isin(mask, [1, 2, 3])
        tc = np.isin(mask, [1, 3])
        et = mask == 3
        return {
            "wt_vol_mm3": float(np.sum(wt) * vox),
            "tc_vol_mm3": float(np.sum(tc) * vox),
            "et_vol_mm3": float(np.sum(et) * vox),
        }
    except Exception as e:
        logger.warning("Could not compute volumes from %s: %s", seg_path, e)
        return None


def _rano_class(wt_vol: float, baseline_wt: float, is_baseline: bool) -> str:
    """RANO-proxy classification (baseline-relative, first-implementation rules).

    Args:
        wt_vol:       WT volume at this visit (mm³).
        baseline_wt:  WT volume at the baseline visit (mm³).
        is_baseline:  True only for the very first visit.

    Returns one of: "BASELINE", "PROGRESSION", "RESPONSE", "STABLE".
    """
    if is_baseline:
        return "BASELINE"
    # Baseline volume 0 → percent change undefined; caller should handle this,
    # but guard here too just in case.
    if baseline_wt <= 0:
        return "STABLE"
    pct_change = (wt_vol - baseline_wt) / baseline_wt  # positive = growth
    if pct_change >= 0.25:
        return "PROGRESSION"
    if pct_change <= -0.50:
        return "RESPONSE"
    return "STABLE"


def _find_workspace(anchor: Path) -> Path:
    """Walk up from *anchor* to find a directory that looks like the repo root
    (has both ``data/`` and ``src/``). Falls back to cwd."""
    for parent in anchor.parents:
        if (parent / "data").exists() and (parent / "src").exists():
            return parent
    return Path.cwd()


class GrowthQuantificationAgent(PatientAgent):
    name = "growth_quantification"

    def run_patient(self, ctx: PatientContext) -> AgentResult:
        # ── Build a timeline from all visits that have a usable seg ───────────
        timeline: list[dict] = []
        for visit in ctx.visits:
            seg_path: str | None = None

            # Primary: SegmentationAgent output (OK status + volume metrics)
            seg_result = ctx.per_visit_results.get(visit.visit_id, {}).get("segmentation")
            if (
                seg_result is not None
                and seg_result.status == AgentStatus.OK
                and seg_result.metrics.get("volume_wt_mm3") is not None
            ):
                # Volumes already computed — re-use them directly
                timeline.append({
                    "visit_id": visit.visit_id,
                    "week":     visit.week,
                    "wt_vol_mm3": float(seg_result.metrics["volume_wt_mm3"]),
                    "tc_vol_mm3": float(seg_result.metrics.get("volume_tc_mm3", 0.0)),
                    "et_vol_mm3": float(seg_result.metrics.get("volume_et_mm3", 0.0)),
                })
                continue

            # Fallback: LUMIERE ground-truth seg file
            if visit.seg:
                seg_path = visit.seg

            if not seg_path or not Path(seg_path).exists():
                logger.debug(
                    "%s / %s: no usable segmentation — skipping.",
                    ctx.patient_id, visit.visit_id,
                )
                continue

            vols = _compute_volumes(seg_path)
            if vols is not None:
                timeline.append({
                    "visit_id": visit.visit_id,
                    "week":     visit.week,
                    **vols,
                })

        # ── Guard: need at least 2 visits to build a meaningful timeline ──────
        if len(timeline) < 2:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=(
                    f"{ctx.patient_id}: fewer than 2 visits have usable volume data "
                    f"({len(timeline)} found across {len(ctx.visits)} total visits). "
                    "Cannot build a growth timeline."
                ),
                metrics={"n_visits_with_data": float(len(timeline))},
            )

        # Sort by week (None weeks sort last, then by index)
        timeline.sort(
            key=lambda x: (x["week"] is None, x["week"] if x["week"] is not None else 0)
        )

        # ── RANO classification — baseline-relative ───────────────────────────
        baseline_wt = timeline[0]["wt_vol_mm3"]

        if baseline_wt <= 0:
            logger.warning(
                "%s: baseline WT volume is 0 — RANO percent change is undefined. "
                "Marking all follow-up visits as STABLE.",
                ctx.patient_id,
            )

        rano_classes: list[str] = []
        for i, entry in enumerate(timeline):
            rc = _rano_class(entry["wt_vol_mm3"], baseline_wt, is_baseline=(i == 0))
            rano_classes.append(rc)

        # ── Generate volume timeline plot ─────────────────────────────────────
        workspace = _find_workspace(Path(__file__).resolve())
        plot_dir = workspace / "reports"
        plot_dir.mkdir(parents=True, exist_ok=True)
        plot_path = str(plot_dir / f"{ctx.patient_id}_growth_timeline.png")

        try:
            plt.switch_backend("Agg")

            weeks = [
                e["week"] if e["week"] is not None else i
                for i, e in enumerate(timeline)
            ]
            wt_vols = [e["wt_vol_mm3"] for e in timeline]
            tc_vols = [e["tc_vol_mm3"] for e in timeline]
            et_vols = [e["et_vol_mm3"] for e in timeline]

            fig, ax = plt.subplots(figsize=(10, 5))

            # Plot WT line with colour-coded scatter points per RANO status
            ax.plot(weeks, wt_vols, "-", color="blue", linewidth=1.5, alpha=0.6,
                    label="Whole Tumor (WT)")
            ax.plot(weeks, tc_vols, "--", color="orange", linewidth=1.2, alpha=0.6,
                    label="Tumor Core (TC)")
            ax.plot(weeks, et_vols, ":", color="purple", linewidth=1.2, alpha=0.6,
                    label="Enhancing Tumor (ET)")

            # Colour-coded markers for WT volume, one per RANO status so they
            # appear in the legend exactly once each.
            plotted_labels: set[str] = set()
            for wk, wt, rc in zip(weeks, wt_vols, rano_classes):
                color = _RANO_COLORS.get(rc, "gray")
                label = rc if rc not in plotted_labels else None
                ax.scatter(wk, wt, color=color, zorder=5, s=60, label=label)
                plotted_labels.add(rc)

            ax.set_xlabel("Week")
            ax.set_ylabel("Volume (mm³)")
            ax.set_title(f"{ctx.patient_id} — Tumor Volume Timeline")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(plot_path, dpi=150)
            plt.close(fig)

        except Exception as e:
            logger.warning("%s: could not generate volume plot: %s", ctx.patient_id, e)
            plot_path = None

        # ── Flat summary metrics (plan contract) ──────────────────────────────
        final_wt = timeline[-1]["wt_vol_mm3"]
        if baseline_wt > 0:
            wt_change_pct = (final_wt - baseline_wt) / baseline_wt * 100.0
        else:
            wt_change_pct = 0.0

        flat_metrics: dict[str, float | str] = {
            "n_visits_with_data": float(len(timeline)),
            "baseline_wt_mm3":   baseline_wt,
            "final_wt_mm3":      final_wt,
            "wt_change_pct":     wt_change_pct,
            "rano_final_visit":  rano_classes[-1],
        }

        artifacts: dict[str, str] = {}
        if plot_path and Path(plot_path).exists():
            artifacts["volume_timeline_plot"] = plot_path

        return AgentResult(
            status=AgentStatus.OK,
            message=(
                f"{ctx.patient_id}: growth quantification complete. "
                f"{len(timeline)}/{len(ctx.visits)} visits had usable masks. "
                f"Final RANO: {rano_classes[-1]}. "
                f"WT change: {wt_change_pct:+.1f}%."
            ),
            metrics=flat_metrics,
            artifacts=artifacts,
        )
