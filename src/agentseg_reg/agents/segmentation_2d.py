"""
Agent 3 (2D track): Segmentation.

Parallel 2D track: identical inference path to agents/segmentation.py, but
using nnU-Net v2's NATIVE 2d configuration (not 3d_fullres). This is an
ADDITIVE track — the 3D SegmentationAgent is left untouched. The two agents
share the same `name = "segmentation"` so each is a transparent drop-in for
the orchestrator, verification, and growth-quantification agents; only one
orchestrator instance (3D or 2D) runs per process.

nnU-Net already planned the 2d configuration for Dataset002_LUMIEREBaseline
(the nnUNetPlans_2d preprocessed folder already exists on disk), so the 2D
track trains on the SAME dataset id 002 with no new preprocessing — see
docs/2d_track.md.

Phase 2: Real nnUNetPredictor inference path, protected by a checkpoint guard.
If the trained model checkpoint is not yet present (training still in progress),
the agent returns FAILED with a helpful message rather than crashing — this
allows the full pipeline (Triage, Registration, Verification, Growth) to run
and be validated before the GPU machine is available.

Once training is complete and checkpoint_best.pth exists, this agent runs
real inference without any code change.
"""
import logging
import os
from pathlib import Path

import nibabel as nib
import numpy as np

from .base import Agent, AgentResult, AgentStatus, PipelineContext

logger = logging.getLogger(__name__)

# ── nnU-Net model constants ────────────────────────────────────────────────────
DATASET_NAME  = "Dataset002_LUMIEREBaseline"
TRAINER_NAME  = "nnUNetTrainer"
PLANS_NAME    = "nnUNetPlans"
CONFIGURATION = "2d"
FOLD          = 0


class SegmentationAgent2D(Agent):
    name = "segmentation"

    def run(self, ctx: PipelineContext) -> AgentResult:
        # ── Resolve nnUNet_results directory ──────────────────────────────────
        # __file__ = src/agentseg_reg/agents/segmentation_2d.py
        # parents[3] = repo root  (agents→agentseg_reg→src→repo-root)
        _repo_root = Path(__file__).resolve().parents[3]
        _fallback  = str(_repo_root / "nnUNet_results")
        results_dir = Path(os.environ.get("nnUNet_results", _fallback))

        # ── Checkpoint guard ─────────────────────────────────────────────────
        checkpoint_path = (
            results_dir
            / DATASET_NAME
            / f"{TRAINER_NAME}__{PLANS_NAME}__{CONFIGURATION}"
            / f"fold_{FOLD}"
            / "checkpoint_best.pth"
        )
        if not checkpoint_path.exists():
            return AgentResult(
                status=AgentStatus.FAILED,
                message=(
                    f"No trained model checkpoint at {checkpoint_path}. "
                    f"Run training first."
                ),
            )

        # ── Select modalities ─────────────────────────────────────────────────
        modalities = (
            ctx.followup_modalities
            if ctx.followup_modalities is not None
            else ctx.baseline_modalities
        )
        if modalities is None:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=f"{ctx.case_id}: no modalities available for segmentation.",
            )

        # ── Verify all modality files exist on disk ───────────────────────────
        missing = [
            f"{key}={modalities[key]!r}"
            for key in ("t1", "t1c", "t2", "flair")
            if not (modalities.get(key) and os.path.exists(modalities[key]))
        ]
        if missing:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=(
                    f"{ctx.case_id}: missing modality files: "
                    + ", ".join(missing)
                ),
            )

        # ── Output directory: <scan_dir>/predicted_seg_2d/ ──────────────────
        # Namespaced separately from the 3D track's predicted_seg/ so running
        # 2D and 3D on the same scan dir does not overwrite one mask with the
        # other. Downstream agents read the mask path from this result's
        # artifacts["seg_mask"], not a hardcoded path, so the rename is safe.
        scan_dir = ctx.followup_scan_dir if ctx.followup_scan_dir else ctx.baseline_scan_dir
        out_dir  = Path(scan_dir) / "predicted_seg_2d"
        out_dir.mkdir(parents=True, exist_ok=True)

        # ── Lazy imports (keep torch + nnunetv2 out of module top-level) ──────
        try:
            import torch
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

            if torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                logger.warning(
                    "%s: CUDA not available — running nnUNetPredictor on CPU "
                    "(this will be very slow).",
                    ctx.case_id,
                )
                device = torch.device("cpu")

            predictor = nnUNetPredictor(
                tile_step_size=0.5,
                use_gaussian=True,
                use_mirroring=True,
                perform_everything_on_device=True,
                device=device,
                verbose=False,
                verbose_preprocessing=False,
                allow_tqdm=False,
            )

            model_folder = (
                results_dir
                / DATASET_NAME
                / f"{TRAINER_NAME}__{PLANS_NAME}__{CONFIGURATION}"
            )
            predictor.initialize_from_trained_model_folder(
                str(model_folder),
                use_folds=(FOLD,),
                checkpoint_name="checkpoint_best.pth",
            )

            # Channel order matches MODALITY_CHANNELS in convert_lumiere_to_nnunet.py:
            # 0=t1, 1=t1c, 2=t2, 3=flair
            input_files = [[
                modalities["t1"],
                modalities["t1c"],
                modalities["t2"],
                modalities["flair"],
            ]]
            predictor.predict_from_files(
                input_files,
                [str(out_dir)],
                save_probabilities=False,
                overwrite=True,
                num_processes_preprocessing=1,
                num_processes_segmentation_export=1,
            )

        except Exception as e:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=f"{ctx.case_id}: segmentation inference failed: {e}",
            )

        # ── Read back predicted mask and compute volumes ───────────────────────
        # nnUNetPredictor writes one file per case into out_dir; find it.
        nii_files = list(out_dir.glob("*.nii*"))
        if not nii_files:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=f"{ctx.case_id}: nnUNetPredictor produced no output in {out_dir}.",
            )
        seg_mask_path = str(nii_files[0])

        img  = nib.load(seg_mask_path)
        mask = np.asarray(img.dataobj, dtype=np.int32)
        voxel_vol_mm3 = float(np.prod(img.header.get_zooms()[:3]))

        # LUMIERE label convention: 0=background, 1=NCR, 2=edema, 3=ET
        # Regions: WT=[1,2,3], TC=[1,3], ET=[3]
        wt_vol = float(np.sum(np.isin(mask, [1, 2, 3])) * voxel_vol_mm3)
        tc_vol = float(np.sum(np.isin(mask, [1, 3]))     * voxel_vol_mm3)
        et_vol = float(np.sum(mask == 3)                  * voxel_vol_mm3)

        return AgentResult(
            status=AgentStatus.OK,
            message=(
                f"{ctx.case_id}: segmentation complete. "
                f"WT={wt_vol:.0f}mm³  TC={tc_vol:.0f}mm³  ET={et_vol:.0f}mm³"
            ),
            metrics={
                "volume_wt_mm3": wt_vol,
                "volume_tc_mm3": tc_vol,
                "volume_et_mm3": et_vol,
            },
            artifacts={"seg_mask": seg_mask_path},
        )
