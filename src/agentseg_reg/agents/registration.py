"""
Agent 2: Registration.

Phase 2: Real two-stage SimpleITK registration.
  Stage 1 — Affine: accounts for global position/orientation/scale differences
             between baseline and follow-up T1c volumes.
  Stage 2 — BSpline deformable: captures local deformation from oedema,
             resection cavity changes, etc.

If >5% of the BSpline displacement field Jacobian determinant voxels are
negative (physically implausible fold), the agent falls back to the affine-
only transform automatically and records a note in the returned message.

For the baseline visit (no follow-up), the agent returns OK immediately —
same semantics as Phase 1.
"""
import logging
from pathlib import Path

import SimpleITK as sitk
import numpy as np

from .base import Agent, AgentResult, AgentStatus, PipelineContext

logger = logging.getLogger(__name__)


class RegistrationAgent(Agent):
    name = "registration"

    def run(self, ctx: PipelineContext) -> AgentResult:
        # Baseline visit (no follow-up) — registration is a no-op.
        if ctx.followup_scan_dir is None:
            return AgentResult(
                status=AgentStatus.OK,
                message="baseline visit, registration skipped",
            )

        # Follow-up modalities must be present to register against the baseline.
        if ctx.followup_modalities is None:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=(
                    f"{ctx.case_id}: followup_modalities is None — "
                    f"cannot register without follow-up scans."
                ),
            )

        try:
            fixed_image_path = ctx.baseline_modalities["t1c"]
            moving_t1c_path = ctx.followup_modalities["t1c"]

            # T1c paths must exist on disk — don't crash on a stale index.
            if not Path(fixed_image_path).exists():
                return AgentResult(
                    status=AgentStatus.FAILED,
                    message=f"{ctx.case_id}: baseline T1c not found on disk: {fixed_image_path}",
                )
            if not Path(moving_t1c_path).exists():
                return AgentResult(
                    status=AgentStatus.FAILED,
                    message=f"{ctx.case_id}: follow-up T1c not found on disk: {moving_t1c_path}",
                )

            registered_dir = Path(ctx.followup_scan_dir) / "registered"
            registered_dir.mkdir(parents=True, exist_ok=True)

            # ── Stage 1: Affine ──────────────────────────────────────────────
            fixed = sitk.ReadImage(fixed_image_path, sitk.sitkFloat32)
            moving = sitk.ReadImage(moving_t1c_path, sitk.sitkFloat32)

            method = sitk.ImageRegistrationMethod()
            method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
            method.SetMetricSamplingStrategy(method.RANDOM)
            method.SetMetricSamplingPercentage(0.01)
            method.SetInterpolator(sitk.sitkLinear)
            method.SetOptimizerAsGradientDescent(
                learningRate=1.0,
                numberOfIterations=100,
                convergenceMinimumValue=1e-6,
                convergenceWindowSize=10,
            )
            method.SetOptimizerScalesFromPhysicalShift()
            initial_transform = sitk.CenteredTransformInitializer(
                fixed,
                moving,
                sitk.AffineTransform(3),
                sitk.CenteredTransformInitializerFilter.MOMENTS,
            )
            method.SetInitialTransform(initial_transform, inPlace=False)
            affine_transform = method.Execute(fixed, moving)

            # Save the affine transform for reproducibility/debugging.
            affine_tfm_path = registered_dir / "affine_transform.tfm"
            sitk.WriteTransform(affine_transform, str(affine_tfm_path))

            # ── Stage 2: BSpline ─────────────────────────────────────────────
            method2 = sitk.ImageRegistrationMethod()
            method2.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
            method2.SetMetricSamplingStrategy(method2.RANDOM)
            method2.SetMetricSamplingPercentage(0.01)
            method2.SetInterpolator(sitk.sitkLinear)
            method2.SetOptimizerAsGradientDescent(
                learningRate=1.0,
                numberOfIterations=50,
                convergenceMinimumValue=1e-6,
                convergenceWindowSize=10,
            )
            method2.SetOptimizerScalesFromPhysicalShift()
            transformDomainMeshSize = [
                max(2, int(sz * sp / 20.0))
                for sz, sp in zip(fixed.GetSize(), fixed.GetSpacing())
            ]
            bspline_transform = sitk.BSplineTransformInitializer(fixed, transformDomainMeshSize)
            method2.SetInitialTransform(bspline_transform, inPlace=True)
            method2.SetMovingInitialTransform(affine_transform)
            method2.Execute(fixed, moving)  # modifies bspline_transform in place

            # ── Jacobian determinant check ────────────────────────────────────
            composite = sitk.CompositeTransform(3)
            composite.AddTransform(affine_transform)
            composite.AddTransform(bspline_transform)

            jacobian_min = 0.0
            jacobian_mean = 0.0
            jacobian_neg_fraction = 0.0
            jacobian_fallback = 0.0
            fallback_note = ""
            try:
                displacement_field = sitk.TransformToDisplacementField(
                    composite,
                    sitk.sitkVectorFloat64,
                    fixed.GetSize(),
                    fixed.GetOrigin(),
                    fixed.GetSpacing(),
                    fixed.GetDirection(),
                )
                jac_det = sitk.DisplacementFieldJacobianDeterminant(displacement_field)
                jac_arr = sitk.GetArrayFromImage(jac_det)
                jacobian_neg_fraction = float(np.sum(jac_arr < 0)) / float(jac_arr.size)
                jacobian_min = float(np.min(jac_arr))
                jacobian_mean = float(np.mean(jac_arr))
                if jacobian_neg_fraction > 0.05:
                    use_transform = affine_transform
                    jacobian_fallback = 1.0
                    fallback_note = (
                        " BSpline fallback to affine (neg Jacobian fraction {:.1%})".format(
                            jacobian_neg_fraction
                        )
                    )
                else:
                    use_transform = composite
            except Exception as e:
                # Jacobian check is optional; if it fails, default to composite.
                logger.warning(f"{ctx.case_id}: Jacobian determinant check failed: {e}")
                use_transform = composite

            # ── Apply transform to all 4 modalities ──────────────────────────
            artifacts: dict[str, str] = {"affine_transform": str(affine_tfm_path)}
            for key in ["t1", "t1c", "t2", "flair"]:
                src = ctx.followup_modalities[key]
                moving_mod = sitk.ReadImage(src, sitk.sitkFloat32)
                resampled = sitk.Resample(
                    moving_mod, fixed, use_transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32
                )
                out_path = registered_dir / Path(src).name
                sitk.WriteImage(resampled, str(out_path))
                artifacts[f"registered_{key}"] = str(out_path)

            # ── Apply transform to the seg mask if it exists ─────────────────
            for fname in ["seg_mask.nii", "seg_mask.nii.gz"]:
                seg_src = Path(ctx.followup_scan_dir) / fname
                if seg_src.exists():
                    mask_img = sitk.ReadImage(str(seg_src), sitk.sitkUInt8)
                    resampled_mask = sitk.Resample(
                        mask_img, fixed, use_transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8
                    )
                    seg_out_path = registered_dir / fname
                    sitk.WriteImage(resampled_mask, str(seg_out_path))
                    artifacts["registered_seg"] = str(seg_out_path)
                    break

            # ── Update context modality paths to registered files ─────────────
            ctx.followup_modalities = {
                k: str(registered_dir / Path(v).name)
                for k, v in ctx.followup_modalities.items()
            }

            # ── Build metrics ─────────────────────────────────────────────────
            metrics = {
                "jacobian_min": jacobian_min,
                "jacobian_mean": jacobian_mean,
                "jacobian_neg_fraction": jacobian_neg_fraction,
                "jacobian_fallback": jacobian_fallback,
            }

            return AgentResult(
                status=AgentStatus.OK,
                message=f"{ctx.case_id}: registration complete{fallback_note}",
                metrics=metrics,
                artifacts=artifacts,
            )

        except RuntimeError as e:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=f"{ctx.case_id}: registration optimizer failed: {e}",
            )
        except Exception as e:
            return AgentResult(
                status=AgentStatus.FAILED,
                message=f"{ctx.case_id}: registration failed: {e}",
            )
