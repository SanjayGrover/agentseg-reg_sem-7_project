"""
Agent 3: Segmentation.

Phase 1 (now): stub that shows exactly where the trained baseline nnU-Net
model gets plugged in (see the commented-out nnUNetv2 predictor call below),
but does not run inference — that needs scripts/train_baseline.sh to have
produced a trained model first.

Once you have a trained baseline (Phase 1 checklist item), replace the
NotImplementedError block below with a real nnUNetPredictor call and this
agent becomes real. Per-region confidence (used by the Verification agent
in Phase 3) can start as simply as softmax/sigmoid probability at the
predicted boundary — refine later.
"""
from .base import Agent, AgentResult, AgentStatus, PipelineContext


class SegmentationAgent(Agent):
    name = "segmentation"

    def run(self, ctx: PipelineContext) -> AgentResult:
        # TODO Phase 1 completion / Phase 2: wire up real inference, e.g.:
        #
        #   from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        #   predictor = nnUNetPredictor(...)
        #   predictor.initialize_from_trained_model_folder(<path from $nnUNet_results>, ...)
        #   predictor.predict_from_files([...case's 4 modality files...], <out_dir>, ...)
        #
        # then read back the predicted mask + per-region confidence and populate
        # AgentResult.metrics / .artifacts below instead of raising.
        raise NotImplementedError(
            f"{self.name}: no trained model wired in yet. Train the baseline "
            f"(scripts/train_baseline.sh) first, then implement inference here."
        )
