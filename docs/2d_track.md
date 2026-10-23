# 2D Segmentation Track (additive, parallel to the 3D track)

This project's original segmentation track trains nnU-Net v2's `3d_fullres`
configuration on `Dataset002_LUMIEREBaseline`. This document describes an
**additive, parallel 2D track** that uses nnU-Net v2's **native `2d`**
configuration instead. The two tracks are independent: running the 2D track
does **not** modify any 3D source file. You choose which one to run by
picking the matching entry script / orchestrator.

## What the 2D track is

- Same dataset, same six-agent orchestrator flow, same LUMIERE label
  convention (`0=background, 1=NCR, 2=edema, 3=ET`; regions WT=[1,2,3],
  TC=[1,3], ET=[3]). The **only** difference is the segmentation model:
  `SegmentationAgent2D` loads the native `2d` checkpoint instead of
  `3d_fullres`.
- The 2D agent is a near-verbatim copy of the 3D `SegmentationAgent` (see
  `src/agentseg_reg/agents/segmentation_2d.py`), with `CONFIGURATION = "2d"`
  and the class renamed to `SegmentationAgent2D`. It deliberately keeps
  `name = "segmentation"` and emits the identical metric keys
  (`volume_wt_mm3`, `volume_tc_mm3`, `volume_et_mm3`) and artifact key
  (`seg_mask`), so verification and growth quantification work unchanged.

## No re-preprocessing is needed

nnU-Net already planned **both** the `3d_fullres` and the `2d`
configurations together when the dataset was first preprocessed. The folder

```
nnUNet_preprocessed/Dataset002_LUMIEREBaseline/nnUNetPlans_2d/
```

already exists on disk, and the patient-grouped `splits_final.json` is
already in place. So the 2D track:

- trains on the **same** dataset id `002`,
- needs **no** new dataset,
- needs **no** re-run of `nnUNetv2_plan_and_preprocess`.

The training/evaluation scripts in this track only call `nnUNetv2_train
002 2d <fold>` (and `--val` / `--c`).

## How injection works (no edit to orchestrator.py)

`Orchestrator` hard-codes the segmentation agent in its `__init__`
(`self.segmentation = SegmentationAgent()`) and has no constructor
parameter or overridable factory method for it, so injecting the 2D agent
without touching `orchestrator.py` is done by subclassing:

- `src/agentseg_reg/orchestrator_2d.py` defines `Orchestrator2D(Orchestrator)`,
  which calls `super().__init__(report_dir=report_dir)` (wiring
  triage/registration/verification/growth/reporting exactly as the 3D
  orchestrator) and then replaces the single attribute
  `self.segmentation = SegmentationAgent2D()`. It inherits `run_case`,
  `run_patient`, `_run_visit_agents`, and `_run_step` unchanged, so the full
  six-agent flow and retry loop run identically.
- `scripts/run_growth_pipeline_2d.py` and `scripts/run_pipeline_2d.py`
  mirror the 3D entry scripts but instantiate `Orchestrator2D` instead of
  `Orchestrator`.

`src/agentseg_reg/orchestrator.py` and the 3D entry scripts are left
byte-for-byte unchanged.

## Train the 2D model (WSL)

```bash
cd /mnt/c/Users/sanja/Desktop/College/Sem\ 7/Project/agentseg-reg
conda activate agentseg-reg            # or whichever env has nnunetv2 + torch
source scripts/setup_nnunet_env.sh

bash scripts/train_baseline_2d.sh       # trains fold 0 (default)
# or:
bash scripts/train_baseline_2d.sh 1     # a different fold
```

Resume an interrupted run:

```bash
nnUNetv2_train 002 2d 0 --c
```

The trained model lands in:

```
$nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__2d/fold_0/
```

(On Windows PowerShell, use `.\scripts\train_baseline_2d.ps1` and
`.\scripts\setup_nnunet_env.ps1` instead.)

### Estimated training time

2D trains substantially faster per epoch than 3D fullres (slice-based
patches vs. full 3D volume patches), so a single fold typically completes
in a fraction of the time the 3D track needs (which is on the order of
24-48 GPU-hours). Exact time depends on your GPU and the number of epochs
nnU-Net self-configures, so watch the fold-0 progress log and use `--c` to
resume if interrupted — treat this as a guideline, not a guarantee.

## Get the 2D metrics (Dice + HD95 per region)

Run the built-in validation, which writes `summary.json` with Dice and HD95
per region (WT/TC/ET):

```bash
bash scripts/evaluate_baseline_2d.sh
# runs: nnUNetv2_train 002 2d 0 --val
```

(Windows PowerShell: `.\scripts\evaluate_baseline_2d.ps1`.)

The script prints the path to the metrics file:

```
$nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__2d/fold_0/validation/summary.json
```

Open it for the per-region numbers and compare against the 3D baseline.

## Run the full pipeline in 2D mode

Once the 2D fold-0 checkpoint exists, the growth-tracking pipeline runs
end-to-end in 2D with the new entry scripts (same CLI args as the 3D ones):

```bash
# One patient:
python scripts/run_growth_pipeline_2d.py --index data/lumiere_index.json --patient_id Patient-001
# First N patients from the cohort:
python scripts/run_growth_pipeline_2d.py --index data/lumiere_index.json --limit 5
# Single visit / single case (no registration step):
python scripts/run_pipeline_2d.py --case_id <id> --baseline_dir <dir>
```

The output shape matches the 3D `run_growth_pipeline.py` exactly, since only
the segmentation model differs.

> **Output directory:** 2D predicted masks are written to
> `<scan_dir>/predicted_seg_2d/`, separate from the 3D track's
> `<scan_dir>/predicted_seg/`. You can run 2D and 3D on the same patient
> (e.g. to compare Dice) without one overwriting the other's mask.
> Downstream agents read the mask path from the segmentation result, so both
> tracks' reports stay self-consistent.

## Files added by this track (all NEW — no existing file is modified)

| File | Purpose |
|------|---------|
| `src/agentseg_reg/agents/segmentation_2d.py` | 2D agent (nnU-Net `2d` config), drop-in for the 3D agent |
| `src/agentseg_reg/orchestrator_2d.py` | `Orchestrator2D(Orchestrator)` — swaps only the segmentation agent |
| `scripts/run_growth_pipeline_2d.py` | 2D growth-tracking entry script |
| `scripts/run_pipeline_2d.py` | 2D single-case entry script |
| `scripts/train_baseline_2d.sh` / `.ps1` | Train `nnUNetv2_train 002 2d <fold>` (no preprocessing) |
| `scripts/evaluate_baseline_2d.sh` / `.ps1` | Validate with `--val`, print `summary.json` path |
