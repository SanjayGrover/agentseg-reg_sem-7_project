# Project Context Investigation Report
**AgentSeg-Reg — Brain Tumor Segmentation & Registration on LUMIERE**
*Investigated: 2026-10-12*

---

## Summary

The project is a B.Tech 7th-semester AI/ML research framework for tracking brain tumor growth across longitudinal MRI visits. It is built around the **LUMIERE dataset** (69 patients, 448 visits total) and uses **nnU-Net v2** as the segmentation backbone. The codebase is a working **Phase 1 scaffold**: data pipeline is fully done, the six-agent orchestrator skeleton is wired together and runs end-to-end without crashing, and nnU-Net preprocessing + patient-grouped cross-validation splits are complete. However, **training was started but did not finish** — the training log shows initialization only, with no epoch output and no checkpoint files. The three core agents (Segmentation, Registration, Verification) are explicit stubs that raise `NotImplementedError`. Phase 2 work — wiring real nnU-Net inference into `SegmentationAgent` and implementing deformable registration — is the clear next step.

---

## 1. Overall Goal and Architecture

**Goal:** An agentic AI pipeline that, given a patient's longitudinal MRI scans (multiple timepoints), automatically registers each follow-up to the baseline, segments the tumor at every visit, checks the quality of both results, and quantifies tumor growth using RANO-style criteria.

**Architecture** (from `README.md` and `src/agentseg_reg/orchestrator.py`):

Six agents behind one orchestrator:

```
Per-visit loop (each follow-up):
  Triage/QC → Registration → Segmentation → Verification/Refinement
                    ↑__________________________|  (FLAGGED retry loop, max 2)

After all visits for a patient:
  Growth Quantification → Reporting
```

- `Orchestrator.run_patient()` iterates over a patient's visits in week order; the earliest visit is the baseline (registration skipped for it), subsequent visits are registered to the baseline before segmentation.
- `Orchestrator.run_case()` is the original single-visit entry point, kept for debugging.
- A feedback loop exists in code: if `VerificationAgent` returns `FLAGGED`, the orchestrator re-runs Registration → Segmentation → Verification up to 2 times.

**Datasets:**
- **BraTS** — single-timepoint segmentation baseline (Route A/B, not downloaded in this repo)
- **LUMIERE** — 69 GBM patients, mean 6.5 visits/patient (range 3–20), all with `seg_mask.nii` per visit. **This is the active dataset.**

---

## 2. Python Source Files

### `src/agentseg_reg/`

| File | Status | Purpose |
|------|--------|---------|
| `agents/base.py` | ✅ Complete | Data classes (`AgentResult`, `PipelineContext`, `PatientContext`, `Visit`), `AgentStatus` enum, `Agent` and `PatientAgent` abstract bases |
| `agents/triage.py` | ✅ Functional stub | Checks all 4 modalities exist on disk; two paths: pre-resolved LUMIERE paths vs. glob-based BraTS fallback. Quality scoring is `TODO Phase 2`. |
| `agents/registration.py` | ❌ Stub (no real work) | Skips cleanly if no follow-up; returns `FAILED` with a clear message if a follow-up is present. `TODO Phase 3`: deformable registration + Jacobian determinant check. |
| `agents/segmentation.py` | ❌ Stub (`NotImplementedError`) | Placeholder shows exactly where `nnUNetPredictor` call goes. `TODO Phase 1 completion / Phase 2`. |
| `agents/verification.py` | ❌ Stub | Only demonstrates the `FLAGGED`/retry contract. Returns `FLAGGED` if registration failed (placeholder logic). `TODO Phase 4`: real plausibility checks + SAM-Med3D refinement. |
| `agents/growth_quantification.py` | ❌ Stub | Counts visits, returns OK. `TODO Phase 4/5`: per-region volume timeline and RANO sum-of-diameters rule. |
| `agents/reporting.py` | ✅ Functional | Writes JSON reports per-visit (`run()`) and per-patient growth timeline (`run_patient()`). Currently captures stub outputs. |
| `orchestrator.py` | ✅ Complete | Two entry points (`run_case`, `run_patient`), shared `_run_visit_agents()` with retry loop, full logging. No LLM planner yet — deliberate. |
| `lumiere_loader.py` | ✅ Complete | Loads `lumiere_index.json` → `PatientContext` objects. Filters patients with `< min_visits` (default 2). Normalizes path separators for Windows/WSL portability. |
| `__init__.py` | ✅ | Exports `Orchestrator`, `load_patient`, `load_patients` |

### `data/scripts/`

| File | Status | Purpose |
|------|--------|---------|
| `build_lumiere_index.py` | ✅ Complete, **already run** | Walks LUMIERE directory tree, matches files to modalities via `lumiere_modality_patterns.json`, produces `lumiere_index.json` |
| `inspect_lumiere_structure.py` | ✅ Complete | Pre-run diagnostic to verify folder layout before indexing |
| `convert_lumiere_to_nnunet.py` | ✅ Complete, **already run** | Converts LUMIERE visits → nnU-Net raw dataset (448 cases, 1792 image files + 448 labels). Writes `case_to_patient.json`. |
| `convert_to_nnunet_format.py` | ✅ Complete | BraTS route converter (not used yet) |
| `make_patient_grouped_splits.py` | ✅ Complete, **already run** | Greedy bin-packing to assign whole-patient visit groups to CV folds. `splits_final.json` was written before training. |
| `download_lumiere.sh` / `download_brats_kaggle.sh` | ✅ Scripts | Data download helpers |

### `scripts/`

| File | Status | Purpose |
|------|--------|---------|
| `sanity_check.py` | ✅ Complete | Checks packages, GPU, nnUNet env vars, dataset structure before training |
| `run_pipeline.py` | ✅ Complete | Single-visit pipeline entry point |
| `run_growth_pipeline.py` | ✅ Complete | Multi-patient growth-tracking entry point (loads from `lumiere_index.json`) |
| `setup_nnunet_env.sh` / `prepare_lumiere_baseline.sh` / `train_baseline.sh` | ✅ Shell scripts | Environment setup + training orchestration |

---

## 3. Configuration Files

### `configs/lumiere_modality_patterns.json`
Defines file-matching rules for the LUMIERE indexer. Confirmed against the `rodschermitg/lumiere-dataset` Kaggle mirror:
- Modality patterns: `t1c` → `["t1c", "ct1", "t1_gd", "t1ce", "t1-ce"]`; `seg` → `["seg_mask"]`
- Visit folder patterns: `["week-", "week_", "visit-", "visit_", "ses-"]`
- Exclude list: `brain_mask`, `tissue_seg`, `readme`, `.csv`, `.json`, `.txt`
- **Purpose:** Edit this file (not the script) if file-naming patterns change

### `configs/dataset.json.template`
Reference for nnU-Net dataset.json format. Documents region-based (overlapping) WT/TC/ET labels: `background=0`, `whole tumor=[1,2,3]`, `tumor core=[1,3]`, `enhancing tumor=[3]`. Auto-generated by converters; do not hand-edit.

### `.env.example`
Placeholder for `ANTHROPIC_API_KEY` (Phase 2 orchestrator LLM) and nnU-Net env vars (`nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results`). **No `.env` file exists on disk** — needs to be created before running scripts that export these vars.

### `environment.yml` / `requirements.txt`
Key dependencies: `python=3.10`, `torch>=2.1`, `nnunetv2`, `SimpleITK`, `nibabel`, `monai`, `scikit-image`, `scipy`, `anthropic`. A `.venv` directory exists in the repo root (Python 3.10), indicating pip-based setup was used.

---

## 4. Dataset Structure (`data/lumiere_index.json`)

Built from 69 patients in the LUMIERE Kaggle mirror under `data/raw/lumiere/train/train/Patient-XXX/week-XXX/`.

**Index statistics:**
- **69 patients**, **448 visits** total
- Min visits/patient: 3, Max: 20, Mean: ~6.5
- Every visit has all 4 modalities (`t1`, `t1c`, `t2`, `flair`) and `seg` path populated
- Weeks are 0-indexed (baseline = week 0); some patients have two visits at week 0 (e.g. `week-000-1`, `week-000-2`)

**Per-entry shape (from `build_lumiere_index.py` and actual JSON):**
```json
{
  "Patient-001": {
    "segmentation_dirs": {},
    "visits": [
      {
        "visit_dir": "data/raw/lumiere/train/train/Patient-001/week-000-1",
        "week": 0,
        "t1":   "data/raw/lumiere/.../t1_skull_strip.nii",
        "t1c":  "data/raw/lumiere/.../ct1_skull_strip.nii",
        "t2":   "data/raw/lumiere/.../t2_skull_strip.nii",
        "flair":"data/raw/lumiere/.../flair_skull_strip.nii",
        "seg":  "data/raw/lumiere/.../seg_mask.nii"
      }
    ]
  }
}
```
All paths use forward slashes for OS portability (normalised in `lumiere_loader.py`). Files are plain `.nii` (not `.nii.gz`), already skull-stripped.

---

## 5. Dependencies

From `environment.yml` and `requirements.txt`:

| Package | Version | Role |
|---------|---------|------|
| `python` | 3.10 | Runtime |
| `torch` | ≥2.1 | Deep learning backend |
| `nnunetv2` | latest | Segmentation training + inference |
| `SimpleITK` | latest | NIfTI I/O in conversion scripts |
| `nibabel` | latest | NIfTI I/O |
| `monai` | latest | Medical imaging utilities |
| `scikit-image` | latest | Image processing (planned for growth quantification) |
| `scipy` | latest | Scientific computing |
| `numpy` / `pandas` / `matplotlib` | latest | Numerics + plotting |
| `python-dotenv` | latest | `.env` loading |
| `anthropic` | latest | LLM API client (Phase 2 orchestrator) |

A `.venv` directory exists (Python 3.10, pip-based). Conda env `environment.yml` is the recommended route for nnU-Net's CUDA-pinned deps.

---

## 6. Implemented vs. Missing

### ✅ Done / Fully Functional
- LUMIERE data downloaded and present at `data/raw/lumiere/train/train/`
- `lumiere_index.json` built (69 patients, 448 visits, all 4 modalities + seg indexed)
- LUMIERE converted to nnU-Net Dataset002 format (448 cases = 1792 image + 448 label files in `nnUNet_raw/Dataset002_LUMIEREBaseline/`)
- `case_to_patient.json` written alongside the converted dataset
- `splits_final.json` written (5-fold, patient-grouped, 360 train / 88 val for fold 0) — **patient leakage prevented** ✓
- nnU-Net planning + preprocessing completed (`nnUNet_preprocessed/Dataset002_LUMIEREBaseline/` has `nnUNetPlans_2d/`, `nnUNetPlans_3d_fullres/`, `gt_segmentations/`)
- Orchestrator wiring, retry loop, and per-patient growth loop all work
- `TriageAgent` does real file-existence checking for both path-resolution modes
- `ReportingAgent` writes real JSON reports (5 sample reports in `reports/`)
- All scripts (`run_pipeline.py`, `run_growth_pipeline.py`, `sanity_check.py`) tested and working (confirmed by existing reports)

### ⚠️ Started But Incomplete
- **nnU-Net training** — `nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/` exists with a `training_log_2026_10_6_19_21_19.txt`, but the log is only 21 lines long and stops after torch.compile initialization. **No checkpoint files** (no `checkpoint_best.pth`, `checkpoint_final.pth`). Training was launched (on WSL, given the `/mnt/c/...` path in the log) but was interrupted before any epoch completed.

### ❌ Not Yet Implemented (Stubs)
- `SegmentationAgent.run()` — raises `NotImplementedError`; comment says wire in `nnUNetPredictor` once a trained model exists
- `RegistrationAgent.run()` — returns `FAILED` for any follow-up case; Phase 3 work (deformable registration + Jacobian check)
- `VerificationAgent.run()` — only placeholder logic; Phase 4 work (real plausibility checks + SAM-Med3D refinement)
- `GrowthQuantificationAgent.run_patient()` — counts visits only; Phase 4/5 work (volume timeline + RANO classification)
- `.env` file — not created; needed for any script that sets nnUNet env vars via dotenv
- LLM orchestrator planner — placeholder noted in `.env.example`; Phase 2

---

## 7. Phase of Development and Recommended Next Phase

### Current Phase
**Late Phase 1 / Early Phase 2 transition.** The Phase 1 checklist from `README.md`:
- [x] Environment installs and `nnUNetv2_train -h` runs
- [x] LUMIERE subset converted and passes structure checks
- [x] `splits_final.json` written before training (patient-grouped, correct)
- [ ] **Baseline fold-0 training NOT complete** — training was started, interrupted after initialization; no model weights, no Dice/HD95 numbers
- [x] `run_pipeline.py` / `run_growth_pipeline.py` run stubs without errors

### The Single Most Critical Gap
The training run must be completed. Without a trained model checkpoint, `SegmentationAgent` cannot be made real — and without real segmentation, all downstream work (Verification, Growth Quantification, RANO classification) is unblocked but meaningless. Everything else in Phase 2 waits on this one thing.

### Recommended Next Phase: Phase 2 — Make Segmentation Real

**Step 1 (prerequisite):** Resume nnU-Net fold-0 training on the LUMIERE dataset. The setup is complete — `splits_final.json` is correct, preprocessing is done, plans exist. The training was run from WSL; environment must be re-activated there. Target: a `checkpoint_best.pth` in `fold_0/` with Dice/HD95 numbers per region (WT/TC/ET) logged.

**Step 2:** Wire `nnUNetPredictor` into `SegmentationAgent.run()` at `src/agentseg_reg/agents/segmentation.py`. The comment in that file already describes exactly how — load from `$nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__3d_fullres`, predict from the 4 modality files in the visit's `PipelineContext`, write the predicted mask path into `AgentResult.artifacts["seg_mask"]` and per-region volumes into `AgentResult.metrics`. This is the highest-leverage single change in the codebase.

**Step 3:** Add real quality scoring to `TriageAgent` (SNR estimate or basic skull-stripping check) — currently returns a hardcoded `quality_score: 1.0`.

**Step 4 (can start independently):** Add a lightweight deformable registration skeleton to `RegistrationAgent` — even a simple ANTs or VoxelMorph affine pass gives the pipeline something real to report the Jacobian determinant for, which is what lets `VerificationAgent`'s FLAGGED retry loop mean something.

**Step 5:** Once segmentation produces per-region volumes, `GrowthQuantificationAgent` can compute the real volume timeline immediately — the structure for reading `ctx.per_visit_results[visit_id]["segmentation"].metrics` is already documented in the agent's TODO comment.

---

## Observations and Recommendations

1. **Training must be restarted from WSL.** The log path `"/mnt/c/..."` confirms training ran inside WSL. Native Windows Python cannot run nnU-Net's GPU training path. The team should re-activate the conda env in WSL and resume with `bash scripts/train_baseline.sh 002 3d_fullres 0`. nnU-Net auto-resumes from `checkpoint_latest.pth` if interrupted mid-training, but since no epoch completed and no checkpoint exists, it will start from scratch — expect ~24–48 hours GPU time for 1000 epochs on 360 LUMIERE training cases.

2. **`splits_final.json` path in the log is WSL-style** (`/mnt/c/Users/sanja/...`) — this is correct for WSL execution; no action needed.

3. **No `.env` file.** Copy `.env.example` → `.env` and fill in nnU-Net path vars if running scripts from native Windows outside WSL. Not needed for WSL training runs that source `setup_nnunet_env.sh`.

4. **`anthropic` dependency is already declared** — Phase 2 LLM planner can be added to `orchestrator.py` without any dependency change.

5. **Label sanity-check recommended.** `data/README.md` notes that `seg_mask.nii`'s label convention (which integer = NCR vs. edema vs. ET) should be visually verified against the T1c/FLAIR scans before the segmentation baseline becomes load-bearing. This is a 10-minute ITK-SNAP check worth doing once.
