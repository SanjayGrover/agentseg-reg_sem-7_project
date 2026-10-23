# Current Standing Report — AgentSeg-Reg
**Investigated:** 2026 (current session)  
**Status:** Late Phase 1 complete / Phase 2 partially implemented — training not yet complete

---

## Summary Answer

**AgentSeg-Reg** is a B.Tech 7th-semester project building an agentic AI pipeline for tracking
brain tumor growth across longitudinal MRI scans (multiple timepoints per patient). It uses the
LUMIERE dataset (69 patients, 448 visits) and nnU-Net v2 as the segmentation backbone. The
project's Phase 1 scaffold is fully done and the Phase 2 agent implementations (Registration,
Segmentation, Verification, GrowthQuantification, TriageAgent quality scoring) are **written and
committed** in the source files — but they are blocked from doing real work because the nnU-Net
training run was interrupted before completing a single epoch, leaving no `checkpoint_best.pth`.
The pipeline wires together and runs end-to-end, but all agent outputs in the existing reports
reflect old stub runs. **The single most critical next step is completing the nnU-Net fold-0
training run from WSL.**

---

## 1. What the Project Is

**Domain:** Medical image analysis — brain tumor segmentation and registration on longitudinal MRI.

**Goal:** Given a GBM patient's MRI scans at multiple time points (baseline + follow-ups), the
pipeline should automatically:
1. Check scan quality (Triage/QC)
2. Deformably register each follow-up to the baseline (Registration)
3. Segment the tumor in all 4 MRI modalities (T1, T1c, T2, FLAIR) (Segmentation)
4. Verify the quality of both results and retry on failure (Verification/Refinement)
5. Quantify tumor growth across visits using RANO-proxy criteria (Growth Quantification)
6. Write JSON/PNG reports (Reporting)

**Dataset:** LUMIERE — 69 GBM patients from the `rodschermitg/lumiere-dataset` Kaggle mirror.
Each visit has 4 modalities + `seg_mask.nii` (tumor mask), already skull-stripped. The full raw
data is confirmed present at `data/raw/lumiere/train/train/` (3,656 files).

**Architecture** (from `src/agentseg_reg/orchestrator.py` and `README.md`):
```
Per-visit loop:
  TriageAgent → RegistrationAgent → SegmentationAgent → VerificationAgent
                       ↑______________________________________| (FLAGGED retry, max 2)

After all visits:
  GrowthQuantificationAgent → ReportingAgent
```

---

## 2. Current Implementation Status — What Is Actually Built

### ✅ Fully Complete and Working

| Component | File | What it does |
|-----------|------|-------------|
| Base data classes | `src/agentseg_reg/agents/base.py` | `AgentResult`, `PipelineContext`, `PatientContext`, `Visit`, `AgentStatus`, `Agent`, `PatientAgent` — all production-ready |
| Orchestrator | `src/agentseg_reg/orchestrator.py` | `run_case()` (single visit) + `run_patient()` (full growth loop) + `_run_visit_agents()` (shared retry logic) — complete |
| LUMIERE loader | `src/agentseg_reg/lumiere_loader.py` | Loads `lumiere_index.json` → `PatientContext` objects, with path normalization for Windows/WSL portability |
| Triage agent | `src/agentseg_reg/agents/triage.py` | **Phase 2 implementation complete**: file-existence check + SNR-based quality scoring via `_compute_quality_metrics()`. SNR < 2.0 → FAILED. Uses brain_mask.nii if present, else percentile heuristic. |
| Registration agent | `src/agentseg_reg/agents/registration.py` | **Phase 2 implementation complete**: two-stage SimpleITK affine + BSpline deformable registration. Jacobian determinant check. Auto-fallback to affine if neg-Jacobian fraction > 5%. Registers all 4 modalities + seg mask. |
| Segmentation agent | `src/agentseg_reg/agents/segmentation.py` | **Phase 2 implementation complete**: `nnUNetPredictor` inference path, checkpoint guard (returns FAILED gracefully if no `checkpoint_best.pth`), volume computation (WT/TC/ET in mm³), LUMIERE label convention handled. |
| Verification agent | `src/agentseg_reg/agents/verification.py` | **Phase 2 implementation complete**: WT volume bounds check (100–300,000 mm³), connected-component count check (≤3), Jacobian warning forwarding. |
| Growth quantification | `src/agentseg_reg/agents/growth_quantification.py` | **Phase 2 implementation complete**: builds visit timeline, RANO-proxy classification (BASELINE/PROGRESSION/RESPONSE/STABLE), volume-timeline matplotlib plot saved to `reports/`. Falls back to ground-truth `seg_mask.nii` when SegmentationAgent output isn't available. |
| Reporting agent | `src/agentseg_reg/agents/reporting.py` | `run()` per-visit JSON report + `run_patient()` growth JSON report — complete |
| Data pipeline | `data/scripts/` | All 6 conversion/indexing scripts written and already run successfully |
| LUMIERE index | `data/lumiere_index.json` | Built, 69 patients, 448 visits, all modalities indexed |
| nnUNet raw dataset | `nnUNet_raw/Dataset002_LUMIEREBaseline/` | 2,244 files (1,792 image + 448 label files + metadata) — conversion complete |
| nnUNet preprocessing | `nnUNet_preprocessed/Dataset002_LUMIEREBaseline/` | Planning + preprocessing complete (`nnUNetPlans_2d/`, `nnUNetPlans_3d_fullres/`, `gt_segmentations/`, `splits_final.json`) |
| Patient-grouped CV splits | `nnUNet_preprocessed/.../splits_final.json` | 5-fold, 360 train / 88 val for fold 0, patient-grouped (no visit leakage) — written before training |
| Environment | `.venv/`, `.env`, `environment.yml` | `.env` exists with absolute paths filled in (no `ANTHROPIC_API_KEY` yet); `.venv` (Python 3.10, pip-based) present |
| Scripts | `scripts/`, `data/scripts/` | All shell + Python scripts present, including Windows-compatible `.ps1` variants |

### ⚠️ Implemented but Blocked

| Component | Blocker |
|-----------|---------|
| `SegmentationAgent.run()` | Checkpoint guard fires: no `checkpoint_best.pth` in `nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/` — training was launched but interrupted after initialization, before any epoch completed. Only `training_log_2026_10_6_19_21_19.txt` (21 lines) and the plans/dataset JSON files exist; no model weights. |
| All downstream agents | Without SegmentationAgent producing real masks, VerificationAgent's volume/CC checks can't fire, and GrowthQuantificationAgent falls back to ground-truth `seg_mask.nii` (which it can do — but that defeats the purpose of the agentic pipeline). |

### ⚠️ Reports Reflect Old Stub Runs

The 5 growth reports in `reports/` (`Patient-001` through `Patient-005`) were generated with the
**old stub agent versions** (messages say "no trained model wired in yet", "registration backbone
is not implemented yet — Phase 3", "verification is a stub"). The current source code has already
replaced those stubs with real implementations. The reports are stale and will differ from what a
new run produces.

### ❌ Not Yet Implemented

| Component | Status |
|-----------|--------|
| LLM orchestrator planner | Placeholder noted in `.env.example`; `ANTHROPIC_API_KEY` is blank in `.env`. Phase 2+ — all current orchestration is plain Python control flow (deliberate). |
| SAM-Med3D/SAM-Brain3D refinement | Noted in `verification.py` as Phase 4 TODO |
| RANO sum-of-diameters (actual) | Current RANO is volume-based proxy; `growth_quantification.py` is explicit that it's "first-implementation baseline-relative rules" |
| BraTS route | Scripts exist but BraTS data was never downloaded; LUMIERE is the active dataset |

---

## 3. Key Files and Their Roles

```
agentseg-reg/
├── README.md                          Project overview and Phase 1 checklist
├── SETUP_NEW_DEVICE.md                Step-by-step setup guide for a new machine (10 phases)
├── .env                               nnU-Net env vars (filled in); ANTHROPIC_API_KEY blank
├── environment.yml / requirements.txt Conda (recommended) + pip fallback deps
├── data/
│   ├── README.md                      BraTS + LUMIERE download and label convention notes
│   ├── lumiere_index.json             Built index: 69 patients, 448 visits, all modality paths
│   └── scripts/                       Data pipeline scripts (all written, all run)
│       ├── build_lumiere_index.py     Walks raw LUMIERE → lumiere_index.json
│       ├── convert_lumiere_to_nnunet.py  Converts to nnU-Net Dataset002 format
│       └── make_patient_grouped_splits.py  Patient-grouped CV folds (prevents leakage)
├── configs/
│   ├── lumiere_modality_patterns.json Edit here if LUMIERE file naming changes
│   └── dataset.json.template          nnU-Net dataset.json reference
├── scripts/
│   ├── setup_nnunet_env.sh/.ps1       Sets nnUNet_{raw,preprocessed,results} env vars
│   ├── prepare_lumiere_baseline.sh    Convert + plan/preprocess + splits, in order
│   ├── train_baseline.sh/.ps1         Trains fold 0, checks splits_final.json first
│   ├── sanity_check.py                Pre-training environment validator
│   ├── run_pipeline.py                Single-visit entry point
│   └── run_growth_pipeline.py         Multi-patient growth entry point
├── src/agentseg_reg/
│   ├── orchestrator.py                Two entry points + shared retry logic (complete)
│   ├── lumiere_loader.py              lumiere_index.json → PatientContext (complete)
│   └── agents/
│       ├── base.py                    Data classes + abstract bases (complete)
│       ├── triage.py                  SNR quality check (Phase 2 complete)
│       ├── registration.py            SimpleITK affine+BSpline (Phase 2 complete)
│       ├── segmentation.py            nnUNetPredictor + checkpoint guard (Phase 2 complete)
│       ├── verification.py            Volume + CC checks (Phase 2 complete)
│       ├── growth_quantification.py   RANO timeline + plot (Phase 2 complete)
│       └── reporting.py              JSON reports (complete)
├── nnUNet_raw/Dataset002_LUMIEREBaseline/     448 converted cases (imagesTr + labelsTr)
├── nnUNet_preprocessed/Dataset002_LUMIEREBaseline/  Plans + preprocessed tensors + splits_final.json
├── nnUNet_results/Dataset002_LUMIEREBaseline/
│   └── nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/
│       └── training_log_2026_10_6_19_21_19.txt  ← Only file here; NO checkpoint
└── reports/                           5 growth reports (stale — from old stub runs)
    └── Patient-001..005_growth_report.json
```

---

## 4. What Is Working vs. Incomplete

### Working
- Data pipeline: LUMIERE is downloaded, indexed, and converted to nnU-Net format.
- nnU-Net planning and preprocessing: completed (all `.b2nd`/`.pkl` tensors present).
- `splits_final.json`: written correctly, patient-grouped, before training (no leakage risk).
- Agent implementations: all 6 agents have real Phase 2 code written and committed.
- Orchestrator: `run_patient()` and `run_case()` both work correctly.
- Pipeline entry points (`run_growth_pipeline.py`, `run_pipeline.py`): wired and callable.
- Environment files: `.env` filled in with local paths; `.venv` present.

### Incomplete / Blocked
1. **nnU-Net training** — no `checkpoint_best.pth` in `fold_0/`. Training initialized (torch.compile
   loaded, splits loaded, 360 train / 88 val confirmed) then was killed. Log stops at:
   `"Unable to plot network architecture: nnUNet_compile is enabled!"` — well before epoch 1.
2. **Stale reports** — existing 5 reports reflect the old stub versions of the agents.
3. **ANTHROPIC_API_KEY** blank — LLM orchestrator planner cannot be activated yet.
4. **BraTS data** — never downloaded; not needed for the current LUMIERE-only track.

---

## 5. Recommended Next Steps (Ordered by Dependency)

### Step 1 — Complete nnU-Net fold-0 training (CRITICAL BLOCKER)

Everything in Phase 2 depends on this.

```bash
# Must run in WSL (not native Windows) — nnU-Net GPU training doesn't work on native Windows
# The training_log path confirms it was previously run from WSL: /mnt/c/Users/sanja/...

# In WSL:
cd /mnt/c/Users/sanja/Desktop/College/Sem\ 7/Project/agentseg-reg
conda activate agentseg-reg
source scripts/setup_nnunet_env.sh
bash scripts/train_baseline.sh 002 3d_fullres 0
```

- Expected duration: **24–48 GPU hours** for 1000 epochs, 360 training cases.
- Since no checkpoint exists from the aborted run, training will start from scratch (epoch 1).
- Target output: `nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_best.pth`
- The configuration is already locked in (batch=2, patch=128×160×112, 6-stage PlainConvUNet,
  ZScoreNormalization on all 4 channels, 360 train / 88 val).

### Step 2 — Run the growth pipeline on a few patients once training finishes

```bash
# Test on 1 patient to confirm end-to-end Phase 2 works
python scripts/run_growth_pipeline.py \
    --index data/lumiere_index.json \
    --patient_id Patient-001

# Then run on all 69 patients
python scripts/run_growth_pipeline.py \
    --index data/lumiere_index.json
```

This will:
- Triage each visit (real SNR check)
- Register follow-ups to baseline (real SimpleITK affine+BSpline)
- Segment tumors (real nnUNetPredictor inference)
- Verify masks (real volume + CC checks)
- Compute RANO timeline + save PNG plots

### Step 3 — Log and record Dice/HD95 baseline numbers

After training, run nnU-Net validation to get Dice/HD95 per region:

```bash
source scripts/setup_nnunet_env.sh
nnUNetv2_predict -d 002 -f 0 -c 3d_fullres \
    -i $nnUNet_preprocessed/Dataset002_LUMIEREBaseline/gt_segmentations \
    -o ./baseline_predictions
nnUNetv2_evaluate_folder \
    $nnUNet_preprocessed/Dataset002_LUMIEREBaseline/gt_segmentations \
    ./baseline_predictions \
    -djfile $nnUNet_raw/Dataset002_LUMIEREBaseline/dataset.json \
    -pfile $nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__3d_fullres/plans.json
```

Record the Dice/HD95 per sub-region (ET/TC/WT) — these are the comparison baseline for every
subsequent agentic modification.

### Step 4 — Verify label convention (10-minute check, one-time)

`data/README.md` flags this: confirm `seg_mask.nii` label integers (1=NCR, 2=edema, 3=ET) match
the implementation in `segmentation.py` and `growth_quantification.py`. Open one scan in ITK-SNAP,
overlay `seg_mask.nii`, and verify label 3 tracks T1c hyperintensity and label 2 tracks FLAIR
hyperintensity. Both the conversion script and the agents assume `[1,2,3]` = BraTS standard
convention; mismatch here would silently inflate ET/TC volumes.

### Step 5 — (Can start now, independently) Add ANTHROPIC_API_KEY to `.env`

If LLM-assisted orchestration is the next priority, add the API key to `.env`. The `anthropic`
dependency is already declared in `requirements.txt` and installed in `.venv`. The orchestrator
in `orchestrator.py` explicitly says "not an LLM planner — deliberate" — adding it would require
modifying `Orchestrator` to call an LLM for the retry/routing decisions instead of the current
hard-coded control flow.

---

## 6. Phase Tracking

| Phase | Status | Description |
|-------|--------|-------------|
| Phase 1 | ✅ Complete (except training) | Environment, data pipeline, orchestrator wiring, agent skeletons |
| Phase 1 — Baseline training | ⚠️ Blocked | Training initialized but interrupted; no checkpoint |
| Phase 2 | ✅ Code written | All 5 agents have real implementations committed (blocked by training) |
| Phase 3 | ❌ Not started | LLM orchestrator planner; SAM-Med3D refinement |
| Phase 4 | ❌ Not started | Full RANO sum-of-diameters; multi-fold training |

---

## 7. Known Risks and Notes

1. **WSL required for training** — `training_log` path (`/mnt/c/...`) confirms training ran inside
   WSL. Native Windows Python cannot run nnU-Net GPU training. `SETUP_NEW_DEVICE.md` documents
   this clearly.

2. **`lumiere_index.json` has Windows-style absolute paths** — `lumiere_loader.py` normalizes
   separators, but the actual paths (e.g. `data/raw/lumiere/train/train/Patient-001/...`) are
   relative-looking but will resolve against the repo root. When running from WSL, paths need
   to map via `/mnt/c/...` — the loader's path normalization handles forward slashes but not the
   `/mnt/c/` prefix automatically. If WSL runs fail with path-not-found errors, rebuild the index
   from WSL with `--lumiere_dir` pointing to the WSL-style path.

3. **Stale reports** — `reports/Patient-00{1-5}_growth_report.json` were generated with the old
   stub agents. Their messages ("no trained model wired in yet", etc.) do not reflect the current
   code. Regenerate after training.

4. **`ANTHROPIC_API_KEY` blank** — `.env` has the key but no value. This doesn't affect anything
   currently (no code calls the Anthropic API yet), but it will be needed for Phase 3.

5. **`phase2-review.json` references a missing file** — `.agents/tasks/phase2-review.json` has
   `"verdict": "APPROVED"` and points to `.agents/tasks/phase2-review.md`, which does not exist
   on disk. The verdict itself is recorded and the JSON is valid; the review document was either
   never written or was deleted.
