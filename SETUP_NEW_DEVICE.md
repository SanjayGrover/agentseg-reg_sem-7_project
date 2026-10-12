# Running AgentSeg-Reg on a New Device — Complete Guide

> **Critical upfront note:** This project's heavy work (nnU-Net training) **must run on Linux or WSL (Windows Subsystem for Linux)**. nnU-Net's GPU training path does not work on native Windows Python. The steps below assume you're setting up on a Linux machine or WSL on Windows.

---

## Phase 0 — Prerequisites

**Install these on the new machine before anything else:**

```bash
# Check if conda is installed
conda --version
```

If conda isn't installed, download [Miniconda](https://docs.conda.io/en/latest/miniconda.html) first. You also need:
- A CUDA-capable GPU with drivers installed
- Git
- Python 3.10 (comes with the conda env below)

---

## Phase 1 — Get the Code

```bash
git clone <your-repo-url> agentseg-reg
cd agentseg-reg
```

**Why:** Clones only the code. The raw data, `.venv`, `nnUNet_raw/`, `nnUNet_preprocessed/`, `nnUNet_results/` are all in `.gitignore` and were never committed — you have to bring those separately (see Phase 3).

---

## Phase 2 — Create the Python Environment

**Option A (recommended):**
```bash
conda env create -f environment.yml
conda activate agentseg-reg
```

**Why `conda`:** nnU-Net and PyTorch have CUDA-version-sensitive pinned dependencies. Conda resolves those from the `pytorch` and `nvidia` channels correctly. Pip alone often gets the wrong CUDA-paired torch build.

**Option B (if conda isn't available):**
```bash
pip install -r requirements.txt
```

**Why `requirements.txt` exists:** It's a fallback for pip-only environments. It installs the same packages but without CUDA pinning — use only if you know your `pip` torch will match your CUDA version.

---

## Phase 3 — Copy Over the Data

The dataset is large (448 patients × 7 NIfTI files each) and was never committed to git. You need to either re-download it or copy it from your original machine.

**Option A — Re-download LUMIERE from Kaggle (recommended for a clean setup):**
```bash
pip install kaggle
# Place your kaggle.json API token at ~/.kaggle/kaggle.json first
bash data/scripts/download_lumiere.sh ./data/raw/lumiere
```

**Why:** The `download_lumiere.sh` script pulls from the `rodschermitg/lumiere-dataset` Kaggle mirror and places it at the correct path (`data/raw/lumiere/train/train/Patient-XXX/...`) that the rest of the pipeline expects.

**Option B — Copy from your original machine:**
```bash
# Run this on the original machine, replace <new-device-ip> and paths as needed
rsync -avz data/raw/lumiere/ user@<new-device>:/path/to/agentseg-reg/data/raw/lumiere/
```

---

## Phase 4 — Set Up the `.env` File

```bash
cp .env.example .env
# Then open .env and fill in values if needed
```

**Why:** The `.env` file is gitignored (it may contain API keys). The `.env.example` gives you the template. At minimum you need the nnU-Net env vars set — the shell script in Phase 5 handles those for training sessions, but `.env` covers IDE/script runs that don't source the shell script.

If you have an Anthropic API key (needed for Phase 2 orchestrator work), add it here:
```
ANTHROPIC_API_KEY=sk-ant-...
```

---

## Phase 5 — Set nnU-Net Environment Variables

```bash
source scripts/setup_nnunet_env.sh
```

**Why:** nnU-Net v2 requires three env vars (`nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results`) to be set every shell session. This script sets them to paths inside your repo root and creates the directories if they don't exist. Note the `source` — using `bash` instead would set vars in a subshell that immediately exits, so your current shell never sees them.

To avoid running this every session, add these exports to your `~/.bashrc`:
```bash
export nnUNet_raw=/path/to/agentseg-reg/nnUNet_raw
export nnUNet_preprocessed=/path/to/agentseg-reg/nnUNet_preprocessed
export nnUNet_results=/path/to/agentseg-reg/nnUNet_results
```

---

## Phase 6 — Rebuild the LUMIERE Index

```bash
# First, inspect the structure to verify the download looks right
python data/scripts/inspect_lumiere_structure.py --lumiere_dir ./data/raw/lumiere

# Then build the index
python data/scripts/build_lumiere_index.py \
    --lumiere_dir ./data/raw/lumiere/train/train \
    --patterns_file configs/lumiere_modality_patterns.json \
    --out data/lumiere_index.json
```

**Why `inspect` first:** LUMIERE's file naming isn't guaranteed to be identical across mirror versions. If the structure looks different from expected, you edit `configs/lumiere_modality_patterns.json` (not the script) and re-run until the warning count is near zero.

**Why rebuild the index:** `lumiere_index.json` contains absolute paths from your original machine (e.g., `C:\Users\sanja\...`). It needs to be regenerated with the new machine's paths.

---

## Phase 7 — Convert LUMIERE to nnU-Net Format and Preprocess

```bash
source scripts/setup_nnunet_env.sh   # if you opened a new terminal
bash scripts/prepare_lumiere_baseline.sh 002 LUMIEREBaseline 5
```

**Why:** This single script does three things in the correct order:
1. Runs `convert_lumiere_to_nnunet.py` — converts 448 LUMIERE visits into nnU-Net's `Dataset002_LUMIEREBaseline/` layout
2. Runs `nnUNetv2_plan_and_preprocess` — nnU-Net auto-configures architecture, patch size, and intensity normalization from your data
3. Runs `make_patient_grouped_splits.py` — creates `splits_final.json` with patient-grouped folds **before** training, preventing patient leakage across train/val folds

The `5` argument sets the number of cross-validation folds.

---

## Phase 8 — Sanity Check Before Training

```bash
python scripts/sanity_check.py --dataset_id 002
```

**Why:** Verifies your GPU is visible, nnU-Net env vars are set, all required packages are importable, and the dataset structure looks correct. Catches configuration issues before you waste hours waiting on a broken training run.

---

## Phase 9 — Run the Baseline Training

```bash
bash scripts/train_baseline.sh 002 3d_fullres 0
```

**Why:** Trains nnU-Net on LUMIERE Dataset002, using the 3D full-resolution configuration, fold 0. The script will refuse to run if `splits_final.json` is missing (protecting against the patient-leakage trap). Expect **24–48 hours** on a single GPU for 1000 epochs across 360 training cases.

The trained checkpoint will appear at:
```
nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_best.pth
```

---

## Phase 10 — Verify the Pipeline Wiring

```bash
# Test single-visit pipeline (stub agents, verifies orchestrator wiring)
python scripts/run_pipeline.py --case_id Patient-001_week-000-1

# Test multi-visit growth pipeline
python scripts/run_growth_pipeline.py --index data/lumiere_index.json --patient_id Patient-001
```

**Why:** These confirm the orchestrator, agents, retry loop, and reporting all wire together correctly. The agents are still stubs at this point (SegmentationAgent raises NotImplementedError until a trained model exists), but Triage and Reporting do real work — you should see JSON reports appear in the `reports/` directory.

---

## Summary

| Step | Command | What it does |
|------|---------|--------------|
| 1 | `git clone` | Get the code |
| 2 | `conda env create -f environment.yml` | Install all dependencies |
| 3 | `bash data/scripts/download_lumiere.sh` | Download the dataset |
| 4 | `cp .env.example .env` | Create your config file |
| 5 | `source scripts/setup_nnunet_env.sh` | Set nnU-Net directory vars |
| 6 | `python data/scripts/inspect_lumiere_structure.py` + `build_lumiere_index.py` | Rebuild the path index for your machine |
| 7 | `bash scripts/prepare_lumiere_baseline.sh 002 LUMIEREBaseline 5` | Convert + preprocess + make splits |
| 8 | `python scripts/sanity_check.py --dataset_id 002` | Validate everything before training |
| 9 | `bash scripts/train_baseline.sh 002 3d_fullres 0` | Train the model (24–48 hrs) |
| 10 | `python scripts/run_pipeline.py` / `run_growth_pipeline.py` | Verify end-to-end wiring |

> **Don't skip Phase 6.** The `lumiere_index.json` committed in the repo has the original machine's absolute paths baked in. Everything else is reproducible from the repo + a fresh data download.
