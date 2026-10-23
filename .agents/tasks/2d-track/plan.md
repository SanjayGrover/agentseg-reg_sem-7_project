# Implementation Plan — Parallel 2D Segmentation Track (AgentSeg-Reg)

**Goal:** Add an additive, parallel 2D segmentation track so the user can choose to run the
pipeline in 2D or 3D. This is ADDITIVE only — no existing source file is modified (the 3D track
is left byte-for-byte unchanged). nnU-Net v2's native `2d` configuration is trained on the SAME
dataset 002; preprocessing for the 2d plan already exists on disk, so no re-preprocessing is
needed.

**Repo:** `c:/Users/sanja/Desktop/College/Sem 7/Project/agentseg-reg` (Windows). WSL path:
`/mnt/c/Users/sanja/Desktop/College/Sem 7/Project/agentseg-reg`. `.sh` scripts target WSL bash;
`.ps1` scripts target Windows PowerShell. Existing project style is a mirrored dual-script pair
for every shell helper.

---

## 0. Decision Point — How the 2D segmentation agent is injected (ZERO edits to orchestrator.py)

**Chosen approach: (b) — a thin `Orchestrator2D` subclass in a NEW file
`src/agentseg_reg/orchestrator_2d.py`.**

**Why (a) is not available, citing the exact code:**
`src/agentseg_reg/orchestrator.py`, class `Orchestrator`, method `__init__` (line 44), hard-codes
the segmentation agent as a plain instance attribute at line 47:

```python
def __init__(self, report_dir: str = "./reports"):          # line 44
    self.triage = TriageAgent()                              # line 45
    self.registration = RegistrationAgent()                  # line 46
    self.segmentation = SegmentationAgent()                  # line 47  <-- hard-coded
    self.verification = VerificationAgent()                  # line 48
    self.growth = GrowthQuantificationAgent()                 # line 49
    self.reporting = ReportingAgent(out_dir=report_dir)       # line 50
```

There is NO constructor parameter for the segmentation agent and NO overridable factory method
(e.g. no `_make_segmentation_agent()`). The retry loop in `_run_visit_agents` (lines 62-84) and
`run_case`/`run_patient` all call `self.segmentation` as a fixed attribute. The hard constraint
forbids editing `orchestrator.py`, so option (a) cannot be used without violating it.

**How (b) works:** `Orchestrator2D(Orchestrator)` overrides only `__init__`: it calls
`super().__init__(report_dir=report_dir)` (which wires triage/registration/verification/growth/
reporting exactly as the 3D orchestrator does), then replaces the single attribute:
`self.segmentation = SegmentationAgent2D()`. It inherits `run_case`, `run_patient`,
`_run_visit_agents`, and `_run_step` unchanged, so the full six-agent flow, retry loop, and
per-patient growth loop all run identically — only the segmentation model differs.

This swap is clean and cheap: `SegmentationAgent` defines no `__init__` (its class body is just
`name = "segmentation"` and a `run` method), and all GPU/nnU-Net loading is lazy inside `run()`,
so the 3D instance created by `super().__init__()` is never used and costs nothing to discard.

**Critical drop-in requirement (verified against the code):** the orchestrator stores each agent's
result under `agent.name` via `ctx.results[agent.name]` in `_run_step`; the verification agent
reads `ctx.results.get("segmentation")` (`verification.py` line 42) and the metric keys
`volume_wt_mm3` / `volume_tc_mm3` / `volume_et_mm3` plus the artifact key `seg_mask`; the growth
agent reads `per_visit_results[visit_id].get("segmentation")` with the same metric keys
(`growth_quantification.py` lines 120-142). Therefore `SegmentationAgent2D` MUST keep
`name = "segmentation"` (NOT `"segmentation_2d"`) and emit the identical metric/artifact keys, so
it is a transparent drop-in for the retry loop, verification, and growth quantification.

---

## 1. Files to create (all NEW — no existing file is touched)

| # | New file (full path) | Mirrors | Type |
|---|----------------------|---------|------|
| 1 | `scripts/train_baseline_2d.sh` | `scripts/train_baseline.sh` | WSL bash |
| 2 | `scripts/train_baseline_2d.ps1` | `scripts/train_baseline.ps1` | Windows PS |
| 3 | `scripts/evaluate_baseline_2d.sh` | `scripts/train_baseline.sh` (env/splits guard) | WSL bash |
| 4 | `scripts/evaluate_baseline_2d.ps1` | `scripts/train_baseline.ps1` (env/splits guard) | Windows PS |
| 5 | `src/agentseg_reg/agents/segmentation_2d.py` | `src/agentseg_reg/agents/segmentation.py` | Python |
| 6 | `src/agentseg_reg/orchestrator_2d.py` | `src/agentseg_reg/orchestrator.py` (subclass) | Python |
| 7 | `scripts/run_growth_pipeline_2d.py` | `scripts/run_growth_pipeline.py` | Python |
| 8 | `scripts/run_pipeline_2d.py` | `scripts/run_pipeline.py` | Python |
| 9 | `docs/2d_track.md` | (new doc) | Markdown |

No existing file is modified. In particular these stay byte-for-byte unchanged:
`src/agentseg_reg/agents/segmentation.py`, `agents/base.py`, all other `agents/*.py`,
`src/agentseg_reg/orchestrator.py`, `src/agentseg_reg/lumiere_loader.py`,
`src/agentseg_reg/__init__.py`, `src/agentseg_reg/agents/__init__.py`,
`scripts/run_growth_pipeline.py`, `scripts/run_pipeline.py`, `scripts/train_baseline.{sh,ps1}`,
`scripts/setup_nnunet_env.{sh,ps1}`, `.env`, `.env.example`.

The new modules import directly from their specific submodules (e.g.
`from .agents.segmentation_2d import SegmentationAgent2D`,
`from agentseg_reg.orchestrator_2d import Orchestrator2D`,
`from agentseg_reg import load_patient, load_patients`) so no `__init__.py` needs editing.

---

## 2. Per-file conventions to mirror (grounded in the code read)

### 2.1 `scripts/train_baseline_2d.sh` and `scripts/train_baseline_2d.ps1`
Mirror `train_baseline.sh` / `train_baseline.ps1` EXCEPT: do NOT run
`nnUNetv2_plan_and_preprocess` (the `2d` plan already exists in
`nnUNet_preprocessed/Dataset002_LUMIEREBaseline/nnUNetPlans_2d/` — verified on disk). Run only
the training step.

- **Env var guard — identical to the 3D script.** Bash: `if [ -z "${nnUNet_raw:-}" ]; then echo
  "nnUNet_raw is not set. Run: source scripts/setup_nnunet_env.sh" >&2; exit 1; fi`. PS:
  `if (-not $env:nnUNet_raw) { Write-Error "..."; exit 1 }`. Do NOT source
  `setup_nnunet_env` from inside the script — mirror the 3D script, which requires the user to
  have sourced it first and errors otherwise. Env var names: `nnUNet_raw`,
  `nnUNet_preprocessed`, `nnUNet_results` (from `setup_nnunet_env.sh`).
- **splits_final.json guard — identical to the 3D script.** Bash: loop
  `"${nnUNet_preprocessed}"/Dataset"${DATASET_ID}"_*`, fail if a matching dir exists without
  `splits_final.json` and `SKIP_SPLIT_CHECK` is unset, with the same LUMIERE-leakage warning
  pointing to `scripts/prepare_lumiere_baseline.sh`. PS: same logic with `Get-ChildItem -Filter
  "Dataset${DatasetId}_*"` and `Test-Path`. (Verified: `splits_final.json` already exists, so this
  guard passes; keep it for safety/consistency.)
- **Parameters.** Dataset id and configuration are FIXED for the 2D track: `DATASET_ID=002`,
  `CONFIGURATION=2d`. Fold is parameterized with default 0: bash `FOLD="${1:-0}"`; PS
  `[string]$Fold = "0"` (optional positional, not mandatory). This matches the user's request
  "parameterize fold, default 0".
- **Train command:** `nnUNetv2_train 002 2d "$FOLD"` (bash) / `nnUNetv2_train 002 2d $Fold` (PS).
  Check `$?`/`$LASTEXITCODE` after (PS mirrors the 3D script's `if ($LASTEXITCODE -ne 0) { exit
  $LASTEXITCODE }`; bash uses `set -euo pipefail`).
- **Output echo:** tell the user the trained model lands in
  `$nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__2d/fold_$FOLD/` and to
  note the per-region (WT/TC/ET) validation Dice/HD95.
- **Header comment** mirrors the 3D script's usage block but states: 2D native config on
  dataset 002, no preprocessing (already done), resume with `--c`.

### 2.2 `scripts/evaluate_baseline_2d.sh` and `scripts/evaluate_baseline_2d.ps1`
A small helper that runs nnU-Net's built-in validation and points the user at the metrics file.
- Same env guard and `splits_final.json` guard as the train scripts (copy verbatim from
  `train_baseline.*`).
- Hardcode `DATASET_ID=002`, `CONFIGURATION=2d`, `FOLD=0` (validation is fold 0 by convention
  here; can accept an optional fold arg defaulting to 0 to match the train script's style).
- Run: `nnUNetv2_train 002 2d 0 --val`. (nnU-Net `--val` runs the trainer's validation on the
  fold's held-out split and writes `summary.json`.)
- After the command succeeds, print the absolute path to the resulting metrics file:
  `$nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__2d/fold_0/validation/summary.json`
  (bash: construct with `$nnUNet_results`; PS: with `$env:nnUNet_results` and `Join-Path`). Tell
  the user this JSON contains Dice + HD95 per region (WT/TC/ET), which are the 2D baseline numbers
  to compare against the 3D baseline.

### 2.3 `src/agentseg_reg/agents/segmentation_2d.py`
A near-verbatim copy of `segmentation.py` with two changes. Copy the ENTIRE 3D file and change
only:
- Module/class header docstring updated to say "2D (native nnU-Net 2d configuration)".
- `CONFIGURATION = "2d"` (was `"3d_fullres"`). Keep `DATASET_NAME = "Dataset002_LUMIEREBaseline"`,
  `TRAINER_NAME = "nnUNetTrainer"`, `PLANS_NAME = "nnUNetPlans"`, `FOLD = 0` identical.
- Class renamed `class SegmentationAgent2D(Agent):` but **`name = "segmentation"`** (unchanged —
  critical drop-in requirement, see §0).
- Everything else identical: the `nnUNet_results` resolution via
  `Path(os.environ.get("nnUNet_results", _fallback))` with `_repo_root =
  Path(__file__).resolve().parents[3]` (same parents[3] depth — the file lives at the same
  `agents/` path); the checkpoint guard returning `AgentResult(status=AgentStatus.FAILED, ...)` if
  `checkpoint_best.pth` is missing at
  `results_dir/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__2d/fold_0/checkpoint_best.pth`;
  the modality selection (followup else baseline) and the missing-files check for
  `("t1","t1c","t2","flair")`; the `out_dir = Path(scan_dir)/"predicted_seg"`; the lazy imports of
  `torch` and `nnUNetPredictor`; the identical `nnUNetPredictor(...)` kwargs
  (`tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True,
  device=device, verbose=False, verbose_preprocessing=False, allow_tqdm=False`); the CUDA/CPU
  device selection + warning; `initialize_from_trained_model_folder(str(model_folder),
  use_folds=(FOLD,), checkpoint_name="checkpoint_best.pth")`; the channel order
  `[t1, t1c, t2, flair]`; `predict_from_files(...)` with the same `save_probabilities=False,
  overwrite=True, num_processes_preprocessing=1, num_processes_segmentation_export=1`; reading
  back the mask with `nib.load`, `voxel_vol_mm3 = float(np.prod(img.header.get_zooms()[:3]))`; the
  **LUMIERE label convention** `0=background, 1=NCR, 2=edema, 3=ET` with regions WT=[1,2,3],
  TC=[1,3], ET=[3]; the volume computation in mm³; and the identical `AgentResult` return with
  `metrics={"volume_wt_mm3","volume_tc_mm3","volume_et_mm3"}` and
  `artifacts={"seg_mask": seg_mask_path}`. Imports: `from .base import Agent, AgentResult,
  AgentStatus, PipelineContext` (same as the 3D file).

### 2.4 `src/agentseg_reg/orchestrator_2d.py`
New thin subclass (see §0). Conventions:
- `from __future__ import annotations` and `import logging` (mirror orchestrator.py header).
- `from .orchestrator import Orchestrator` (import the 3D class from the existing, unmodified
  module — do NOT re-import the 3D agents or duplicate their wiring).
- `from .agents.segmentation_2d import SegmentationAgent2D`.
- `logger = logging.getLogger("orchestrator_2d")` (mirror the `logger = logging.getLogger
  ("orchestrator")` pattern in orchestrator.py; do NOT re-run `logging.basicConfig` here — the 3D
  module already configures root logging, and re-configuring could be surprising).
- Class:
  ```python
  class Orchestrator2D(Orchestrator):
      """2D track orchestrator: identical six-agent flow as Orchestrator, but swaps the
      segmentation agent for the native nnU-Net 2d configuration. See docs/2d_track.md."""
      def __init__(self, report_dir: str = "./reports"):
          super().__init__(report_dir=report_dir)
          self.segmentation = SegmentationAgent2D()
  ```
- No other overrides. `run_case`, `run_patient`, `_run_visit_agents`, `_run_step` are inherited.

### 2.5 `scripts/run_growth_pipeline_2d.py`
Mirror `run_growth_pipeline.py` exactly (argparse `--index`, `--patient_id`, `--limit`,
`--report_dir`; the `sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))`
bootstrap; the summary loop) with one change: import and instantiate the 2D orchestrator.
- Replace `from agentseg_reg import Orchestrator, load_patient, load_patients` with
  `from agentseg_reg import load_patient, load_patients` and
  `from agentseg_reg.orchestrator_2d import Orchestrator2D`.
- Replace `orchestrator = Orchestrator(report_dir=args.report_dir)` with
  `orchestrator = Orchestrator2D(report_dir=args.report_dir)`.
- Update the module docstring usage examples to reference `run_growth_pipeline_2d.py`.

### 2.6 `scripts/run_pipeline_2d.py`
Mirror `run_pipeline.py` exactly (argparse `--case_id`, `--baseline_dir`, `--followup_dir`,
`--report_dir`; `PipelineContext(...)`; `orchestrator.run_case(ctx)`; the summary print) with the
same import swap:
- `from agentseg_reg.orchestrator_2d import Orchestrator2D` and
  `from agentseg_reg.agents.base import PipelineContext` (instead of
  `from agentseg_reg import Orchestrator`).
- `orchestrator = Orchestrator2D(report_dir=args.report_dir)`.

### 2.7 `docs/2d_track.md`
New short doc. Sections:
- **What the 2D track is:** a parallel, additive track using nnU-Net v2's native `2d`
  configuration on the same `Dataset002_LUMIEREBaseline`; the 3D track is untouched.
- **No re-preprocessing needed:** `nnUNet_preprocessed/Dataset002_LUMIEREBaseline/nnUNetPlans_2d/`
  already exists (nnU-Net planned both `2d` and `3d_fullres` together), and `splits_final.json`
  (patient-grouped) is already in place — so the 2D track trains on the SAME dataset id `002`
  with NO new dataset and NO re-run of `nnUNetv2_plan_and_preprocess`.
- **How injection works:** `Orchestrator2D` subclasses `Orchestrator` and only swaps
  `self.segmentation` for `SegmentationAgent2D`; `orchestrator.py` is not modified.
- **WSL training commands:**
  ```
  cd /mnt/c/Users/sanja/Desktop/College/Sem\ 7/Project/agentseg-reg
  conda activate agentseg-reg
  source scripts/setup_nnunet_env.sh
  bash scripts/train_baseline_2d.sh           # trains fold 0 (default)
  # or: bash scripts/train_baseline_2d.sh 1    # a different fold
  ```
  Resume an interrupted run: `nnUNetv2_train 002 2d 0 --c`.
- **Metrics:** run
  `bash scripts/evaluate_baseline_2d.sh` (or the `.ps1`), which runs
  `nnUNetv2_train 002 2d 0 --val` and prints the path to
  `.../nnUNetTrainer__nnUNetPlans__2d/fold_0/validation/summary.json` containing Dice + HD95 per
  WT/TC/ET — the 2D baseline to compare against the 3D numbers.
- **Run the pipeline in 2D:**
  ```
  python scripts/run_growth_pipeline_2d.py --index data/lumiere_index.json --patient_id Patient-001
  python scripts/run_pipeline_2d.py --case_id <id> --baseline_dir <dir>
  ```
- **Estimated 2D training time note:** 2D trains substantially faster than 3D fullres per epoch
  (slice-based vs. full-volume patches), so a single fold typically completes in a fraction of
  the 24-48 GPU-hours the 3D track needs; exact time depends on GPU and epoch count, so watch the
  fold-0 progress log and use `--c` to resume if interrupted.

---

## 3. Implementation order (dependency-sequenced; each item leaves the repo buildable)

- [ ] 1. Create `src/agentseg_reg/agents/segmentation_2d.py` (§2.3). Copy the 3D agent, set
      `CONFIGURATION = "2d"`, rename class to `SegmentationAgent2D`, keep `name = "segmentation"`.
      Files: `src/agentseg_reg/agents/segmentation_2d.py`
      Verify: `python -c "import sys; sys.path.insert(0,'src'); from agentseg_reg.agents.segmentation_2d import SegmentationAgent2D as A; print(A.name, hasattr(A,'run'))"` prints `segmentation True`.

- [ ] 2. Create `src/agentseg_reg/orchestrator_2d.py` (§2.4). Subclass `Orchestrator`, swap
      `self.segmentation = SegmentationAgent2D()` in `__init__`. Depends on item 1.
      Files: `src/agentseg_reg/orchestrator_2d.py`
      Verify: `python -c "import sys; sys.path.insert(0,'src'); from agentseg_reg.orchestrator_2d import Orchestrator2D; o=Orchestrator2D(); print(type(o.segmentation).__name__, o.segmentation.name)"` prints `SegmentationAgent2D segmentation` and that `o.run_patient` / `o.run_case` exist.

- [ ] 3. Create `scripts/run_growth_pipeline_2d.py` (§2.5) and `scripts/run_pipeline_2d.py`
      (§2.6), wiring `Orchestrator2D`. Depends on item 2.
      Files: `scripts/run_growth_pipeline_2d.py`, `scripts/run_pipeline_2d.py`
      Verify: `python scripts/run_growth_pipeline_2d.py --help` and `python scripts/run_pipeline_2d.py --help` both print their argparse usage without import errors.

- [ ] 4. Create `scripts/train_baseline_2d.sh` and `scripts/train_baseline_2d.ps1` (§2.1) and
      `scripts/evaluate_baseline_2d.sh` and `scripts/evaluate_baseline_2d.ps1` (§2.2). Mirror the
      3D env/splits guards; no preprocessing step; train/validate `002 2d <fold>`.
      Files: `scripts/train_baseline_2d.sh`, `scripts/train_baseline_2d.ps1`, `scripts/evaluate_baseline_2d.sh`, `scripts/evaluate_baseline_2d.ps1`
      Verify (WSL): `bash -n scripts/train_baseline_2d.sh && bash -n scripts/evaluate_baseline_2d.sh` (syntax check). Verify (Windows): run the two `.ps1` files' parse via `pwsh -Command "Get-Command .\scripts\train_baseline_2d.ps1 | Out-Null"` (or `powershell -NoProfile -Command "& { . ./scripts/train_baseline_2d.ps1 -WhatIf } 2>&1 | Out-Null"` is not valid for non-CmdletBinding; instead confirm parse with the AST: `pwsh -Command "[System.Management.Automation.Language.Parser]::ParseFile('scripts/train_baseline_2d.ps1',[ref]$null,[ref]$null) | Out-Null"`).

- [ ] 5. Create `docs/2d_track.md` (§2.7). Documents the track, no-preprocessing note, WSL train /
      resume / validate commands, summary.json metrics path, and 2D pipeline entry scripts.
      Files: `docs/2d_track.md`
      Verify: open the file; confirm it contains the commands `nnUNetv2_train 002 2d 0`, the `--c` resume flag, the `--val` validation flag, and the `.../nnUNetTrainer__nnUNetPlans__2d/fold_0/validation/summary.json` path.

---

## 4. Verification commands to run after implementation

These use the project's real tooling. nnU-Net/torch are imported lazily inside `run()`, so import
checks do not require a GPU or the heavy stack to be importable at module load — but the
`nnunetv2` package IS installed in `.venv`, so a deeper check is also available.

### Static / import checks (run from the repo root on Windows PowerShell; or in WSL bash with
`python` swapped in):

1. **2D agent imports and is a drop-in (name + interface):**
   ```
   python -c "import sys; sys.path.insert(0,'src'); from agentseg_reg.agents.segmentation_2d import SegmentationAgent2D as A; from agentseg_reg.agents.segmentation import SegmentationAgent as B; print(A.name==B.name, A.name)"
   ```
   Expected: `True segmentation` (proves `name` matches the 3D agent, so verification/growth keying
   still works).

2. **2D orchestrator wires the 2D agent and inherits the run methods:**
   ```
   python -c "import sys; sys.path.insert(0,'src'); from agentseg_reg.orchestrator_2d import Orchestrator2D; from agentseg_reg.orchestrator import Orchestrator; o=Orchestrator2D(); print(issubclass(Orchestrator2D,Orchestrator), type(o.segmentation).__name__, callable(o.run_patient), callable(o.run_case), callable(o._run_visit_agents))"
   ```
   Expected: `True SegmentationAgent2D True True True`.

3. **Entry scripts parse and expose the same CLI:**
   ```
   python scripts/run_growth_pipeline_2d.py --help
   python scripts/run_pipeline_2d.py --help
   ```
   Expected: each prints its argparse usage (`--index`, `--patient_id`, `--limit`, `--report_dir`
   for the growth script; `--case_id`, `--baseline_dir`, `--followup_dir`, `--report_dir` for the
   single-visit script) with no import error.

### Regression / no-existing-code-changed check:

4. **Confirm no existing tracked file was modified** (run after implementation, before any commit):
   ```
   git status --porcelain
   git diff --stat
   ```
   Expected: only NEW (untracked) files appear under `scripts/`, `src/agentseg_reg/agents/`,
   `src/agentseg_reg/`, and `docs/`; the listed-protected files
   (`src/agentseg_reg/agents/segmentation.py`, `base.py`, other `agents/*.py`, `orchestrator.py`,
   `lumiere_loader.py`, `run_growth_pipeline.py`, `run_pipeline.py`, `train_baseline.{sh,ps1}`,
   `setup_nnunet_env.{sh,ps1}`, `.env`, `.env.example`, both `__init__.py` files) show NO diff.
   Targeted confirmation:
   ```
   git diff -- src/agentseg_reg/orchestrator.py src/agentseg_reg/agents/segmentation.py scripts/run_growth_pipeline.py scripts/train_baseline.sh scripts/train_baseline.ps1
   ```
   Expected: empty output (no changes).

### End-to-end behavioral check (requires the 2D checkpoint — the gate the whole track depends on):

5. **Train the 2D fold-0 model in WSL** (long-running; this is the real prerequisite for the
   segmentation agent to do real work, exactly as for the 3D track):
   ```
   cd /mnt/c/Users/sanja/Desktop/College/Sem\ 7/Project/agentseg-reg
   conda activate agentseg-reg
   source scripts/setup_nnunet_env.sh
   bash scripts/train_baseline_2d.sh
   ```
   Expected: `nnUNetv2_train 002 2d 0` runs to completion and writes
   `$nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__2d/fold_0/checkpoint_best.pth`.
   (Until this exists, `SegmentationAgent2D.run()` correctly returns FAILED via its checkpoint
   guard — the same graceful behavior the 3D agent has today.)

6. **Get the 2D metrics** (Dice + HD95 per WT/TC/ET):
   ```
   bash scripts/evaluate_baseline_2d.sh
   ```
   Expected: prints the path to
   `.../nnUNetTrainer__nnUNetPlans__2d/fold_0/validation/summary.json`; open it for the per-region
   numbers to compare against the 3D baseline.

7. **Run the 2D growth pipeline on one patient** (after step 5 completes):
   ```
   python scripts/run_growth_pipeline_2d.py --index data/lumiere_index.json --patient_id Patient-001
   ```
   Expected: the six-agent flow runs end-to-end using the 2D model, with the summary line showing
   the patient's visit count and growth status (mirrors the 3D `run_growth_pipeline.py` output
   shape exactly, since only the segmentation model differs).

### Notes / assumptions (gaps resolved by assumption rather than stalling)
- **No tests directory exists** in the repo (`tests/` is absent), and the project has no test
  runner configured (no `pyproject.toml`/`pytest.ini`/`tox.ini` at the repo root; deps are managed
  by `environment.yml` + `requirements.txt`). So there are no unit tests to extend; verification is
  via the import/CLI checks above plus the end-to-end WSL run. (If a test suite is added later, a
  `tests/test_segmentation_2d.py` mocking `nnUNetPredictor` to assert the `2d` configuration and
  identical metric keys would be the natural addition.)
- **Estimated 2D training time:** the user asked for an estimate. 2D is slice-based (no 3D patch
  sampling) and trains materially faster per epoch than 3D fullres; on a typical single GPU a
  fold-0 run is expected to take on the order of a few hours rather than the 24-48 GPU-hours of
  the 3D track, but exact time depends on GPU and epoch count — this is a guideline, not a
  guarantee, and is stated as such in `docs/2d_track.md`.
- **`name = "segmentation"` kept deliberately** so the 2D agent is a transparent drop-in for the
  retry loop (`orchestrator.py` lines 73-83), verification (`verification.py` line 42), and growth
  quantification (`growth_quantification.py` lines 120-142). This is the one place where a 2D
  agent intentionally shares the 3D agent's identity, and it is safe because only one orchestrator
  instance (3D or 2D) runs per process.
