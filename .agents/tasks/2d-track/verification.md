# Verification — 2D Segmentation Track implementation

Environment notes:
- The project venv at `.venv` was created in **WSL** (`pyvenv.cfg`: `home = /usr/bin`,
  `version = 3.10.12`), so it is a Linux venv. The Python and `bash -n` checks below were
  therefore run through WSL using `.venv/bin/python`; the `.ps1` parse and git checks were
  run on Windows PowerShell.
- The package lives under `src/agentseg_reg/` and is **not** pip-installed editable, so
  `import agentseg_reg` requires `src` on the path. This is the **pre-existing** repo
  behavior for the 3D track as well (the 3D entry scripts set this up via
  `sys.path.insert(0, .../src)`), not something this change introduced. The "no breakage
  to 3D" check below confirms `import agentseg_reg` still works exactly as before when
  `src` is on the path.
- nnU-Net / torch are imported **lazily** inside the agent `run()` method, so these import
  checks do not require a GPU or the heavy inference stack at module-load time.

## 1. No breakage to the 3D package — `import agentseg_reg`

Command (WSL, from repo root):
```
PYTHONPATH=src .venv/bin/python -c "import agentseg_reg; print('OK', agentseg_reg.__file__)"
```
Result:
```
OK /mnt/c/Users/sanja/Desktop/College/Sem 7/Project/agentseg-reg/src/agentseg_reg/__init__.py
```
Plain `import agentseg_reg` from repo root **without** `src` on the path raises
`ModuleNotFoundError: No module named 'agentseg_reg'` — the same pre-existing behavior as
the untouched 3D track (the package is not installed editable; entry scripts add `src` to
`sys.path` themselves). No 3D behavior changed.

## 2. The new 2D orchestrator/agent imports cleanly and is a drop-in

Command (WSL):
```
PYTHONPATH=src .venv/bin/python -c "
from agentseg_reg.orchestrator_2d import Orchestrator2D
from agentseg_reg.orchestrator import Orchestrator
from agentseg_reg.agents.segmentation_2d import SegmentationAgent2D as A
from agentseg_reg.agents.segmentation import SegmentationAgent as B
o = Orchestrator2D()
print('issubclass', issubclass(Orchestrator2D, Orchestrator))
print('seg_type', type(o.segmentation).__name__)
print('name_matches_3d', A.name == B.name, A.name)
print('run_patient', callable(o.run_patient))
print('run_case', callable(o.run_case))
print('_run_visit_agents', callable(o._run_visit_agents))
"
```
Result:
```
issubclass True
seg_type SegmentationAgent2D
name_matches_3d True segmentation
run_patient True
run_case True
_run_visit_agents True
```
Confirms: `Orchestrator2D` subclasses `Orchestrator`, swaps in `SegmentationAgent2D`,
keeps the drop-in identity `name == "segmentation"` (matches the 3D agent, so
verification/growth keying still works), and inherits `run_patient` / `run_case` /
`_run_visit_agents`.

## 3. New entry scripts expose the same CLI (argparse `--help`)

Commands (WSL):
```
.venv/bin/python scripts/run_growth_pipeline_2d.py --help
.venv/bin/python scripts/run_pipeline_2d.py --help
```
Result for `run_growth_pipeline_2d.py --help`:
```
usage: run_growth_pipeline_2d.py [-h] --index INDEX [--patient_id PATIENT_ID] [--limit LIMIT]
                                 [--report_dir REPORT_DIR]
options:
  -h, --help            show this help message and exit
  --index INDEX         Path to lumiere_index.json
  --patient_id PATIENT_ID
                        Run just this one patient
  --limit LIMIT         Run at most this many patients
  --report_dir REPORT_DIR
```
Result for `run_pipeline_2d.py --help`:
```
usage: run_pipeline_2d.py [-h] --case_id CASE_ID --baseline_dir BASELINE_DIR [--followup_dir FOLLOWUP_DIR]
                          [--report_dir REPORT_DIR]
options:
  -h, --help            show this help message and exit
  --case_id CASE_ID
  --baseline_dir BASELINE_DIR
  --followup_dir FOLLOWUP_DIR
  --report_dir REPORT_DIR
```
Both print their argparse usage with no import error. The CLI args match the 3D
entry scripts (`run_growth_pipeline.py`: `--index/--patient_id/--limit/--report_dir`;
`run_pipeline.py`: `--case_id/--baseline_dir/--followup_dir/--report_dir`).

## 4. New `.sh` scripts pass `bash -n` (syntax check)

Commands (WSL):
```
bash -n scripts/train_baseline_2d.sh && echo "train_baseline_2d.sh OK"
bash -n scripts/evaluate_baseline_2d.sh && echo "evaluate_baseline_2d.sh OK"
```
Result:
```
train_baseline_2d.sh OK
evaluate_baseline_2d.sh OK
```

## 5. New `.ps1` scripts parse (PowerShell AST parser, no execution)

Command (Windows PowerShell):
```powershell
$errs = $null; $toks = $null
foreach ($f in @("scripts\train_baseline_2d.ps1","scripts\evaluate_baseline_2d.ps1")) {
  $null = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path $f), [ref]$toks, [ref]$errs)
  if ($errs -and $errs.Count -gt 0) { Write-Output "PARSE_ERROR $f"; $errs | ForEach-Object { Write-Output $_.Message } }
  else { Write-Output "PARSE_OK $f" }
}
```
Result:
```
PARSE_OK scripts\train_baseline_2d.ps1
PARSE_OK scripts\evaluate_baseline_2d.ps1
```

## 6. Only NEW untracked files; NO tracked file modified

Command (Windows PowerShell):
```
git status --porcelain
git diff --stat
git diff -- <protected files>
```
Result of `git status --porcelain`:
```
?? .agents/tasks/2d-track/
?? .agents/tasks/current-standing-report.md
?? docs/
?? scripts/evaluate_baseline_2d.ps1
?? scripts/evaluate_baseline_2d.sh
?? scripts/run_growth_pipeline_2d.py
?? scripts/run_pipeline_2d.py
?? scripts/train_baseline_2d.ps1
?? scripts/train_baseline_2d.sh
?? src/agentseg_reg/agents/segmentation_2d.py
?? src/agentseg_reg/orchestrator_2d.py
```
Every line is `??` (untracked/new). No tracked file is marked modified (`M`).
(`.agents/tasks/current-standing-report.md` is an artifact from an earlier workflow step,
not created by this implementation step.)

Result of `git diff --stat` (tracked files): **empty** (no output).

Result of `git diff --` on the protected files
(`orchestrator.py`, `agents/segmentation.py`, `agents/base.py`, `run_growth_pipeline.py`,
`run_pipeline.py`, `train_baseline.sh`, `train_baseline.ps1`, `setup_nnunet_env.sh`,
`setup_nnunet_env.ps1`, both `__init__.py`, `lumiere_loader.py`, `.env`, `.env.example`):
**empty** (no output).

The hard constraint holds: ADD NEW FILES ONLY; no existing 3D source file was modified.

## Files added by this step (all NEW)
- `src/agentseg_reg/agents/segmentation_2d.py` — 2D agent (nnU-Net `2d` config), drop-in (`name = "segmentation"`).
- `src/agentseg_reg/orchestrator_2d.py` — `Orchestrator2D(Orchestrator)`, swaps only `self.segmentation`.
- `scripts/run_growth_pipeline_2d.py` — 2D growth-tracking entry script.
- `scripts/run_pipeline_2d.py` — 2D single-case entry script.
- `scripts/train_baseline_2d.sh` / `.ps1` — `nnUNetv2_train 002 2d <fold>` (no preprocessing).
- `scripts/evaluate_baseline_2d.sh` / `.ps1` — `nnUNetv2_train 002 2d 0 --val`, prints `summary.json` path.
- `docs/2d_track.md` — track overview, no-preprocessing note, WSL train/resume/validate commands, 2D pipeline entry scripts.

## Not run (out of scope for this implementation step — require a GPU + trained checkpoint)
- Actual `nnUNetv2_train 002 2d 0` training (long-running; produces the checkpoint the agent guards on).
- `bash scripts/evaluate_baseline_2d.sh` (requires the trained fold-0 checkpoint).
- End-to-end `python scripts/run_growth_pipeline_2d.py ...` (requires the trained checkpoint).
  Until the 2D checkpoint exists, `SegmentationAgent2D.run()` correctly returns FAILED via its
  checkpoint guard — the same graceful behavior the 3D agent has today.
