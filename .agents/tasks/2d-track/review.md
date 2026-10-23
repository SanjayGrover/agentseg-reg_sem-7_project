# Additive 2D nnU-Net segmentation track (dataset 002, native `2d` config)

This change adds a parallel 2D track so the six-agent pipeline can run with nnU-Net v2's native
`2d` configuration instead of `3d_fullres`, on the same `Dataset002_LUMIEREBaseline`, without
modifying any 3D source file. The 2D agent is a near-verbatim copy of the 3D `SegmentationAgent`
with `CONFIGURATION = "2d"`, and it is injected by a thin `Orchestrator2D(Orchestrator)` subclass
that swaps only `self.segmentation` — every other part of the flow (the per-visit retry loop,
verification, growth quantification, reporting) is inherited unchanged. The training and
validation shell scripts mirror the 3D pair (same env-var and `splits_final.json` guards) but
drop the `plan_and_preprocess` step, since the `nnUNetPlans_2d` preprocessed folder already
exists. Verification was import / `--help` / `bash -n` / `.ps1` parse-level plus a clean-git
check; the GPU and end-to-end inference runs were intentionally not done because the 2D
fold-0 checkpoint does not exist yet.

**Watch for:** the 3D and 2D agents both write predictions to `<scan_dir>/predicted_seg/` with
overwrite enabled and the same output filename, so pointing the two tracks at the same scan
directory silently overwrites one mask with the other — pick one track per scan directory or
namespace the 2D output.

**Verdict**: APPROVED

## High-level view

Injection is done by subclassing, not by editing `orchestrator.py`. `Orchestrator` hard-codes
`self.segmentation = SegmentationAgent()` in `__init__` with no constructor parameter or
overridable factory, so `Orchestrator2D` calls `super().__init__()` (wiring the other five agents
exactly as the 3D orchestrator) and then overwrites that one attribute with
`SegmentationAgent2D()`, inheriting `run_case`, `run_patient`, `_run_visit_agents`, and
`_run_step` unchanged. The 3D `SegmentationAgent` that `super().__init__()` briefly creates is
free to discard — `Agent` defines no `__init__` and all GPU/nnU-Net loading is lazy inside
`run()`.

`SegmentationAgent2D` is a deliberate near-verbatim copy of the 3D agent, differing only in
`CONFIGURATION = "2d"` and the class name, and it keeps the `name = "segmentation"` identity and
the same metric/artifact keys so verification and growth quantification work unchanged. The
duplication is the accepted cost of the additive constraint — a shared base parameterized by
config would require editing `segmentation.py`.

The `train_baseline_2d.{sh,ps1}` and `evaluate_baseline_2d.{sh,ps1}` scripts keep the 3D pair's
env and `splits_final.json` guards, hardcode `002`/`2d`, parameterize fold (default `0`), and run
`nnUNetv2_train` only — no `plan_and_preprocess`, since the `nnUNetPlans_2d` folder already
exists. The eval scripts run `--val` and print the path to the per-region (WT/TC/ET) Dice + HD95
`summary.json`. Both ship as a `.sh` + `.ps1` pair.

The 2D entry scripts (`run_pipeline_2d.py`, `run_growth_pipeline_2d.py`) mirror the 3D entry
scripts argument-for-argument and swap only the orchestrator import/instantiation. `docs/2d_track.md`
covers the track, the no-reprocessing note, the WSL train/resume/validate commands, the 2D
pipeline commands, and an estimated training-time note (2D is slice-based, so a single fold is a
fraction of the 3D track's 24–48 GPU-hours) — directly answering the user's WSL + estimate asks.

Verification is static: there is no project test suite, and the real behavioral run (training +
inference) is gated on a GPU and a checkpoint that doesn't exist yet. The evidence (package
import, orchestrator wiring, both entry scripts' `--help`, `bash -n`, `.ps1` parse, clean git
check) is present and credible. What was not run is the GPU/end-to-end path; the checkpoint guard
makes that safe by returning FAILED gracefully until `checkpoint_best.pth` exists.

The one caveat worth carrying forward: both segmentation tracks target the same
`<scan_dir>/predicted_seg/` output path with `overwrite=True`, so the tracks must not both be
pointed at the same scan directory.

<details>
<summary>Issues (1)</summary>

1. **Shared `predicted_seg/` output path** — the 3D and 2D agents write to the same
   `<scan_dir>/predicted_seg/` directory with `overwrite=True` and the same case-named file, so
   running the second track over a directory the first already processed silently replaces that
   mask; a downstream growth/verification result could then point at a mask from the wrong track.
   Add a one-line note in `docs/2d_track.md` that the tracks share this path and should not both
   target the same scan directory, or namespace the 2D output (e.g. `predicted_seg_2d/`), which is
   safe because downstream agents read `seg_mask` from the agent result, not a hardcoded path.

</details>

<details>
<summary>Details</summary>

### Additive constraint and injection via `Orchestrator2D` subclass

The hard constraint holds: `git diff --stat` on tracked files is empty and `git status --porcelain`
shows only `??` (untracked) entries, so the protected 3D files (`segmentation.py`, `base.py`, the
other `agents/*.py`, `orchestrator.py`, `lumiere_loader.py`, both `__init__.py`, the 3D entry
scripts, `train_baseline.{sh,ps1}`, `setup_nnunet_env.{sh,ps1}`, `.env`, `.env.example`) are
byte-for-byte unchanged.

The injection is the cleanest option available given that constraint:

```
run_pipeline_2d.py / run_growth_pipeline_2d.py
        │  (only diff vs 3D entry scripts: instantiate Orchestrator2D)
        ▼
Orchestrator2D(Orchestrator)
        │  super().__init__() wires triage / registration / verification /
        │  growth / reporting exactly as the 3D orchestrator (unchanged)
        └── self.segmentation = SegmentationAgent2D()      ← the only swap
                    │
                    ▼  CONFIGURATION = "2d"   (3D agent: "3d_fullres")
        nnUNet_results/Dataset002_LUMIEREBaseline/
            nnUNetTrainer__nnUNetPlans__2d/fold_0/checkpoint_best.pth
```

`Orchestrator` offers no constructor parameter or overridable factory for the segmentation agent,
so editing `orchestrator.py` (the only other way to inject) was off the table by the additive
rule; the subclass is the minimal mechanism. The 3D `SegmentationAgent` that
`super().__init__()` instantiates before the override is discarded — `Agent` (base.py) defines no
`__init__`, so constructing it is a no-op, and its heavy work is lazy inside `run()`.

### `SegmentationAgent2D`: a near-verbatim `2d`-config copy of the 3D agent

A line-level diff of `segmentation.py` against `segmentation_2d.py` shows exactly one behavioral
change — `CONFIGURATION = "3d_fullres"` → `"2d"` — plus the class rename and docstring; every
other code path is identical.

The checkpoint guard is the load-bearing piece for the "no checkpoint yet" state: it resolves
`results_dir / Dataset002_LUMIEREBaseline / nnUNetTrainer__nnUNetPlans__2d / fold_0 /
checkpoint_best.pth` (the exact path the task specified) and returns
`AgentResult(status=AgentStatus.FAILED, ...)` if it is absent, rather than crashing. This is the
same graceful behavior the 3D agent has, and it is what makes the rest of the pipeline runnable
before the GPU model exists.

The volume computation is faithful to the LUMIERE convention `0=background, 1=NCR, 2=edema,
3=ET` with regions WT=[1,2,3], TC=[1,3], ET=[3], each multiplied by
`voxel_vol_mm3 = prod(header.get_zooms()[:3])`. A native `2d` model still reconstructs its
per-slice predictions into the original 3D voxel grid (nnU-Net writes a full NIfTI), so using all
three zooms for the voxel volume is valid here, not a 3D-only assumption.

The deliberate duplication is a trade-off the plan records explicitly: a shared base
parameterized by configuration would have avoided the copy, but it would require editing
`segmentation.py`, which the additive constraint forbids. Keeping `name = "segmentation"`
(identical to the 3D agent) is the one intentional identity collision — safe because only one
orchestrator instance runs per process — and it is what lets verification and growth
quantification, which key on `ctx.results["segmentation"]` and the `volume_*_mm3` / `seg_mask`
keys, work with no change.

### Training and validation scripts: mirror the 3D pair, no re-preprocessing

`train_baseline_2d.sh`/`.ps1` keep the 3D script's `nnUNet_raw` env guard and
`splits_final.json` patient-leakage guard, hardcode `002`/`2d`, parameterize fold with default
`0`, and run only `nnUNetv2_train "$DATASET_ID" "$CONFIGURATION" "$FOLD"`. The
`nnUNetv2_plan_and_preprocess` step is intentionally absent — the `nnUNetPlans_2d` preprocessed
folder already exists, so re-running it would be wasted work and could disturb the
patient-grouped split.

`evaluate_baseline_2d.sh`/`.ps1` share the same env and splits guards, run
`nnUNetv2_train 002 2d <fold> --val`, and print the absolute path to
`.../nnUNetTrainer__nnUNetPlans__2d/fold_<fold>/validation/summary.json`, telling the user it
holds the per-region (WT/TC/ET) Dice + HD95 to compare against the 3D baseline. There is no 3D
`evaluate_baseline.*` counterpart; these are new helpers that follow the same dual-script and
guard conventions as the train pair.

### Verification posture and what was not run

The coder's evidence is present and credible (package import, orchestrator wiring and drop-in
identity, both entry scripts' `--help`, `bash -n` on both `.sh`, AST-parse on both `.ps1`, and a
clean git check). There is no project test suite or test runner config; the checks above are the
static level available without a GPU.

Not tested (and reasonably so, since they require a GPU and the not-yet-existing checkpoint):
actual `nnUNetv2_train 002 2d 0` training, the `bash scripts/evaluate_baseline_2d.sh` validation
run, and an end-to-end `python scripts/run_growth_pipeline_2d.py ...` on a real patient. Until
the 2D `checkpoint_best.pth` exists, `SegmentationAgent2D.run()` returns FAILED via the
checkpoint guard — the same graceful behavior the 3D agent has today — so the pipeline runs
without crashing and simply reports segmentation as not-yet-trained. The `.sh`/`.ps1` were
syntax-checked only, not executed.

### Shared `predicted_seg/` output path between the two tracks (confirmed)

Both `SegmentationAgent` and `SegmentationAgent2D` set `out_dir = Path(scan_dir) / "predicted_seg"`
and call `predictor.predict_from_files(..., [str(out_dir)], save_probabilities=False,
overwrite=True, ...)`, and nnU-Net names its output after the case, so a 2D run over a directory
the 3D track already segmented overwrites the 3D `predicted_seg/<case>.nii.gz` in place. The
in-process case cannot happen (only one orchestrator runs per process, as the docs state), but a
user comparing the two tracks on the same cohort directory would silently clobber one mask with
the other, and a growth/verification result computed from a stale run could then point at a mask
from the wrong track. This is the one behavioral gap the additive design leaves open; it is
non-blocking because the intended usage is one track at a time, but a one-line note in
`docs/2d_track.md` (or namespacing the 2D output directory) would close it.

</details>

<details>
<summary>File map</summary>

- `src/agentseg_reg/agents/segmentation_2d.py` — new 2D agent; near-verbatim copy of
  `segmentation.py` with `CONFIGURATION = "2d"` and class `SegmentationAgent2D`; keeps
  `name = "segmentation"`, the checkpoint guard, and the WT/TC/ET mm³ volume computation.
- `src/agentseg_reg/orchestrator_2d.py` — new `Orchestrator2D(Orchestrator)` subclass that swaps
  only `self.segmentation` for `SegmentationAgent2D`; inherits the full six-agent flow.
- `scripts/run_pipeline_2d.py` — new single-case entry script; mirrors `run_pipeline.py` CLI,
  instantiates `Orchestrator2D`.
- `scripts/run_growth_pipeline_2d.py` — new growth-tracking entry script; mirrors
  `run_growth_pipeline.py` CLI, instantiates `Orchestrator2D`.
- `scripts/train_baseline_2d.sh` / `.ps1` — new; `nnUNetv2_train 002 2d <fold>` (default fold 0),
  3D-pair env + splits guards, no preprocessing step.
- `scripts/evaluate_baseline_2d.sh` / `.ps1` — new; `nnUNetv2_train 002 2d <fold> --val`, prints
  the `summary.json` path (Dice + HD95 per WT/TC/ET).
- `docs/2d_track.md` — new; track overview, no-reprocessing note, WSL train/resume/validate
  commands, 2D pipeline commands, estimated training-time note.
- `.agents/tasks/2d-track/{plan.md,verification.md}` — task artifacts (plan + coder verification
  evidence), not part of the shipped code.

No existing tracked file was modified. Full diff of the new code is available via
`git -C <repo> diff --no-index <3d-file> <2d-file>` for the paired modules, and the untracked set
via `git status --porcelain`.

</details>
