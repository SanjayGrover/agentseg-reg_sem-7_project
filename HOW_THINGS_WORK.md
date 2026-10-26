# How Things Work — AgentSeg-Reg

A walkthrough of the six agents in the pipeline: what each one does and why it's there.

---

## Shared plumbing (so the per-agent sections make sense)

Every agent has the same contract: it takes a context and returns an `AgentResult` with `status`, `message`, `metrics`, and `artifacts`. The `status` is one of three values that drive control flow:

- **`OK`** — step succeeded, downstream agents proceed
- **`FAILED`** — step couldn't produce a result; downstream agents must degrade gracefully
- **`FLAGGED`** — step produced a result *but* a quality check rejected it; this is the only status that triggers the retry loop

Two context types carry state:

- **`PipelineContext`** — per visit. Holds `case_id`, the baseline + follow-up scan dirs and modality paths, a `results` dict keyed by agent name, and `retry_counts`.
- **`PatientContext`** — per patient. Holds the sorted `visits` list, the `baseline` visit, a `per_visit_results` dict (visit_id → results), and the final `growth_result`/`report_result`.

Agents that work per-visit subclass `Agent` (have `run(ctx)`); the one that works per-patient subclasses `PatientAgent` (has `run_patient(ctx)`).

The whole tumor is measured in three BraTS-standard sub-regions, defined by LUMIERE label integers (this convention appears identically in segmentation, verification, and growth):

```
0 = background
1 = NCR/NET  (necrotic / non-enhancing core)   — part of TC
2 = edema     (peritumoral)                      — WT outer ring
3 = ET        (enhancing tumor)

WT (Whole Tumor)     = labels {1,2,3}
TC (Tumor Core)      = labels {1,3}
ET (Enhancing Tumor) = label {3}
```

## The flow

`run_patient` loops over visits and runs the per-visit chain once each, then runs the two patient-level agents once at the end:

```
per visit:   Triage → Registration → Segmentation → Verification
                                       ↑__________________|  (FLAGGED → retry, max 2)
per patient: GrowthQuantification → Reporting
```

---

## Agent 1 — Triage (`triage.py`, name `"triage"`)

**How it works.** It picks the scan being processed this round (follow-up if present, else baseline) and does two things. First, completeness: it checks all four required modalities (`t1`, `t1c`, `t2`, `flair`) are both in the index and on disk. It has two paths — a resolved-path path (LUMIERE, via `run_growth_pipeline`) and a glob path (raw BraTS folder, via `run_pipeline`). Second, quality: `_compute_quality_metrics` estimates SNR from the T1c volume — signal region is the `brain_mask.nii` if present, else voxels above the 5th percentile of non-zero intensities; noise is the std of a 10×10×10 background-air corner patch. `snr = mean_signal / bg_std`, and `quality_score = snr/(snr+20)` (a logistic squashed to `[0,1]`). SNR < 2.0 → `FAILED`; otherwise `OK` with the quality score.

**Why we use it.** Garbage in, garbage out. A corrupted scan or a scan where skull-stripping silently failed would feed straight into registration and segmentation and produce confidently wrong volumes. Triage is a cheap CPU check that fails fast *before* the expensive GPU step, and it's the gatekeeper — if triage `FAILED`, the orchestrator stops that visit before registration/segmentation even run.

---

## Agent 2 — Registration (`registration.py`, name `"registration"`)

**How it works.** For the baseline visit there's nothing to register to, so it's a no-op and returns `OK`. For a follow-up, it aligns the follow-up T1c to the baseline T1c in two stages:

- **Stage 1 — Affine:** `sitk.ImageRegistrationMethod` with Mattes Mutual Information (50 histogram bins, 1% random sampling, linear interpolation), gradient descent (lr=1.0, 100 iters), and a moments-based `CenteredTransformInitializer` on an `AffineTransform(3)`. This captures global position/orientation/scale.
- **Stage 2 — BSpline:** same metric, 50 iters, a `BSplineTransformInitializer` whose mesh size is ~`image_extent/20` (≈20 mm control-point spacing), seeded from the affine result via `SetMovingInitialTransform`. This captures local deformation (resection cavity, edema shifts).

It then composes affine+BSpline, converts to a displacement field, and computes the Jacobian determinant. If >5% of voxels are negative (a physically impossible fold), it auto-falls back to affine-only and records `jacobian_fallback=1`. The chosen transform is resampled onto all four follow-up modalities (linear interp) and the seg mask (nearest-neighbor) into `<followup_scan_dir>/registered/`. Metrics: `jacobian_min`, `jacobian_mean`, `jacobian_neg_fraction`, `jacobian_fallback`.

**Why we use it.** Longitudinal growth comparison only makes sense if every visit is in the same coordinate frame. Head pose, scanner differences, resection cavities, and edema all shift the anatomy between visits; without alignment, a volume delta would just measure misalignment, not growth. Two-stage affine+BSpline is the standard classical recipe, and the Jacobian fallback makes it robust without anyone eyeballing the deformation fields. Crucially this is **classical optimization, not a learned model** — no training, no checkpoint, no GPU — which is why there's no "train registration" step in your setup.

---

## Agent 3 — Segmentation (`segmentation.py` / `segmentation_2d.py`, name `"segmentation"`)

**How it works.** First a checkpoint guard: if `checkpoint_best.pth` isn't where it expects (`nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__2d/fold_0/` for the 2D agent), it returns `FAILED` with a clear message instead of crashing — this is what lets the pipeline be wired and tested before a trained model exists. It selects the scan's modalities (follow-up else baseline), verifies all four files exist, then lazily imports `torch` and `nnUNetPredictor` (kept out of module top-level so import checks don't need a GPU). It picks CUDA if available, else CPU with a warning, initializes the predictor from the trained model folder (fold 0, `checkpoint_best.pth`), and runs `predict_from_files` with channel order `[t1, t1c, t2, flair]` (matching the conversion script). Output goes to `<scan_dir>/predicted_seg_2d/` (namespaced separately from the 3D track's `predicted_seg/` so the two tracks don't overwrite each other). It reads the predicted mask back, computes voxel volume from the header zooms, and returns `OK` with `volume_wt_mm3`/`volume_tc_mm3`/`volume_et_mm3` and the `seg_mask` artifact. The 2D variant differs from the 3D one only in `CONFIGURATION="2d"` and the output dir name; it keeps `name="segmentation"` so it's a transparent drop-in.

**Why we use it.** This is the actual tumor measurement — the one learned component in the whole pipeline. nnU-Net v2 is the standard backbone because it auto-configures architecture, patch size, and intensity normalization from the data and gives strong baselines out of the box. WT/TC/ET follow the BraTS convention so your numbers are comparable to literature and feed the RANO rules in growth. The 2D track exists as a faster-to-train parallel baseline to compare against 3D fullres.

---

## Agent 4 — Verification (`verification.py`, name `"verification"`)

**How it works.** It pulls `ctx.results["segmentation"]` and `ctx.results["registration"]`. If segmentation produced nothing (`None` or `FAILED`), it returns `OK` with "nothing to verify" — it doesn't block. Otherwise it runs two plausibility checks:

- **Check 1 — WT volume bounds:** `volume_wt_mm3` must be in `[100, 300000]` mm³. Below 100 → likely an empty/failed mask; above 300000 → likely a whole-brain segmentation error.
- **Check 2 — connected components:** it loads the seg mask, makes a binary WT mask (`np.isin([1,2,3])`), runs `scipy.ndimage.label`, and requires ≤3 components — more than three disconnected islands is anatomically implausible for GBM.

It also forwards a *warning* (never a flag) if registration's `jacobian_neg_fraction > 0.05`, since registration already fell back to affine in that case. Any failed check → `FLAGGED`; otherwise `OK`.

**Why we use it.** Segmentation models occasionally emit degenerate outputs — an empty mask, a whole-brain mask, scattered noise islands — that would silently corrupt growth quantification (a "100% regression" that's really just an empty mask, or "massive growth" that's really the whole brain). Verification is the quality gate that catches these. The choice of `FLAGGED` over `FAILED` is deliberate: `FLAGGED` is the one status that drives the agentic retry loop — the orchestrator re-runs Registration → Segmentation → Verification, hoping a re-registration fixes the bad seg. (The docstring flags a Phase 4 TODO: instead of just retrying, call SAM-Med3D/SAM-Brain3D to refine flagged regions.)

---

## Agent 5 — Growth Quantification (`growth_quantification.py`, name `"growth_quantification"`, PatientAgent)

**How it works.** This is a `PatientAgent` — it runs once per patient, after all visits are done. It builds a timeline across visits: for each visit it prefers the SegmentationAgent's output (if `OK` with a `volume_wt_mm3`, it reuses the already-computed volumes directly); otherwise it falls back to the LUMIERE ground-truth `seg_mask.nii` at `visit.seg` and recomputes WT/TC/ET. It needs ≥2 visits with usable data or it `FAILED`s. It sorts by week, takes the first visit as baseline, and classifies each visit with a baseline-relative RANO proxy:

```
BASELINE     — the first visit
PROGRESSION  — WT increased ≥ 25% vs baseline WT
RESPONSE     — WT decreased ≥ 50% vs baseline WT
STABLE       — otherwise
```

It then renders a matplotlib timeline PNG (WT solid blue, TC dashed orange, ET dotted purple, with per-visit scatter points colored by RANO status: blue/green/yellow/red) to `reports/<patient_id>_growth_timeline.png`. Flat metrics: `n_visits_with_data`, `baseline_wt_mm3`, `final_wt_mm3`, `wt_change_pct`.

**Why we use it.** This is the actual clinical deliverable — the whole point of the project: is the tumor growing, responding, or stable across the patient's visits? RANO is the standard response-assessment criteria for glioblastoma, and baseline-relative (not visit-to-visit) is how clinicians actually assess response. It's a `PatientAgent` rather than a per-visit `Agent` because growth is inherently cross-visit — you can't classify one visit's status without the baseline. The ground-truth fallback is a double-edged convenience: it lets the end-to-end flow produce a timeline before the model is trained, but as the standing report notes it "defeats the purpose of the agentic pipeline" since it's using the human annotation, not the model's. Note these are volume-based *proxies* — the true RANO uses sum of diameters; that's a Phase 4 item.

---

## Agent 6 — Reporting (`reporting.py`, name `"reporting"`)

**How it works.** It has both a per-visit `run()` (used by `run_case`) and a per-patient `run_patient()` (used by `run_patient` — the actual deliverable). `run_patient()` writes `<patient_id>_growth_report.json` containing the patient id, visit count, a per-visit breakdown (each visit's week, `is_baseline` flag, and every agent's status/message/metrics/artifacts for that visit), plus the final growth result. `run()` writes the per-visit `<case_id>_report.json` with steps + `retry_counts`.

**Why we use it.** It persists the full audit trail. The growth report is the human-readable answer; the per-visit steps let you trace *why* a classification came out the way it did — which visit failed triage, which needed a retry, what the Jacobian warning was. Without it, a run is a transient console log.

---

## What makes this "agentic" rather than a plain pipeline

The orchestrator is where that lives. `_run_step` wraps each agent's `run`, stores the result under `ctx.results[agent.name]`, and downstream agents read by that name (`verification.py` does `ctx.results.get("segmentation")`). That loose name-based coupling is exactly why the 2D agent can be a drop-in — same `name="segmentation"`, same metric keys.

The one feedback loop is in `_run_visit_agents`:

```python
retries = 0
while ctx.results["verification"].status == AgentStatus.FLAGGED and retries < MAX_RETRIES:  # 2
    self._run_step(self.registration, ctx)   # re-register
    self._run_step(self.segmentation, ctx)  # re-segment
    self._run_step(self.verification, ctx)  # re-verify
    retries += 1
```

A downstream agent's verdict (verification `FLAGGED`) drives upstream re-execution (registration + segmentation). The pipeline reacts to its own quality assessment instead of blindly marching forward — that's the agentic behavior. It's deliberately a *deterministic* loop right now (the orchestrator docstring says "plain Python control flow, not an LLM planner — deliberate"); Phase 3 would replace the hard-coded retry choice with LLM reasoning over which step to retry and why, and Phase 4 would add SAM-based refinement instead of a bare retry.

## Tying it together

Registration needs no training because it's a classical optimizer that runs inline; segmentation is the only learned piece; and the agents are ordered so each one's output is exactly what the next one needs:

> triage gates bad inputs → registration aligns → segmentation measures → verification quality-gates → growth aggregates → reporting persists
