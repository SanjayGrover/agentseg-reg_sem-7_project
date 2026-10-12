# AgentSeg-Reg

**An Agentic AI Framework for Automated Registration and Segmentation of Brain Tumors in Longitudinal MRI**

B.Tech 7th-semester project. Working dataset: BraTS (segmentation baseline) + LUMIERE (longitudinal
growth tracking — the project's current focus).

> **Direction update:** the team has shifted focus toward tracking tumor *growth* across visits,
> not just single-scan segmentation/registration. The five agents below are still the right
> foundation — they just now run once per follow-up visit instead of once per case — plus a new
> sixth agent (Growth Quantification) that isn't built yet. See the architecture discussion for the
> updated design; this README's checklist still reflects the original single-scan Phase 1, which is
> a prerequisite either way (you need a working baseline segmenter before growth tracking means
> anything).

## What this repo is, right now

This is the **environment + baseline scaffold** — Phase 1 of the project timeline. It does not yet
contain the agentic layer. The goal of this phase is:

1. A working nnU-Net v2 install and a BraTS subset converted to nnU-Net's expected format.
2. A trained baseline nnU-Net model, so you have a real Dice/HD95 number to compare every later
   agentic modification against.
3. A skeleton for the five agents (`src/agentseg_reg/agents/`) and the orchestrator, wired together
   but not yet doing real work — this is what Phase 2 onward fills in.

If you haven't seen the architecture this maps to, it's five agents behind one orchestrator:
Triage/QC → Registration → Segmentation → Verification/Refinement → Reporting, with a feedback loop
from Verification back to Registration or Segmentation on failure. A sixth agent — Growth
Quantification — now sits after all of a patient's visits are done, for the growth-tracking pivot.

## Repo layout

```
agentseg-reg/
├── environment.yml / requirements.txt   # reproducible env
├── .env.example                         # API key placeholders (orchestrator LLM, later phases)
├── data/
│   ├── README.md                        # BraTS + LUMIERE access instructions
│   └── scripts/
│       ├── download_brats_kaggle.sh     # fast-start route, no registration
│       ├── convert_to_nnunet_format.py  # BraTS folders -> nnU-Net raw dataset
│       ├── download_lumiere.sh          # longitudinal data, for growth tracking
│       ├── inspect_lumiere_structure.py # run BEFORE the indexer, verifies layout
│       ├── build_lumiere_index.py       # patient -> ordered visits -> lumiere_index.json
│       ├── convert_lumiere_to_nnunet.py # LUMIERE visits -> nnU-Net raw dataset (segmentation baseline)
│       └── make_patient_grouped_splits.py # patient-grouped CV folds — prevents visit leakage across folds
├── configs/
│   ├── dataset.json.template             # nnU-Net dataset.json reference
│   └── lumiere_modality_patterns.json    # editable — fix this, not the script, if LUMIERE's real filenames differ
├── scripts/
│   ├── setup_nnunet_env.sh              # exports nnU-Net env vars
│   ├── prepare_lumiere_baseline.sh      # convert + plan/preprocess + patient-grouped splits, LUMIERE route
│   ├── train_baseline.sh                # plan+preprocess+train, fold 0, 3d_fullres
│   ├── sanity_check.py                  # checks env, GPU, data before you burn a training run on it
│   ├── run_pipeline.py                  # wires the stub agents together, single visit
│   └── run_growth_pipeline.py           # runs the growth-tracking pipeline over lumiere_index.json
└── src/agentseg_reg/
    ├── orchestrator.py                  # sequential runner + retry loop + per-patient growth loop
    ├── lumiere_loader.py                # lumiere_index.json -> PatientContext objects
    └── agents/
        ├── base.py                      # Agent/PatientAgent base classes, PipelineContext, PatientContext, Visit
        ├── triage.py
        ├── registration.py
        ├── segmentation.py
        ├── verification.py
        ├── growth_quantification.py     # new agent 5 — patient-level, runs after all visits
        └── reporting.py
```

## Setup

```bash
# 1. Environment (conda recommended — nnU-Net pulls in a lot of pinned deps)
conda env create -f environment.yml
conda activate agentseg-reg
# or, without conda:
pip install -r requirements.txt

# 2. Get data — see data/README.md for the routes (BraTS: Kaggle fast-start vs. official Synapse;
#    LUMIERE: Kaggle mirror, for growth tracking)

# 3a. BraTS route: convert to nnU-Net's expected raw-dataset layout
python data/scripts/convert_to_nnunet_format.py \
    --brats_dir /path/to/raw/BraTS_data \
    --dataset_id 001 --dataset_name BraTSBaseline

# 3b. LUMIERE route: convert + plan/preprocess + patient-grouped splits in one go
source scripts/setup_nnunet_env.sh
bash scripts/prepare_lumiere_baseline.sh 002 LUMIEREBaseline 5

# 4. Sanity check before committing GPU time
python scripts/sanity_check.py --dataset_id 001   # or 002 for LUMIERE

# 5. Train the baseline (fold 0 only, to start)
bash scripts/train_baseline.sh 001 3d_fullres 0   # or 002 for LUMIERE

# 6. Once a baseline trains, confirm the skeleton pipeline wires together
python scripts/run_pipeline.py --case_id <some_case_id>
python scripts/run_growth_pipeline.py --index data/lumiere_index.json --patient_id Patient-001
```

## What "done" looks like for this phase

- [ ] `environment.yml` installs cleanly and `nnUNetv2_train -h` runs
- [ ] A BraTS or LUMIERE subset is converted and passes `sanity_check.py`
- [ ] Baseline fold-0 training completes and you have a Dice/HD95 number per sub-region (ET/TC/WT)
      logged somewhere you can cite in the report
- [ ] If trained on LUMIERE: confirm `splits_final.json` was written by
      `make_patient_grouped_splits.py` BEFORE training started — otherwise nnU-Net's default random
      split can leak a patient's visits across train/val and inflate your validation Dice
- [ ] `run_pipeline.py` / `run_growth_pipeline.py` run the stub agents in sequence without errors
      (they don't do real work yet — this just proves the orchestrator wiring, logging, and
      retry-loop plumbing work)

Everything past this point (making Triage, Registration, Verification actually do something) is
Phase 2+ — see the project timeline in the literature review document.

## Notes

- nnU-Net auto-configures architecture/patch size/preprocessing from the data — you should not need
  to hand-tune the baseline. Resist the urge to; the baseline's whole point is to be the boring,
  unmodified reference number.
- Train on a subset first. A full 5-fold nnU-Net run on all of BraTS/LUMIERE is a multi-day GPU job;
  don't discover a data-conversion bug on hour 30.
- `.env.example` includes a placeholder for an LLM API key because the orchestrator agent (Phase 2)
  will need one to plan/call tools. Nothing in this phase calls it yet.
