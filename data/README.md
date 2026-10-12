# Getting BraTS / LUMIERE data

Three routes: BraTS for a single-timepoint segmentation baseline (Route A or B), LUMIERE for
longitudinal growth tracking (Route C) — and LUMIERE can ALSO serve as a segmentation-baseline
training set by itself (see `convert_lumiere_to_nnunet.py`), since it already provides a
per-visit segmentation mask.

## Route A — fast start, no registration (BraTS 2020 mirror on Kaggle)

Good enough for building and debugging this whole pipeline (data format hasn't changed structurally
since 2020: T1, T1ce, T2, FLAIR + a segmentation label per case).

```bash
pip install kaggle
# requires a Kaggle account + API token (kaggle.json) — see https://www.kaggle.com/docs/api
bash data/scripts/download_brats_kaggle.sh
```

This pulls the commonly-used `awsaf49/brats20-dataset-training-validation` mirror. Verify the
listing is still current on Kaggle before running — mirrors occasionally get taken down or renamed.

## Route B — official current-year data (Synapse, requires registration)

Needed if you want numbers that are directly comparable to the current BraTS leaderboard, or if
you want to use a specific 2023–2025 task (pediatric, meningioma, metastases, Africa, post-treatment).

1. Create an account at https://www.synapse.org
2. Find the current year's BraTS task page (search "BraTS 2025 Lighthouse" or the specific task,
   e.g. adult glioma / BraTS-GLI) and click **Register for challenge**.
3. Fill out the registration form (put "n/a" for fields that don't apply, e.g. team name).
4. You'll be added to the "BraTS Challenge Participants" Synapse team by email invite — check
   spam/junk if it doesn't arrive quickly.
5. Once added, generate a Synapse **personal access token** (Settings → Personal Access Tokens) and
   download via the `synapseclient` Python package:

   ```bash
   pip install synapseclient
   synapse login -u <username> --api-key <token>   # or synapse login and paste token when prompted
   synapse get -r syn<TASK_SYNAPSE_ID>              # ID is shown on the task's Synapse page
   ```

6. Some collections are also mirrored on **The Cancer Imaging Archive (TCIA)** — useful if you
   later want the longitudinal datasets (LUMIERE, Burdenko-GBM-Progression, MU-Glioma-Post) for
   registration/growth-tracking work, since those aren't part of the standard BraTS Synapse drop.

## Expected raw layout before conversion

Whichever route you use, you should end up with one folder per case, each containing four
modalities and (for training cases) a segmentation label:

```
BraTS_raw/
├── BraTS20_Training_001/
│   ├── BraTS20_Training_001_t1.nii.gz
│   ├── BraTS20_Training_001_t1ce.nii.gz
│   ├── BraTS20_Training_001_t2.nii.gz
│   ├── BraTS20_Training_001_flair.nii.gz
│   └── BraTS20_Training_001_seg.nii.gz
├── BraTS20_Training_002/
│   └── ...
```

`data/scripts/convert_to_nnunet_format.py` expects exactly this layout (case-prefixed filenames,
one folder per case) and will complain clearly if a modality is missing for a case, rather than
silently skipping it.

## Route C — longitudinal data, for the growth-tracking pipeline (LUMIERE)

BraTS is single-timepoint. Growth tracking needs multiple scans of the same patient over time —
LUMIERE (91 GBM patients, ~7 visits each, RANO expert labels included) is the best fit: unlike
Burdenko-GBM-Progression or UCSF-ALPTDG, it's **not gated behind a license/DUA approval wait**.

```bash
pip install kaggle   # if not already installed
bash data/scripts/download_lumiere.sh ./data/raw/lumiere
```

If that Kaggle mirror (`rodschermitg/lumiere-dataset`) is ever taken down, fall back to the
official source — no registration needed, just a direct download:
https://springernature.figshare.com/collections/The_LUMIERE_Dataset_Longitudinal_Glioblastoma_MRI_with_Expert_RANO_Evaluation/5904905

**Important — LUMIERE's exact file-naming convention isn't reliably documented outside the raw
download itself, and mirrors sometimes restructure it.** So the workflow here is deliberately
two steps instead of one blind conversion script:

```bash
# 1. See what you actually got, before trusting anything else
python data/scripts/inspect_lumiere_structure.py --lumiere_dir ./data/raw/lumiere

# 2. Build the patient -> visits index. If step 1's output doesn't match the
#    patterns in configs/lumiere_modality_patterns.json, edit that JSON file
#    (not the script) and re-run this until the warning count is low/zero.
python data/scripts/build_lumiere_index.py \
    --lumiere_dir ./data/raw/lumiere/train/train \
    --patterns_file configs/lumiere_modality_patterns.json \
    --out data/lumiere_index.json
```

`build_lumiere_index.py` never silently drops a file it can't match — it warns instead, so check
the warning count before assuming the index is complete. The resulting `lumiere_index.json` maps
each patient to an ordered list of visits (earliest = baseline, rest = follow-ups) — this is what
feeds the growth-tracking orchestrator's per-patient loop directly.

**Confirmed structure of the `rodschermitg/lumiere-dataset` Kaggle mirror** (patterns already
account for this — update this note if you're using a different source instead):
- Real data lives under `<download_dir>/train/train/Patient-XXX/week-XXX[-N]/` — note the doubled
  `train/train`, and pass that deeper path as `--lumiere_dir`, not the folder you downloaded to.
- Files are plain `.nii`, not `.nii.gz`.
- Each visit folder already contains, pre-skull-stripped: `t1_skull_strip.nii`,
  `ct1_skull_strip.nii` (post-contrast T1), `t2_skull_strip.nii`, `flair_skull_strip.nii`,
  plus `seg_mask.nii` (tumor segmentation — this mirror's repackaged automated-segmentation
  output), `brain_mask.nii`, and `tissue_seg.nii` (the latter two aren't tumor-relevant and are
  excluded by the indexer).
- `seg_mask.nii` label values are confirmed `[0, 1, 2, 3]` — very likely the standard contiguous
  BraTS-style convention (0=background, 1=necrotic/non-enhancing core, 2=edema, 3=enhancing tumor),
  matching DeepBraTumIA's documented three-region output. Not 100% independently confirmed which
  integer is NCR vs ED without the mirror's own conversion code — worth a quick visual sanity check
  (does label 3 track T1c hyperintensity, does label 2 track FLAIR hyperintensity) before this
  becomes load-bearing for anything beyond the baseline training run below.
- Patient numbering has gaps (e.g. Patient-006 doesn't appear in the first 17) — expected, not a
  bug in the indexer.
- There's a top-level `dataset.json` in the downloaded folder from whoever repackaged this mirror
  — worth a quick read to confirm what `seg_mask.nii`'s label convention actually is.

## Training a segmentation baseline directly on LUMIERE

Since LUMIERE already ships `seg_mask.nii` per visit, you don't strictly need BraTS at all to get
a baseline Dice/HD95 number — you can train nnU-Net on LUMIERE itself, treating every visit as one
training case. `data/scripts/convert_lumiere_to_nnunet.py` does this conversion.

**This has one real trap: patient leakage across cross-validation folds.** LUMIERE has multiple
visits per patient (up to 10+), and nnU-Net's default behavior is to generate a random 5-fold split
by case ID the first time training runs — with no idea that several case IDs are the same patient's
anatomy at different times. If two visits of one patient land in different folds, the model has
effectively seen that patient during "validation," and your reported Dice will be inflated relative
to what you'd see on a genuinely unseen patient.

`data/scripts/make_patient_grouped_splits.py` fixes this — it builds `splits_final.json` by
assigning each *patient's entire visit list* to one fold, never splitting a patient across train/val.
Run it after `nnUNetv2_plan_and_preprocess` but before `nnUNetv2_train` (the combined
`scripts/prepare_lumiere_baseline.sh` does this in the right order automatically, and
`scripts/train_baseline.sh` will refuse to proceed if it detects a missing `splits_final.json` for
an already-preprocessed dataset, rather than let nnU-Net silently generate a leaky one).

```bash
source scripts/setup_nnunet_env.sh
bash scripts/prepare_lumiere_baseline.sh 002 LUMIEREBaseline 5
bash scripts/train_baseline.sh 002 3d_fullres 0
```
