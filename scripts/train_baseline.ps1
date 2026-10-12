# Plan, preprocess, and train the boring, unmodified nnU-Net baseline.
# This number is what every later agentic modification gets compared against —
# resist tuning it by hand; the whole point is that nnU-Net self-configures.
#
# Usage: .\scripts\train_baseline.ps1 <dataset_id> <configuration> <fold>
#   e.g. .\scripts\train_baseline.ps1 002 3d_fullres 0
#
# To bypass the patient-grouped-split check (e.g. for plain BraTS, where one
# scan per case means it doesn't apply):
#   $env:SKIP_SPLIT_CHECK = "1"; .\scripts\train_baseline.ps1 001 3d_fullres 0

param(
    [Parameter(Mandatory = $true, Position = 0)][string]$DatasetId,
    [Parameter(Mandatory = $true, Position = 1)][string]$Configuration,
    [Parameter(Mandatory = $true, Position = 2)][string]$Fold
)

$ErrorActionPreference = "Stop"

if (-not $env:nnUNet_raw) {
    Write-Error "nnUNet_raw is not set. Run: .\scripts\setup_nnunet_env.ps1"
    exit 1
}

# If this dataset has already been plan_and_preprocess'd (preprocessed dir
# exists) but has no splits_final.json yet, stop here rather than let nnU-Net
# silently generate its own random split on the next line. This matters for
# the LUMIERE route, where several case IDs can be the same patient at
# different visits — a random split can leak a patient across train/val and
# inflate validation Dice. See data/scripts/make_patient_grouped_splits.py.
if (-not $env:SKIP_SPLIT_CHECK) {
    $matchingDirs = Get-ChildItem -Path $env:nnUNet_preprocessed -Directory `
        -Filter "Dataset${DatasetId}_*" -ErrorAction SilentlyContinue
    foreach ($d in $matchingDirs) {
        $splitsPath = Join-Path $d.FullName "splits_final.json"
        if (-not (Test-Path $splitsPath)) {
            Write-Warning "$($d.FullName) exists but has no splits_final.json yet."
            Write-Warning "If this is the LUMIERE dataset, run .\scripts\prepare_lumiere_baseline.ps1"
            Write-Warning "(or data/scripts/make_patient_grouped_splits.py directly) FIRST -- otherwise"
            Write-Warning "nnU-Net will generate a random split that can leak a patient's visits across"
            Write-Warning "train/val and inflate your validation Dice."
            Write-Warning "If you're training on single-scan-per-case BraTS instead, this doesn't apply"
            Write-Warning "-- rerun with: `$env:SKIP_SPLIT_CHECK = '1'; .\scripts\train_baseline.ps1 ..."
            exit 1
        }
    }
}

Write-Host "== Step 1/3: extract fingerprint + plan + preprocess =="
nnUNetv2_plan_and_preprocess -d $DatasetId --verify_dataset_integrity
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== Step 2/3: train =="
Write-Host "(this is the long part -- hours, on a single fold, even on a decent GPU;"
Write-Host " start with one fold, not the full 5-fold cross-validation, until the"
Write-Host " whole pipeline is confirmed to work end-to-end)"
nnUNetv2_train $DatasetId $Configuration $Fold
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== Step 3/3: done =="
Write-Host "Trained model + logs are under `$env:nnUNet_results. Note the validation"
Write-Host "Dice/HD95 it reports per sub-region (WT/TC/ET) -- that is the baseline"
Write-Host "number for the project report."
