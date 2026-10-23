# Train the parallel 2D track: nnU-Net v2's NATIVE 2d configuration on the SAME
# Dataset002_LUMIEREBaseline as the 3D track. This is the additive 2D baseline
# number to compare against the 3d_fullres baseline.
#
# No preprocessing is run here — nnU-Net already planned the 2d configuration
# for this dataset (nnUNet_preprocessed/Dataset002_LUMIEREBaseline/nnUNetPlans_2d/
# already exists on disk), so the 2D track trains on the same dataset id 002
# with no new dataset and no re-run of nnUNetv2_plan_and_preprocess. See
# docs/2d_track.md.
#
# Usage: .\scripts\train_baseline_2d.ps1 [fold]
#   e.g. .\scripts\train_baseline_2d.ps1        # fold 0 (default)
#        .\scripts\train_baseline_2d.ps1 1      # a different fold
# Resume an interrupted run: nnUNetv2_train 002 2d 0 --c
#
# To bypass the patient-grouped-split check (e.g. for plain BraTS, where one
# scan per case means it doesn't apply):
#   $env:SKIP_SPLIT_CHECK = "1"; .\scripts\train_baseline_2d.ps1

param(
    [Parameter(Position = 0)][string]$Fold = "0"
)

$ErrorActionPreference = "Stop"

$DatasetId = "002"
$Configuration = "2d"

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
            Write-Warning "-- rerun with: `$env:SKIP_SPLIT_CHECK = '1'; .\scripts\train_baseline_2d.ps1 ..."
            exit 1
        }
    }
}

Write-Host "== Train nnU-Net 2d on dataset $DatasetId (fold $Fold) =="
Write-Host "(this is the long part -- 2D is slice-based so it trains materially faster"
Write-Host " per epoch than 3d_fullres, but it still runs for hours on a single fold;"
Write-Host " start with fold 0, not the full 5-fold cross-validation, until the whole"
Write-Host " pipeline is confirmed to work end-to-end)"
nnUNetv2_train $DatasetId $Configuration $Fold
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== Done =="
Write-Host "Trained 2D model + logs are under:"
Write-Host "  `$env:nnUNet_results/Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__2d/fold_$Fold/"
Write-Host "Note the validation Dice/HD95 it reports per sub-region (WT/TC/ET) -- that is"
Write-Host "the 2D baseline number to compare against the 3D track. To get them as a"
Write-Host "standalone summary.json, run: .\scripts\evaluate_baseline_2d.ps1"
