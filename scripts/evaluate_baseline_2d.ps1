# Validate the trained 2D model with nnU-Net's built-in --val mode and print
# the path to the resulting summary.json (Dice + HD95 per region WT/TC/ET).
# This is the 2D baseline metric file to compare against the 3D track.
#
# Prerequisite: the 2D fold-0 model must be trained first
# (.\scripts\train_baseline_2d.ps1). Until it exists, this will fail to
# find the checkpoint.
#
# No preprocessing is run here — the 2d plan already exists. See docs/2d_track.md.
#
# Usage: .\scripts\evaluate_baseline_2d.ps1 [fold]
#   e.g. .\scripts\evaluate_baseline_2d.ps1        # fold 0 (default)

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

# Same patient-grouped-split guard as the train script.
if (-not $env:SKIP_SPLIT_CHECK) {
    $matchingDirs = Get-ChildItem -Path $env:nnUNet_preprocessed -Directory `
        -Filter "Dataset${DatasetId}_*" -ErrorAction SilentlyContinue
    foreach ($d in $matchingDirs) {
        $splitsPath = Join-Path $d.FullName "splits_final.json"
        if (-not (Test-Path $splitsPath)) {
            Write-Warning "$($d.FullName) exists but has no splits_final.json yet."
            Write-Warning "If this is the LUMIERE dataset, run .\scripts\prepare_lumiere_baseline.ps1"
            Write-Warning "(or data/scripts/make_patient_grouped_splits.py directly) FIRST."
            Write-Warning "If you're training on single-scan-per-case BraTS instead, bypass with:"
            Write-Warning "  `$env:SKIP_SPLIT_CHECK = '1'; .\scripts\evaluate_baseline_2d.ps1 ..."
            exit 1
        }
    }
}

Write-Host "== Validate nnU-Net 2d on dataset $DatasetId (fold $Fold) =="
nnUNetv2_train $DatasetId $Configuration $Fold --val
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$summaryPath = Join-Path $env:nnUNet_results "Dataset002_LUMIEREBaseline/nnUNetTrainer__nnUNetPlans__2d/fold_$Fold/validation/summary.json"

Write-Host "== Done =="
Write-Host "Validation summary written to:"
Write-Host "  $summaryPath"
Write-Host "Open it for the per-region Dice + HD95 (WT/TC/ET) -- the 2D baseline"
Write-Host "number to compare against the 3D track."
