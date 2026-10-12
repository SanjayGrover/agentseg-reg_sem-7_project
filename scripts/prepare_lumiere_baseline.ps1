# Everything needed before training the LUMIERE baseline except the actual
# GPU-heavy training run itself (that's train_baseline.ps1, kept separate so
# you can re-run just that part without reconverting data).
#
# Usage: .\scripts\prepare_lumiere_baseline.ps1 <dataset_id> <dataset_name> [n_folds]
#   e.g. .\scripts\prepare_lumiere_baseline.ps1 002 LUMIEREBaseline 5

param(
    [Parameter(Mandatory = $true, Position = 0)][string]$DatasetId,
    [Parameter(Mandatory = $true, Position = 1)][string]$DatasetName,
    [Parameter(Position = 2)][int]$NFolds = 5
)

$ErrorActionPreference = "Stop"

if (-not $env:nnUNet_raw) {
    Write-Error "nnU-Net env vars not set. Run: .\scripts\setup_nnunet_env.ps1"
    exit 1
}

Write-Host "== Step 1/3: convert LUMIERE visits to nnU-Net raw format =="
python data/scripts/convert_lumiere_to_nnunet.py `
    --lumiere_index data/lumiere_index.json `
    --dataset_id $DatasetId --dataset_name $DatasetName
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "== Step 2/3: plan + preprocess =="
nnUNetv2_plan_and_preprocess -d $DatasetId --verify_dataset_integrity
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "== Step 3/3: patient-grouped splits (MUST run before training -- see"
Write-Host "   the comment at the top of make_patient_grouped_splits.py for why) =="
$caseMap = Join-Path $env:nnUNet_raw "Dataset${DatasetId}_${DatasetName}/case_to_patient.json"
$preprocessedDir = Join-Path $env:nnUNet_preprocessed "Dataset${DatasetId}_${DatasetName}"
python data/scripts/make_patient_grouped_splits.py `
    --case_map $caseMap `
    --preprocessed_dir $preprocessedDir `
    --n_folds $NFolds
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "Done. Now run: .\scripts\train_baseline.ps1 $DatasetId 3d_fullres 0"
Write-Host "(splits_final.json is already in place, so nnU-Net will use the"
Write-Host " patient-grouped folds instead of generating its own random split)"
