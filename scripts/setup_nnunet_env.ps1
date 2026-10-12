# nnU-Net v2 needs these three env vars set every session. Unlike bash,
# PowerShell does NOT require dot-sourcing for environment variable changes
# to persist to the calling session -- $env:X assignments inside a script
# you invoke normally (.\scripts\setup_nnunet_env.ps1) already affect the
# current session, because .ps1 scripts run in-process, not in a forked shell.
#
# Usage: .\scripts\setup_nnunet_env.ps1

$RepoRoot = Split-Path -Parent $PSScriptRoot

$env:nnUNet_raw = Join-Path $RepoRoot "nnUNet_raw"
$env:nnUNet_preprocessed = Join-Path $RepoRoot "nnUNet_preprocessed"
$env:nnUNet_results = Join-Path $RepoRoot "nnUNet_results"

New-Item -ItemType Directory -Force -Path $env:nnUNet_raw | Out-Null
New-Item -ItemType Directory -Force -Path $env:nnUNet_preprocessed | Out-Null
New-Item -ItemType Directory -Force -Path $env:nnUNet_results | Out-Null

Write-Host "nnUNet_raw          = $env:nnUNet_raw"
Write-Host "nnUNet_preprocessed = $env:nnUNet_preprocessed"
Write-Host "nnUNet_results      = $env:nnUNet_results"
Write-Host "(these three dirs are git-ignored -- do not commit imaging data or weights)"
