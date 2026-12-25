# Pipeline complet DVC (4 variantes x 3 graines), contrôles, agrégation Partie E et démo.
# Prérequis : training.scientific_data_approved = true dans configs/params.yaml après validation.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root "venv\Scripts"
$env:PATH = "$venv;$env:PATH"
Set-Location -LiteralPath $root

Write-Host "=== Vérification de l'alignement et des seuils ==="
& (Join-Path $venv "python.exe") scripts/check_alignment.py --config configs/params.yaml --out reports/check_alignment.json

Write-Host "=== Reproduction du pipeline DVC ==="
& (Join-Path $venv "dvc.exe") repro

Write-Host "=== Agrégation (Partie E) ==="
& (Join-Path $venv "python.exe") -m src.evaluation.aggregate `
  --summary reports/evaluation_summary.json `
  --out-json reports/partie_e_summary.json `
  --out-md reports/partie_e_table.md

Write-Host "=== Démo ==="
& (Join-Path $venv "python.exe") src/demo.py `
  --summary reports/evaluation_summary.json `
  --table reports/partie_e_table.md `
  --model selected_fusion --seed 42 --rows 5
