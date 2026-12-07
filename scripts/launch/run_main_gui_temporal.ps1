# Launch the main dashboard with the production checkpoints (temporal_v1 Limb/Halo experts and the
# STEREO-panel model, promoted 2026-10-02) on a test set. Default set: the multi-category system test
# (scripts/eval/build_system_test.py); pass another folder as the first argument.
param([string]$Bench = "")
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # project folder, found from this file
if (-not $Bench) { $Bench = Join-Path $Root "data\system_test" }
Remove-Item Env:CME_LIMB_MODEL_PATH, Env:CME_HALO_MODEL_PATH, Env:CME_STEREO_MODEL_PATH -ErrorAction SilentlyContinue
$env:CME_TEMPORAL = "1"
$env:CME_BENCHMARK_DIR = $Bench
$env:PYTHONIOENCODING = "utf-8"
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"; if (-not (Test-Path $Py)) { $Py = "python" }
& $Py -m cme.main_cme_gui --auto-start
