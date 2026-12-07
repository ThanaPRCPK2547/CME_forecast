# Open the dashboard directly at the date/time selection controls.
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"; if (-not (Test-Path $Py)) { $Py = "python" }
$env:PYTHONIOENCODING = 'utf-8'
$env:CME_TEMPORAL = '1'
Remove-Item Env:QT_QPA_PLATFORM, Env:CME_LIMB_MODEL_PATH, Env:CME_HALO_MODEL_PATH, Env:CME_STEREO_MODEL_PATH -ErrorAction SilentlyContinue
& $Py -m cme.main_cme_gui --select-range
