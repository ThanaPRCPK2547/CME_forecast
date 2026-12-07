# Live view (2026-10-19, audit 9l-9p): newest SOHO LASCO C2 JPGs + STEREO-A COR2 beacon FITS, built by
# scripts/mining/stereo_beacon_fits.py live, shown in the main GUI. The STEREO panel uses the beacon-trained
# model cme_unet_stereo_beacon.pth (owner-approved GUI-only exception, PROMOTED_MANUAL 2026-10-19); the
# daemon and every other launcher keep the default cme_unet_stereo_panel.pth.
# Usage:  .\scripts\launch\run_live_gui.ps1            (last 12 h)
#         .\scripts\launch\run_live_gui.ps1 -Hours 24
param([double]$Hours = 12, [string]$Out = "")
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # project folder, found from this file
if (-not $Out) { $Out = Join-Path $Root "data\gui_live_now" }
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"; if (-not (Test-Path $Py)) { $Py = "python" }
$env:PYTHONIOENCODING = "utf-8"
if (Test-Path $Out) { Remove-Item -Recurse -Force $Out }
& $Py scripts/mining/stereo_beacon_fits.py live --hours $Hours --out $Out
Remove-Item Env:CME_LIMB_MODEL_PATH, Env:CME_HALO_MODEL_PATH -ErrorAction SilentlyContinue
$env:CME_STEREO_MODEL_PATH = Join-Path $Root "model\cme_unet_stereo_beacon.pth"
$env:CME_TEMPORAL = "1"
$env:CME_BENCHMARK_DIR = $Out
& $Py -m cme.main_cme_gui --auto-start
