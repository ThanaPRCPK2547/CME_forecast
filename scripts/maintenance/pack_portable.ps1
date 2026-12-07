# Copy the files needed to run the system on another machine into one folder.
# Usage:  .\scripts\maintenance\pack_portable.ps1 -Dest E:\CME_portable
#         .\scripts\maintenance\pack_portable.ps1 -Dest E:\CME_portable -WithTestSet -WithState
# -WithTestSet  also copies data\system_test (63 images for run_main_gui_temporal.ps1, about 64 MB)
# -WithState    also copies last_run.json, the catalog and data\operations, so the daemon continues
#               from where this machine stopped (stop the daemon here first)
param([Parameter(Mandatory = $true)][string]$Dest, [switch]$WithTestSet, [switch]$WithState)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force $Dest | Out-Null

$rootFiles = @(Get-ChildItem $Root -File -Filter *.py | ForEach-Object Name) + @(
    "requirements.txt", "README.md", "gui.bat", "gcs.bat", "tracker.bat", "setup_env.bat", "launch_date_range_gui.cmd",
    "model\cme_unet_best.pth", "model\cme_unet_halo_v2.pth", "model\cme_unet_stereo_panel.pth",
    "model\cme_unet_limb_longgap.pth", "model\cme_unet_stereo_beacon.pth", "daily_retrain_audit.json")
foreach ($f in $rootFiles) {
    $src = Join-Path $Root $f
    $dst = Join-Path $Dest $f
    New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
    if (Test-Path $src) { Copy-Item $src $dst -Force } else { Write-Warning "missing $f" }
}

$dirs = @("cme", "gcs", "scripts", "web", "trainmodel")
foreach ($d in $dirs) {
    robocopy (Join-Path $Root $d) (Join-Path $Dest $d) /E /XD __pycache__ tmp /NFL /NDL /NJH /NJS /NP | Out-Null; if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE)" }
}

$dataFiles = @("data\stereo_a_ephemeris_cache.json", "data\soho_c2\calibration.npz",
               "data\stereo_beacon_fits\calibration.npz", "data\stereo_beacon_fits\calibration_v2.npz")
if ($WithState) { $dataFiles += @("data\cme_events_catalog.json", "data\cme_events_catalog.xlsx", "last_run.json") }
foreach ($f in $dataFiles) {
    $src = Join-Path $Root $f
    $dst = Join-Path $Dest $f
    New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
    if (Test-Path $src) { Copy-Item $src $dst -Force } else { Write-Warning "missing $f" }
}
if ($WithState) {
    robocopy (Join-Path $Root "data\operations") (Join-Path $Dest "data\operations") /E /XD frames /NFL /NDL /NJH /NJS /NP | Out-Null; if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE)" }
}
if ($WithTestSet) {
    robocopy (Join-Path $Root "data\system_test") (Join-Path $Dest "data\system_test") /E /NFL /NDL /NJH /NJS /NP | Out-Null; if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE)" }
}
$size = (Get-ChildItem $Dest -Recurse -File | Measure-Object Length -Sum).Sum / 1GB
Write-Output ("Copied to {0} ({1:N2} GB)" -f $Dest, $size)
exit 0
