# Create .venv in the project folder and install everything needed to run on a new machine.
# Usage:  setup_env.bat            (or .\scripts\setup\setup_env.ps1)
#         setup_env.bat --cpu      force the CPU build of PyTorch
#         setup_env.bat --force    delete .venv and install again
# torch 2.5.1 has wheels for Python 3.9-3.12 only, so a 3.10-3.12 interpreter is required.
param([switch]$Cpu, [switch]$Force)
$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root
$Venv = Join-Path $Root ".venv"
$Py = Join-Path $Venv "Scripts\python.exe"
$Marker = Join-Path $Venv "setup_ok.txt"
$Supported = @("3.10", "3.11", "3.12")

function Get-Version($exe) {
    $v = & $exe -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($LASTEXITCODE -eq 0 -and $v) { return "$v".Trim() }
    return $null
}

function Find-Python {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in $Supported) {
            $exe = & py "-$v-64" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $exe) { return "$exe".Trim() }
        }
    }
    foreach ($c in @("python", "python3")) {
        foreach ($cmd in @(Get-Command $c -All -ErrorAction SilentlyContinue)) {
            if ($cmd.Source -like "*WindowsApps*") { continue }
            if ((Get-Version $cmd.Source) -in $Supported) { return $cmd.Source }
        }
    }
    return $null
}

function Fail($msg) {
    Write-Host ""
    Write-Host "SETUP FAILED: $msg" -ForegroundColor Red
    exit 1
}

if ($Force -and (Test-Path $Venv)) {
    Write-Host "Removing old .venv ..."
    Remove-Item -Recurse -Force $Venv
}

if (-not (Test-Path $Py)) {
    $Base = Find-Python
    if (-not $Base) {
        Fail ("Python 3.10, 3.11 or 3.12 (64-bit) was not found. Install Python 3.10 from " +
              "https://www.python.org/downloads/release/python-31011/ (tick 'Add python.exe to PATH'), then run setup_env.bat again.")
    }
    Write-Host "Creating .venv with $Base (Python $(Get-Version $Base)) ..."
    & $Base -m venv $Venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Py)) { Fail "could not create .venv" }
} else {
    $v = Get-Version $Py
    if ($v -notin $Supported) { Fail ".venv uses Python $v; run setup_env.bat --force to rebuild it with Python 3.10-3.12." }
}

Remove-Item $Marker -ErrorAction SilentlyContinue
& $Py -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Fail "pip upgrade failed (check the internet connection)" }

$Gpu = $false
if (-not $Cpu -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    & nvidia-smi -L 2>$null | Out-Null
    $Gpu = ($LASTEXITCODE -eq 0)
}
if ($Gpu) {
    Write-Host "NVIDIA GPU found: installing PyTorch with CUDA 12.1 (about 2.5 GB download) ..."
    & $Py -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
} else {
    Write-Host "No NVIDIA GPU (or --cpu): installing the CPU build of PyTorch ..."
    & $Py -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
}
if ($LASTEXITCODE -ne 0) { Fail "PyTorch install failed" }

& $Py -m pip install -r (Join-Path $Root "requirements.txt")
if ($LASTEXITCODE -ne 0) { Fail "pip install -r requirements.txt failed" }

Write-Host "Checking the installation ..."
& $Py -c "import torch; from cme import cme_pipeline, cme_operations, gistda_web_server, main_cme_gui; print('OK  torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { Fail "import check failed (see the error above)" }

foreach ($m in @("cme_unet_best.pth", "cme_unet_halo_v2.pth", "cme_unet_stereo_panel.pth", "cme_unet_limb_longgap.pth")) {
    if (-not (Test-Path (Join-Path (Join-Path $Root "model") $m))) { Write-Host "WARNING: model file $m is missing; copy it into $Root\model" -ForegroundColor Yellow }
}

Set-Content -Path $Marker -Value ("setup ok " + (Get-Date -Format s) + " python " + (Get-Version $Py) + " gpu " + $Gpu) -Encoding ascii
Write-Host ""
Write-Host "Setup finished. Start the program with gui.bat or tracker.bat." -ForegroundColor Green
exit 0
