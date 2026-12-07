# Start the GISTDA ops site on http://127.0.0.1:8765/
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"; if (-not (Test-Path $Py)) { $Py = "python" }
& $Py -m cme.gistda_web_server
