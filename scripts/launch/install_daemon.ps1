# Register the CME monitoring daemon with Windows Task Scheduler (runs outside Claude Code).
# Every hour it runs one cycle: `python -m cme.cme_background_service --once`, which processes every
# new LASCO C2 frame since the last run (state in last_run.json) and updates
#   data/cme_events_catalog.json/.xlsx, data/operations/alerts.jsonl, data/operations/status.json.
# Usage (PowerShell):  .\scripts\launch\install_daemon.ps1            # install / update
#                      .\scripts\launch\install_daemon.ps1 -Remove    # uninstall
# Do not run -m cme.main_cme_gui while a cycle is running: both load the three models onto the 6 GB GPU.
param([switch]$Remove, [int]$EveryMinutes = 60)
$TaskName = "CME Monitor (CME_forecasting_final_model)"
if ($Remove) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Output "Removed scheduled task '$TaskName'."
    return
}
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # project folder, found from this file
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { $Python = (Get-Command python).Source }
$Log = Join-Path $Root "data\operations\daemon.log"
New-Item -ItemType Directory -Force (Split-Path $Log) | Out-Null
$Cmd = "Set-Location '$Root'; Remove-Item Env:CME_LIMB_MODEL_PATH,Env:CME_HALO_MODEL_PATH,Env:CME_STEREO_MODEL_PATH -ErrorAction SilentlyContinue; " +
       "`$env:PYTHONIOENCODING='utf-8'; & '$Python' -m cme.cme_background_service --once *>> '$Log'"
$Action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -Command `"$Cmd`""
$Trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes $EveryMinutes)
$Settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 3) -StartWhenAvailable
Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Force | Out-Null
Write-Output "Installed '$TaskName': every $EveryMinutes min, log $Log"
Write-Output "Status: Get-Content $Root\data\operations\status.json"
