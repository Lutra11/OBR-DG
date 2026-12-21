$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot '..\_run_experiment.ps1') -Protocol 'A' -Method 'obr_dg'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

