$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot '..\_run_experiment.ps1') -Protocol 'B' -Method 'object_relation'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

