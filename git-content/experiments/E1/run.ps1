$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot '..\_run_experiment.ps1') -Protocol 'A' -Method 'source_only'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

