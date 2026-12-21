$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot '..\_run_experiment.ps1') -Protocol 'A' -Method 'augmix'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

