$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot '..\_run_experiment.ps1') -Protocol 'A' -Method 'mcpda'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

