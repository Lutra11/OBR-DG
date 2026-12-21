param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('A', 'B')]
    [string]$Protocol,

    [Parameter(Mandatory = $true)]
    [ValidateSet('source_only', 'augmix', 'mixstyle', 'mcpda', 'object_relation', 'obr_dg')]
    [string]$Method
)

$ErrorActionPreference = 'Stop'
$RepositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$MethodRoot = Join-Path $RepositoryRoot 'obr-dg'
$Python = if ($env:OBRDG_PYTHON) { $env:OBRDG_PYTHON } else { 'E:\Project\pcnet-py310\python.exe' }
$DatasetRoot = if ($env:OBRDG_DATASET_ROOT) { $env:OBRDG_DATASET_ROOT } else { 'E:\OBR-DG\dataset' }
$Weights = if ($env:OBRDG_WEIGHTS) { $env:OBRDG_WEIGHTS } else { 'E:\OBR-DG\weights\yolov5l.pt' }
$ProtocolRoot = if ($env:OBRDG_PROTOCOL_ROOT) { $env:OBRDG_PROTOCOL_ROOT } else { 'E:\OBR-DG\formal_protocols' }
$OutputRoot = if ($env:OBRDG_OUTPUT_ROOT) { $env:OBRDG_OUTPUT_ROOT } else { 'E:\OBR-DG\formal_results' }

if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
if (-not (Test-Path -LiteralPath $Weights)) { throw "Weights not found: $Weights" }

Push-Location $MethodRoot
try {
    & $Python -u -m obr_dg.formal.run_formal `
        --protocol $Protocol `
        --method $Method `
        --dataset-root $DatasetRoot `
        --protocol-root $ProtocolRoot `
        --output-root $OutputRoot `
        --weights $Weights `
        --python $Python `
        --device 0 `
        --batch-size 4 `
        --workers 2
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}

