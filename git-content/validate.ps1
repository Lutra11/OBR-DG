$ErrorActionPreference = 'Stop'

$MethodRoot = Join-Path $PSScriptRoot 'obr-dg'
$Python = if ($env:OBRDG_PYTHON) { $env:OBRDG_PYTHON } else { 'E:\Project\pcnet-py310\python.exe' }
$DatasetRoot = if ($env:OBRDG_DATASET_ROOT) { $env:OBRDG_DATASET_ROOT } else { 'E:\OBR-DG\dataset' }
$Weights = if ($env:OBRDG_WEIGHTS) { $env:OBRDG_WEIGHTS } else { 'E:\OBR-DG\weights\yolov5l.pt' }
$ProtocolRoot = if ($env:OBRDG_PROTOCOL_ROOT) { $env:OBRDG_PROTOCOL_ROOT } else { 'E:\OBR-DG\formal_protocols' }
$CrossValidationRoot = if ($env:OBRDG_CV_ROOT) { $env:OBRDG_CV_ROOT } else { 'E:\OBR-DG\formal_cross_validation' }

if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
if (-not (Test-Path -LiteralPath $Weights)) { throw "Weights not found: $Weights" }

Push-Location $MethodRoot
try {
    & $Python -u -m obr_dg.formal.audit --dataset-root $DatasetRoot --protocol-root $ProtocolRoot --weights $Weights
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    & $Python -u -m obr_dg.formal.cross_validate --dataset-root $DatasetRoot --work-root $CrossValidationRoot
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}

