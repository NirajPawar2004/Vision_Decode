param(
    [int]$MnistEpochs = 8,
    [int]$EmnistEpochs = 10
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root "backend\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "Python venv not found at $Py" }

Write-Host "Running model preparation, training, and evaluation..." -ForegroundColor Cyan
& $Py (Join-Path $Root "scripts\prepare_and_train_models.py") --mnist-epochs $MnistEpochs --emnist-epochs $EmnistEpochs
