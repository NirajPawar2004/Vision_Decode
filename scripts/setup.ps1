param(
    [ValidateSet("cuda", "cpu")]
    [string]$Edition = "cuda"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "=== Decode Vision Setup ($Edition edition) ===" -ForegroundColor Cyan

# Ensure uv or python is available
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uvCmd) {
    $wingetUv = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter "uv.exe" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    if ($wingetUv) { $uvCmd = $wingetUv }
}

if (-not (Test-Path "backend\.venv\Scripts\python.exe")) {
    if ($uvCmd) {
        & $uvCmd venv "backend\.venv" --python 3.12 --seed
    } else {
        py -3.12 -m venv "backend\.venv"
    }
}

$py = Join-Path $Root "backend\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

if ($Edition -eq "cuda") {
    & $py -m pip install --retries 5 --timeout 60 torch torchvision --index-url https://download.pytorch.org/whl/cu128
    & $py -m pip install -r "backend\requirements.txt"
} else {
    & $py -m pip install --retries 5 --timeout 60 torch torchvision --index-url https://download.pytorch.org/whl/cpu
    & $py -m pip install -r "backend\requirements-cpu.txt"
}

Write-Host "=== Installing Frontend & Desktop Dependencies ===" -ForegroundColor Cyan
Push-Location "frontend"
npm install
Pop-Location

Push-Location "desktop"
npm install
Pop-Location

& $py "scripts\generate_icons.py"
Write-Host "Setup complete!" -ForegroundColor Green
