$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root "backend\.venv\Scripts\python.exe"

Write-Host "=== Building PyInstaller One-Dir AI Engine ===" -ForegroundColor Cyan
& $Py (Join-Path $Root "scripts\generate_icons.py")

Push-Location (Join-Path $Root "backend")
if (Test-Path "dist\DecodeVisionEngine") { Remove-Item "dist\DecodeVisionEngine" -Recurse -Force }
if (Test-Path "build") { Remove-Item "build" -Recurse -Force }
& $Py -m PyInstaller --noconfirm "decode_vision_backend.spec"
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "PyInstaller build failed" }
Pop-Location

$targetBackend = Join-Path $Root "desktop\resources\backend"
if (Test-Path $targetBackend) { Remove-Item $targetBackend -Recurse -Force }
Copy-Item -Path (Join-Path $Root "backend\dist\DecodeVisionEngine") -Destination $targetBackend -Recurse -Force
Write-Host "Backend bundle copied to $targetBackend" -ForegroundColor Green
