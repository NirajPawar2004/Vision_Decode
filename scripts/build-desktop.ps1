$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

Write-Host "=== Building Frontend & Desktop Shell ===" -ForegroundColor Cyan
Push-Location (Join-Path $Root "frontend")
npm run build
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "Frontend build failed" }
Pop-Location

$targetFrontend = Join-Path $Root "desktop\resources\frontend"
if (Test-Path $targetFrontend) { Remove-Item $targetFrontend -Recurse -Force }
Copy-Item -Path (Join-Path $Root "frontend\dist") -Destination $targetFrontend -Recurse -Force

Push-Location (Join-Path $Root "desktop")
if (Test-Path "dist") { Remove-Item "dist" -Recurse -Force }
$env:CSC_IDENTITY_AUTO_DISCOVERY = "false"
npx electron-builder --win dir
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "Electron packaging failed" }
Pop-Location

Write-Host "Desktop shell packaged at desktop\dist\win-unpacked" -ForegroundColor Green
