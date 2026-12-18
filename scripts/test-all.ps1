$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root "backend\.venv\Scripts\python.exe"

Write-Host "=== 1. Backend Pytest Suite ===" -ForegroundColor Cyan
Push-Location (Join-Path $Root "backend")
& $Py -m pytest -v
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
Pop-Location

Write-Host "=== 2. Frontend Typecheck, Build & Vitest ===" -ForegroundColor Cyan
Push-Location (Join-Path $Root "frontend")
npm run lint
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
npm run build
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
npm test
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
Pop-Location

Write-Host "All backend and frontend tests passed!" -ForegroundColor Green
