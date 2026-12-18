$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$BackendPy = Join-Path $Root "backend\.venv\Scripts\python.exe"

if (-not (Test-Path $BackendPy)) {
    throw "Backend virtualenv missing. Run scripts/setup.ps1 first."
}

Write-Host "Starting Decode Vision Local AI Engine (127.0.0.1:8765) and Vite Dev Server (127.0.0.1:5173)..." -ForegroundColor Cyan

$backendProc = Start-Process -FilePath $BackendPy -ArgumentList "run_server.py" -WorkingDirectory (Join-Path $Root "backend") -PassThru
try {
    Push-Location (Join-Path $Root "frontend")
    npm run dev
} finally {
    Pop-Location
    if ($backendProc -and -not $backendProc.HasExited) {
        Write-Host "Stopping Decode Vision Local AI Engine..." -ForegroundColor Yellow
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
