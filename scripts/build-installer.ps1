param(
    [ValidateSet("CUDA", "CPU")]
    [string]$Edition = "CUDA",
    [string]$Version = "1.0.0"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

$iscc = Get-Command iscc -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $iscc) {
    $candidates = @(
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    )
    $iscc = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}

if (-not $iscc) {
    throw "Inno Setup 6 (ISCC.exe) not found. Install JRSoftware.InnoSetup."
}

$desktopUnpacked = Join-Path $Root "desktop\dist\win-unpacked"
if (-not (Test-Path (Join-Path $desktopUnpacked "Decode Vision.exe"))) {
    throw "Packaged desktop directory not found at $desktopUnpacked. Run build-backend.ps1 and build-desktop.ps1 first."
}

Write-Host "=== Compiling Windows Installer ($Edition Edition v$Version) ===" -ForegroundColor Cyan
& $iscc "/DEdition=$Edition" "/DAppVersion=$Version" (Join-Path $Root "installer\DecodeVision.iss")
if ($LASTEXITCODE -ne 0) { throw "ISCC compilation failed" }

$outDir = Join-Path $Root "installer\output"
$checksumFile = Join-Path $outDir "SHA256SUMS-$Edition.txt"
Get-ChildItem $outDir -File | Where-Object { $_.Extension -in ".exe", ".bin" } | ForEach-Object {
    $hash = (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower()
    "$hash  $($_.Name)  ($([math]::Round($_.Length / 1MB, 2)) MB)"
} | Set-Content $checksumFile -Encoding UTF8

Get-Content $checksumFile
Write-Host "Installer build and checksums complete!" -ForegroundColor Green
