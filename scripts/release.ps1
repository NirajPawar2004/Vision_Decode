param(
    [ValidateSet("CUDA", "CPU")]
    [string]$Edition = "CUDA"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

& (Join-Path $Root "scripts\test-all.ps1")
& (Join-Path $Root "scripts\build-backend.ps1")
& (Join-Path $Root "scripts\build-desktop.ps1")
& (Join-Path $Root "scripts\build-installer.ps1") -Edition $Edition
