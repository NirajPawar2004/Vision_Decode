# Decode Vision — Windows Installation Guide

## Prerequisites
- **Operating System:** Windows 10 or Windows 11 (64-bit x64).
- **No Developer Tools Required:** End users do **not** need Python, Node.js, Git, or Visual Studio installed.
- **NVIDIA GPU Acceleration (Optional):** Compatible NVIDIA GPU (e.g., GeForce RTX 5050 / RTX 40 / 30 / 20 series) with an up-to-date NVIDIA Game Ready / Studio driver supporting CUDA 12.8+. If no compatible GPU or driver is present, Decode Vision automatically falls back to CPU execution.

## Installing Decode Vision
1. Download `DecodeVision-Setup-v1.0.0-CUDA-x64.exe` (and any companion `.bin` slice files if multi-part) or `DecodeVision-Setup-v1.0.0-CPU-x64.exe` from the official GitHub Releases page.
2. Verify the SHA-256 checksum against the published `SHA256SUMS` file:
   ```powershell
   Get-FileHash .\DecodeVision-Setup-v1.0.0-CUDA-x64.exe -Algorithm SHA256
   ```
3. Run the installer. *(Note: Because this academic v1.0.0 release is unsigned, Windows SmartScreen may display an "Unknown publisher" notice; click **More info → Run anyway** after verifying the SHA-256 hash.)*
4. Select installation location (defaults to `%LOCALAPPDATA%\Programs\DecodeLabs\DecodeVision`), optional Desktop shortcut, and optional automatic engine startup.
5. Launch **Decode Vision** from the Start Menu. All writable user data is stored separately under `%LOCALAPPDATA%\DecodeLabs\DecodeVision\`.
