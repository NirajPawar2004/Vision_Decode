# Decode Vision — Troubleshooting Guide

## 1. "Local AI Engine Offline" in Web Browser Mode
- **Cause:** The local FastAPI server is not running on `127.0.0.1:8765`, or browser local-network permission was declined.
- **Fix:** Start the desktop application or run `scripts/dev.ps1`. When prompted by Chrome/Edge/Brave to allow access to local loopback/network services, choose **Allow**. Never disable general browser security protections.

## 2. "Authorize Session" / Pairing Code Rejected
- **Cause:** Pairing codes expire after 180 seconds or belong to an earlier request.
- **Fix:** Click **Generate Pairing Request** again, open `http://127.0.0.1:8765/pair`, and enter the newly generated 6-digit code.

## 3. GPU Shows "CPU Mode" or CUDA Fallback
- **Cause:** Missing/outdated NVIDIA driver, incompatible CUDA build for RTX 50-series (SM 120 requires PyTorch CUDA 12.8+), or CPU-only edition installed.
- **Fix:** Open **Settings → Native Hardware & CUDA Diagnostics** to inspect the exact `fallback_reason`. Ensure PyTorch `+cu128` or newer is installed and NVIDIA driver is updated.

## 4. "Model Missing" Error in Digit / Character / Text Recognition
- **Cause:** Trained weights or TrOCR local cache have not been prepared yet.
- **Fix:** Run `powershell -ExecutionPolicy Bypass -File scripts/train-models.ps1`.

## 5. "Model Not Trained" in Check Writing DNA
- **Cause:** At least 2 consented non-draft writers with sufficient accepted handwriting pages must be registered and trained first.
- **Fix:** Register writers in **Handwriting DNA → Register Writer** and complete training in **Handwriting DNA → Train Model**.
