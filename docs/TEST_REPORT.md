# Decode Vision — Software & ML Test Report

**Version:** 1.0.0  
**Environment:** Windows 11 64-bit, Intel Core Ultra 7 255H, 24 GB RAM, NVIDIA GeForce RTX 5050 Laptop GPU (Driver 592.27, CUDA 12.8 PyTorch 2.11.0+cu128), Python 3.12.16, Node v22.23.1.

## 1. Backend Test Suite (`pytest`)
Command: `backend\.venv\Scripts\python.exe -m pytest -v`  
**Result:** **13 passed, 0 failed** (38.89s)

| Test Case | Scope Covered | Status |
|---|---|---|
| `test_health_and_gpu_endpoints_work_without_session` | `/health`, `/system/gpu` discovery | Passed |
| `test_sensitive_routes_require_session_authorization` | 401 guard on `/writers`, `/settings`, `/system/info` | Passed |
| `test_browser_pairing_handshake_issues_valid_session` | 6-digit pairing request & session token exchange | Passed |
| `test_invalid_host_header_is_blocked` | 403 rejection of non-loopback `Host` header | Passed |
| `test_settings_update_and_backup_roundtrip` | Settings PATCH, SQLite integrity, backup ZIP creation | Passed |
| `test_upload_validation_rejects_spoofed_extension_and_empty_file` | Magic-byte & empty-file validation | Passed |
| `test_toolkit_labs_cv_endpoints` | Studio CLAHE, segmentation, HOG/LBP features + CSV, Prewitt edges, scanner, quality analyzer, RapidOCR | Passed |
| `test_path_traversal_guard` | `PATH_TRAVERSAL_BLOCKED` on `../` escapes | Passed |
| `test_pdf_sample_upload_and_character_and_trocr_recognition` | Multi-page PDF rasterization, CharacterNet, offline TrOCR | Passed |
| `test_training_cancellation` | Cooperative cancellation of background DNA training | Passed |
| `test_device_manager_cpu_fallback_and_benchmark` | Explicit CPU fallback & CUDA/CPU Conv2D benchmark | Passed |
| `test_digit_character_and_text_export_endpoints` | DigitNet inference & TXT/DOCX/PDF exports | Passed |
| `test_writer_duplicate_rejection_and_dna_training_with_unknown_rejection` | Duplicate pHash filter, DNA training (ResNet-18 + SVM), open-set unknown rejection, delete model invalidation | Passed |

## 2. Frontend Typecheck, Build & Unit Tests (`Vitest`)
Commands: `npm run lint`, `npm run build`, `npm test`  
**Result:** **7 passed, 0 failed** (4.45s), `tsc --noEmit` 0 errors, Vite production bundle built cleanly.

## 3. End-to-End Browser Verification (`Playwright`)
Command: `python scripts\e2e_browser_verify.py` (Headless Edge Chromium against live FastAPI + built `frontend/dist`)  
**Result:** **Passed** (`Console errors: 0`, `Page errors: 0`). Verified pairing, writer enrollment, 4-epoch CUDA DNA training, DNA check, canvas drawing digit/character recognition, TrOCR text recognition, Feature Extraction Toolkit Lab, About page, light/dark themes, and `390×844` mobile layout.

## 4. Machine Learning & GPU Hardware Verification
- **RTX 5050 CUDA (`sm_120`):** Verified (`cuda_tensor_verified: true`, 13.07× Conv2D speedup over CPU).
- **DigitNet (MNIST):** `99.57%` test accuracy (`10,000` test samples).
- **CharacterNet (EMNIST ByClass 52 letters):** `87.72%` top-1 / `99.58%` top-3 test accuracy (`58,405` test samples).
- **Handwriting DNA (Synthetic Test Fixtures):** `100%` test accuracy across 3 synthetic style profiles (`30` pages, `1,664` patches); real human dataset accuracy pending user-provided consented handwriting pages.

## 5. Desktop Shell & Windows Installer Verification
- **PyInstaller Frozen Engine (`DecodeVisionEngine.exe`):** Smoke-tested directly on isolated data directory (`CUDA VERIFIED: True` on RTX 5050, `database_ok: True`, all 5 model bundles `ready: True`).
- **Electron Desktop App (`Decode Vision.exe`):** Verified automatic launch of `DecodeVisionEngine.exe` (`mode=CUDA`, `pairing_required=False`) and clean termination (`0` orphaned backend processes after window close).
- **Inno Setup CUDA Installer (`DecodeVision-Setup-v1.0.0-CUDA-x64.exe` + 2 `.bin` slices):**
  - Silent install exit code `0` into isolated user directory (`Decode Vision.exe` & `DecodeVisionEngine.exe` present).
  - Installed offline engine verified healthy (`CUDA`, `NVIDIA GeForce RTX 5050 Laptop GPU`, `DB=True`, all 5 model bundles ready).
  - Clean uninstaller exit code `0` (`Remaining after uninstall: False`).
  - *Pending external verification:* Separate physical clean Windows PC without NVIDIA GPU (for physical non-NVIDIA hardware test) and production Netlify/GitHub upload pending user sign-in & repo visibility approval.
