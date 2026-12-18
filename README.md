# Decode Vision

**Understand handwriting. Recognize patterns. Decode intelligence.**

> **Decode Labs** — University Major Project (v1.0.0)  
> **Title:** *Handwriting Recognition: A Computer Vision Approach for Efficient Text Classification*  
> **Developers:** Niraj Pawar · Sathirani Middya · Aachal Singh

---

## Overview

**Decode Vision** is a local-first, privacy-preserving AI and computer vision desktop and hybrid web laboratory built for handwriting analysis, writer similarity identification, and character/word transcription. All neural training and inference run locally on the user's machine with automatic native NVIDIA CUDA acceleration (including NVIDIA GeForce RTX 5050 / Blackwell SM 120 via PyTorch CUDA 12.8) and safe CPU fallback.

### Primary AI Features

1. **Handwriting DNA (Writer Identification & Similarity Analysis)**
   - Consent-gated writer enrollment targeting 10–15 handwriting pages per participant (`PNG`, `JPG`, `JPEG`, `BMP`, `PDF`).
   - 15-stage computer vision preprocessing pipeline (orientation correction, Hough deskewing, morphological background normalization, bilateral denoising, adaptive/Otsu thresholding, margin cropping, line segmentation, patch extraction, perceptual duplicate detection).
   - Dual experimental modeling: **HOG + LBP + Geometric SVM baseline** and **ResNet-18 256-D Metric Embedding Network** trained with Cosine Classifier + Batch-Hard Triplet Margin Loss.
   - Strict page-level 70/15/15 dataset splitting (no patch leakage across splits) and validation-calibrated **open-set unknown-writer rejection**.
   - *Scientific Disclaimer:* Handwriting DNA provides probabilistic model similarity estimates for educational/research exploration and is not biological DNA or forensic proof of authorship.

2. **Text, Character & Number Classification**
   - High-DPI HTML5 Pointer-Events drawing canvas (mouse, touchpad, touch, stylus) with brush sizing, eraser, 30-step undo/redo, image upload, PNG download, and debounced auto-recognition.
   - **Digit Classification (0–9 & Multi-Digit):** MNIST-trained `DigitConvNet` with connected-component multi-digit splitting.
   - **Case-Sensitive Character Classification (`A–Z`, `a–z`):** 52-class `CharacterResNetLight` trained on upright-corrected EMNIST ByClass letters with explicit ambiguity documentation (`O/0`, `I/l`, `S/5`, `Z/2`).
   - **Word & Text Recognition (English HTR):** Offline `microsoft/trocr-small-handwritten` line-segmented transcription with editable output and TXT, DOCX, and PDF export.

### Supporting Utilities: Decode Vision Toolkit Labs (10 Labs)

1. Optical Character Recognition (Offline RapidOCR PP-OCR ONNX)
2. Handwriting Text Recognition (Multi-line TrOCR + TXT/DOCX/PDF export)
3. Image Processing Studio (15 live OpenCV filters & morphological operations)
4. Text Segmentation (Paragraph, Line, Word, Character, Connected Components)
5. Feature Extraction (HOG, LBP, Contours, Edge Maps, Stroke Geometry, CSV/JSON export)
6. Edge Detection (Canny, Sobel, Laplacian, Prewitt)
7. Document Scanner (Auto 4-point contour + manual corner warp + shadow reduction)
8. Image Quality Analyzer (Resolution, Laplacian blur, brightness, contrast, noise, coverage)
9. Model Performance Analyzer (Evaluation JSON reports, confusion matrices, CPU/CUDA benchmarks)
10. Dataset Explorer (Consented local writer/sample breakdown & ZIP export)

---

## System Architecture

```mermaid
flowchart LR
    UI["React + TypeScript + Vite UI\n(Netlify HTTPS or Electron Desktop)"]
    AUTH["Loopback Pairing & Auth\n(127.0.0.1:8765)"]
    API["FastAPI + Uvicorn Engine\n(/api/v1 REST + WebSocket)"]
    CV["OpenCV + Scikit-Image\n15-Stage CV Pipeline"]
    ML["PyTorch (CUDA 12.8 / CPU)\nResNet-18, DigitNet, CharNet, TrOCR, RapidOCR"]
    DB["SQLite WAL + Local Filesystem\n%LOCALAPPDATA%\\DecodeLabs\\DecodeVision"]

    UI -->|"X-Decode-Session + Origin Check"| AUTH
    AUTH --> API
    API --> CV
    API --> ML
    API --> DB
```

---

## Hardware & GPU Requirements

- **OS:** Windows 10 / Windows 11 (64-bit x64)
- **RAM:** 8 GB minimum (16 GB recommended)
- **GPU (Optional Acceleration):** NVIDIA GeForce RTX 5050 / RTX 40 / 30 / 20 series with compatible driver (CUDA 12.8+ for Blackwell SM 120 support). Automatically falls back to CPU if CUDA is unavailable or unsupported.

---

## Local Development Setup

```powershell
# 1. Create Python 3.12 environment, install PyTorch CUDA 12.8 + backend/frontend/desktop deps, generate icons
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1 -Edition cuda

# 2. Download licensed pretrained models (ResNet-18, TrOCR) & train MNIST + EMNIST-52 CNNs
powershell -ExecutionPolicy Bypass -File scripts/train-models.ps1

# 3. Start both FastAPI engine (127.0.0.1:8765) and Vite dev server (127.0.0.1:5173)
powershell -ExecutionPolicy Bypass -File scripts/dev.ps1

# 4. Run full backend pytest + frontend lint/build/Vitest verification
powershell -ExecutionPolicy Bypass -File scripts/test-all.ps1
```

---

## Packaging & Deployment

- **Frontend Web Deployment (Netlify):** Configured via [`netlify.toml`](netlify.toml) (`base = "frontend"`, `command = "npm run build"`, `publish = "dist"`). Connects securely to the user's running local engine via one-time 6-digit loopback pairing.
- **Windows Offline Installer:** Built using PyInstaller one-dir mode + Electron + Inno Setup 6 (`scripts/release.ps1`). Produces `DecodeVision-Setup-v1.0.0-CUDA-x64.exe` (or `CPU-x64`) with SHA-256 checksums.

---

## Privacy & Known Limitations

- Zero private handwriting samples, writer metadata, or SQLite databases are uploaded externally or committed to Git.
- English handwriting is the supported initial language.
- Static page scans do not measure physical pen pressure, writing speed, or temporal stroke order.
- See [docs/PRIVACY.md](docs/PRIVACY.md), [docs/MODEL_CARD.md](docs/MODEL_CARD.md), and [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) for complete documentation.

## License

Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for open-source library and pretrained model attributions.
