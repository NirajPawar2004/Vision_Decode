# Changelog

All notable changes to **Decode Vision** by **Decode Labs** are documented in this file.

## [1.0.0] - 2026-12-18

### Added
- **Architecture & Security**: Local-first hybrid FastAPI + React/TypeScript + Electron architecture bound strictly to loopback (`127.0.0.1`), origin validation, session pairing tokens, magic-byte file verification, path sanitization, and restrictive CSP.
- **Hardware Acceleration**: Automatic NVIDIA CUDA device probing (including RTX 50-series / Blackwell SM 120 via PyTorch CUDA 12.8+/13.0+), real tensor health verification, live VRAM/GPU telemetry, adaptive batching, and automatic CPU fallback.
- **Primary Feature 1 — Handwriting DNA**:
  - Two-panel consent-gated writer registration supporting PNG, JPG, JPEG, BMP, and multi-page PDF uploads with draft state and sample validation.
  - Writer profile management, sample inspection/replacement, deletion with cascade model invalidation, and consented profile export.
  - 15-stage computer vision preprocessing pipeline (orientation correction, deskewing, background normalization, denoising, thresholding, line/patch segmentation, quality filtering, perceptual duplicate detection).
  - Baseline HOG + LBP + geometric feature classifier and primary ResNet-18 metric-learning embedding model with page-level train/val/test splitting and live WebSocket/SSE training metrics.
  - Open-set unknown-writer rejection using validation-calibrated similarity thresholds and top-3 candidate reporting with educational disclaimer.
- **Primary Feature 2 — Text, Character & Number Classification**:
  - High-DPI Pointer Events drawing canvas with variable brush, eraser, undo/redo, image upload, auto-recognize debounce, and preprocessing preview.
  - MNIST CNN digit classifier (with connected-component multi-digit segmentation).
  - Case-sensitive EMNIST ByClass CNN character classifier (52 classes: `A–Z`, `a–z`) with ambiguity documentation.
  - Offline handwritten word & line recognition via TrOCR (`microsoft/trocr-base-handwritten` / `trocr-small-handwritten`) with line segmentation and TXT/DOCX/PDF export.
- **Toolkit Labs (10 Utilities)**: Printed OCR (`rapidocr-onnxruntime`), Handwritten Document HTR, Image Processing Studio, Text Segmentation, Feature Extraction Visualizer, Edge Detection Lab, Document Scanner with manual corner warp, Image Quality Analyzer, Model Performance Analyzer, and Dataset Explorer.
- **Desktop & Packaging**: Electron desktop shell managing local backend lifecycle, PyInstaller one-directory AI engine packaging, and Inno Setup Windows x64 installer (`DecodeVision-Setup-v1.0.0-Windows-x64.exe`).
- **Documentation & Testing**: Full academic project report, architecture/dataflow/sequence Mermaid diagrams, model cards, privacy policy, pytest backend suite, Vitest frontend suite, and Playwright E2E verification.
