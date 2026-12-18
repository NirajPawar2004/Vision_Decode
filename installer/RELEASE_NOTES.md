# Decode Vision v1.0.0 — Release Notes

**Publisher:** Decode Labs (`Niraj Pawar`, `Sathirani Middya`, `Aachal Singh`)  
**Release Date:** 2026-12-18  

## Windows x64 Offline Installer (CUDA Edition)
- **Main Installer:** `DecodeVision-Setup-v1.0.0-CUDA-x64.exe` (`2.6 MB`)  
  SHA-256: `069cf000f64422e2cdb3600544330306f34dc31a9a5c8e3ba52ec117fc073c11`
- **Offline Data Slice 1:** `DecodeVision-Setup-v1.0.0-CUDA-x64-1.bin` (`1809.38 MB`)  
  SHA-256: `1c3a85f8a071e8e683e9a00eb1b91c9d76bbad5fc794f6b76ae54ed1d62694a7`
- **Offline Data Slice 2:** `DecodeVision-Setup-v1.0.0-CUDA-x64-2.bin` (`1139.01 MB`)  
  SHA-256: `fb367f6cb4b4dd008498249b9520addd1a512195d0cae2b37de50ce7736969ea`

> **Important Installation Note:** Keep `DecodeVision-Setup-v1.0.0-CUDA-x64.exe` and both `.bin` files in the same folder before running the installer. Because this academic v1.0.0 release is unsigned, Windows SmartScreen may show an informational prompt until verified with a signing certificate.

## Highlights
- Fully offline Electron + FastAPI + PyTorch 2.11.0+cu128 runtime supporting NVIDIA Blackwell (RTX 5050 SM 120) and automatic CPU fallback.
- Bundled MNIST DigitNet (`99.57%` test accuracy), EMNIST-52 CharacterNet (`87.72%` top-1 / `99.58%` top-3), TrOCR Small Handwritten (`252.29 MB`), ResNet-18 backbone (`46.84 MB`), and RapidOCR ONNX models.
- Handwriting DNA writer registration, 15-stage CV preprocessing, ResNet-18 metric + HOG/LBP SVM training, and calibrated open-set rejection.
- Ten integrated Toolkit Labs and SQLite WAL local persistence under `%LOCALAPPDATA%\DecodeLabs\DecodeVision`.
