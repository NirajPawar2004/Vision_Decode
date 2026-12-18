# Decode Vision — University Major Project Technical Report

**Project Title:** *Handwriting Recognition: A Computer Vision Approach for Efficient Text Classification*  
**Product / Brand:** Decode Vision · Decode Labs  
**Version:** 1.0.0  
**Developers:** Niraj Pawar, Sathirani Middya, Aachal Singh  

---

## 1. Abstract

Handwriting exhibits immense structural diversity across individuals, writing instruments, slant angles, and scanning conditions, making automated classification and writer similarity analysis challenging without privacy compromise. **Decode Vision**, developed under **Decode Labs**, presents a local-first, privacy-preserving AI and computer vision desktop and hybrid web laboratory addressing two primary intelligent workflows—**Handwriting DNA** (consented writer identification with open-set rejection) and **Text, Character & Number Classification**—augmented by ten modular **Toolkit Labs** for image preprocessing, segmentation, feature inspection, printed OCR, and document scanning. All deep learning training and inference run locally using PyTorch with automatic native NVIDIA CUDA acceleration (including NVIDIA Blackwell SM 120 via CUDA 12.8) and automatic CPU fallback, ensuring complete offline operation and zero external cloud dependency.

## 2. Introduction

Manual digitization and analysis of handwritten notes, academic forms, and historic scripts remain slow and error-prone. While modern cloud OCR services achieve high accuracy on clean printed documents, they frequently raise data-privacy concerns when processing personal handwriting and offer little transparency for educational experimentation. Decode Vision bridges classical computer vision (OpenCV, HOG, LBP, contour geometry) and modern deep learning (custom CNNs, ResNet-18 metric embeddings, and Transformer HTR) inside an interactive, inspectable local laboratory.

## 3. Problem Statement

Conventional handwriting tools suffer from four key gaps:
1. Dependency on external cloud APIs that transmit private student/participant handwriting samples off-device.
2. Closed-set writer classifiers that force unknown handwriting onto a registered identity instead of rejecting unregistered writers.
3. Fragile preprocessing pipelines that fail on skewed, unevenly illuminated, or multi-page PDF documents.
4. Lack of unified local tooling combining digit, case-sensitive character, handwritten word recognition, and foundational CV algorithms with transparent hardware telemetry.

## 4. Project Objectives

- Implement a **local-first hybrid architecture** supporting both an HTTPS Netlify web UI paired via loopback authentication (`127.0.0.1`) and a standalone offline Windows x64 installer.
- Deliver **two primary AI features**: (1) Handwriting DNA writer similarity and open-set identification, and (2) interactive canvas & upload Digit, Character, and Word/Text recognition.
- Provide **ten Toolkit Labs** for transparent image processing, segmentation, feature extraction, edge detection, perspective scanning, quality auditing, performance metrics, and dataset exploration.
- Utilize **native NVIDIA CUDA** acceleration automatically when available (verifying SM 120 / RTX 5050 compatibility) with reliable CPU fallback.
- Maintain strict **consent, security, and privacy guarantees** with zero private data exposed in public repositories.

## 5. Literature Review

1. **LeCun et al. (1998)** introduced Gradient-Based Learning Applied to Document Recognition (LeNet-5 and MNIST), establishing convolutional spatial feature hierarchies for 28×28 digit recognition.
2. **Cohen et al. (2017)** extended MNIST to **EMNIST** derived from NIST Special Database 19, introducing the `ByClass` split supporting all 62 alphanumeric classes (`0–9`, `A–Z`, `a–z`).
3. **Dalal & Triggs (2005)** formulated **Histograms of Oriented Gradients (HOG)**, capturing local edge orientation distributions effective for character and writer stroke texture descriptors.
4. **Ojala et al. (2002)** proposed rotation-invariant **Local Binary Patterns (LBP)** for micro-texture analysis, widely applied in offline writer identification.
5. **He et al. (2016)** introduced **Deep Residual Learning (ResNet)**, enabling reliable transfer learning (`ResNet-18`) on modest domain datasets via skip connections.
6. **Schroff et al. (2015)** demonstrated **Triplet Loss** metric embedding spaces (FaceNet), inspiring L2-normalized embedding centroids and open-set distance rejection.
7. **Li et al. (2023)** presented **TrOCR**, pairing Vision Transformer image encoders with autoregressive text decoders for end-to-end handwritten line recognition without traditional CTC/HMM pipelines.

## 6. Existing System

Existing handwriting solutions typically fall into two categories: (a) general cloud OCR APIs requiring paid keys, active internet connectivity, and third-party data uploads, or (b) single-purpose academic scripts lacking interactive drawing interfaces, PDF rasterization, duplicate detection, open-set unknown rejection, and desktop packaging.

## 7. Proposed System

Decode Vision unifies a responsive React/TypeScript laboratory interface, a local FastAPI engine bound strictly to `127.0.0.1`, SQLite WAL persistence, and GPU-accelerated PyTorch inference/training. Browser clients connect only after explicit user-confirmed 6-digit pairing (`127.0.0.1:8765/pair`), while the Electron Windows desktop build auto-launches and manages the compiled PyInstaller engine transparently offline.

## 8. Software Requirements

- **Frontend:** React 18, TypeScript 5.7, Vite 6, Tailwind CSS 3.4, Recharts, TanStack Query, React Router, Lucide Icons, HTML5 Pointer Canvas.
- **Backend:** Python 3.12, FastAPI 0.115, Uvicorn 0.34, Pydantic 2.11, SQLAlchemy 2.0, SQLite 3 (WAL mode).
- **AI & Computer Vision:** PyTorch 2.11 (`+cu128` / CPU), Torchvision, Transformers (TrOCR), RapidOCR ONNX Runtime, OpenCV 4.11, Scikit-learn, Scikit-image, SciPy, Pillow, pypdfium2, pypdf, python-docx, ReportLab.
- **Desktop & Packaging:** Electron 34, PyInstaller 6 (one-directory), Inno Setup 6.7, PowerShell 5.1+.

## 9. Hardware Requirements

- **Minimum:** Windows 10/11 64-bit x64, 4-core CPU, 8 GB RAM, 6 GB free storage.
- **Recommended / Development Hardware Verified:** Intel Core Ultra 7 255H (16 cores / 16 threads), 24 GB RAM, NVIDIA GeForce RTX 5050 Laptop GPU (8 GB GDDR7 VRAM, SM 12.0 Blackwell, Driver 592.27 / CUDA 12.8+ runtime).

## 10. System Architecture

```mermaid
flowchart LR
    UI["React + Vite UI\n(Netlify HTTPS / Electron)"] -->|"Loopback + Session Token"| API["FastAPI Engine (127.0.0.1:8765)"]
    API --> CV["15-Stage OpenCV Pipeline"]
    API --> ML["PyTorch CUDA/CPU + TrOCR + RapidOCR"]
    API --> DB["SQLite WAL + %LOCALAPPDATA% Storage"]
```

## 11. Use Case Diagram

```mermaid
flowchart TD
    User(["Consented User / Researcher"])
    User --> UC1["Register Writer & Upload 10-15 Pages"]
    User --> UC2["Train Handwriting DNA Model"]
    User --> UC3["Check Unknown Handwriting DNA"]
    User --> UC4["Draw & Classify Digits / Characters / Words"]
    User --> UC5["Run Toolkit Labs (OCR, Studio, Scanner, Quality)"]
    User --> UC6["Inspect Hardware Telemetry & Backup Storage"]
```

## 12. Data Flow Diagram

```mermaid
flowchart LR
    Raw["Raw Image / PDF"] --> Val["Magic-Byte & Dimension Check"]
    Val --> Prep["Grayscale, Orientation, Bg Norm, Deskew"]
    Prep --> Seg["Line & 128x128 Patch Extraction"]
    Seg --> QA["Quality Score & pHash Dedup"]
    QA -->|"Train Split"| Model["ResNet-18 + SVM Baseline"]
    Model --> Centroids["Writer Centroids + Open-Set Threshold"]
    Centroids --> Predict["Match / Unknown Rejection"]
```

## 13. Activity Diagram

```mermaid
stateDiagram-v2
    [*] --> ProfileDraft
    ProfileDraft --> ReadyForTraining : Consent + >=10 Accepted Pages
    ReadyForTraining --> PageSplit : Page-Level 70/15/15 Split
    PageSplit --> TrainingEpoch : AdamW + AMP + Triplet/Cosine Loss
    TrainingEpoch --> TrainingEpoch : Early Stopping Check
    TrainingEpoch --> Evaluation : Held-Out Test & FAR/FRR Calibration
    Evaluation --> ActiveModel : Atomic Checkpoint Save
    ActiveModel --> [*]
```

## 14. Sequence Diagram

```mermaid
sequenceDiagram
    actor U as User
    participant FE as React Frontend
    participant BE as FastAPI Engine
    participant TR as Background Trainer
    U->>FE: Click Start Training
    FE->>BE: POST /api/v1/training/start
    BE->>TR: Submit job_id to ThreadPool
    BE-->>FE: 200 OK { job_id, status: queued }
    loop Every 500ms
        FE->>BE: WS /api/v1/training/ws/{job_id}
        BE-->>FE: Epoch loss, val_acc, VRAM, logs
    end
    TR-->>BE: Save checkpoint + centroids
    BE-->>FE: status: completed + test metrics
```

## 15. Database Schema

```mermaid
erDiagram
    writers ||--o{ handwriting_samples : owns
    handwriting_samples ||--o| processed_samples : produces
    writers ||--o{ writer_embeddings : encodes
    training_runs ||--o{ model_versions : creates
    model_versions ||--o{ writer_embeddings : indexes

    writers {
        int id PK
        string writer_code UK
        string full_name
        int age
        bool consent_confirmed
        string status
    }
    handwriting_samples {
        int id PK
        int writer_id FK
        string sha256_hash
        string perceptual_hash
        float quality_score
        bool is_accepted
    }
    training_runs {
        int id PK
        string job_id UK
        string status
        string device_used
        float val_accuracy
        float test_accuracy
        float open_set_threshold
    }
```

## 16. Dataset Collection Methodology

Participants register with explicit consent and supply 10–15 distinct pages (`PNG`, `JPG`, `JPEG`, `BMP`, `PDF`) across multiple writing sessions containing uppercase, lowercase, digits, common words, repeated passages, and natural paragraphs. Personal attributes (name, age, notes, photos) are isolated purely as display metadata and never enter feature tensors.

## 17. Image Preprocessing

Each uploaded page passes through a deterministic 15-stage pipeline: content validation, grayscale conversion, 90° projection orientation verification, morphological background illumination normalization, bilateral denoising, adaptive/Otsu ink masking, Hough-line deskewing, margin cropping, line projection segmentation, sliding/word 128×128 aspect-preserving patch extraction, intensity normalization, quality scoring (Laplacian blur, contrast, ink coverage), and perceptual-hash (`pHash`) duplicate filtering.

## 18. Feature Extraction

Visual characteristics computed from handwriting regions include HOG descriptors (9 orientations, 16×16 cells), uniform LBP histograms (P=16, R=2), contour aspect ratios, solidity, discrete turning-angle curvature, distance-transform pixel stroke width, Sobel vertical stroke slant angle, inter-component spacing, baseline consistency, and 256-D L2-normalized ResNet-18 embeddings. Static scans explicitly disclaim non-capture of pen pressure or temporal stroke velocity.

## 19. Machine Learning Algorithms

- **Handwriting DNA Baseline:** Standardized HOG + LBP + 10 geometric features fed to a balanced RBF-kernel Support Vector Machine (`SVC(probability=True)`), evaluated via both patch accuracy and page-level mean probability aggregation.
- **Handwriting DNA Primary Model:** Transfer-learned `ResNet-18` backbone with a 256-D L2-normalized projection head trained jointly with Cosine Classifier Cross-Entropy (`scale=16.0`) and Batch-Hard Triplet Margin Loss (`margin=0.25`).
- **Open-Set Unknown Rejection:** Validation-split calibration balances intra-writer 10th-percentile similarity against cross-writer 90th-percentile similarity to establish a rejection threshold separating registered identities from unseen writers.

## 20. CNN Architectures

- **DigitConvNet (MNIST):** Four `3×3` Conv-BatchNorm-ReLU layers (`32→32→64→128`) with two `2×2` MaxPool stages, spatial dropout, and a `256`-unit BatchNorm MLP head outputting 10 digit logits (`0–9`). Multi-digit inputs undergo connected-component & projection valley splitting prior to 28×28 center-of-mass normalization.
- **CharacterResNetLight (EMNIST ByClass 52 Letters):** `3×3` stem (`32` ch) followed by three residual stages (`64→128→256` ch), global average pooling, dropout (`0.3`), and a 52-way linear head covering `A–Z` and `a–z`.

## 21. Writer Identification Methodology

Training splits pages strictly per original document (`70%` train / `15%` validation / `15%` test) *prior* to training augmentations (`±5°` affine, slight scale/translation, brightness jitter, mild blur/noise). During identification (`Check Writing DNA`), extracted patches from the unknown page are encoded and averaged into a unit-norm page vector compared via cosine similarity against enrolled writer centroids.

## 22. Model Training

Training executes outside API request loops via a cancellable background `ThreadPoolExecutor` worker supporting `AdamW`, Cosine Annealing LR, adaptive VRAM-aware batch sizing, CUDA AMP mixed precision, early stopping, atomic temporary-file checkpoint commits, and OOM fallback to CPU.

## 23. Experimental Evaluation

All models were trained and evaluated on the local workstation (**Intel Core Ultra 7 255H**, **24 GB RAM**, **NVIDIA GeForce RTX 5050 Laptop GPU 8 GB GDDR7, SM 12.0**, PyTorch `2.11.0+cu128`).

### 23.1 Handwritten Digit Recognition (DigitConvNet on MNIST)
- **Split:** 54,000 train / 6,000 validation / 10,000 independent test images (8 epochs, batch size 128, AdamW `lr=0.001`).
- **Observed Test Accuracy:** **99.57%** (`Macro Precision = 0.9958`, `Macro Recall = 0.9956`, `Macro F1 = 0.9957`).
- **Inference Latency:** `0.561 ms/sample` on RTX 5050 CUDA (`0.662 ms/sample` on CPU).

### 23.2 Case-Sensitive English Character Recognition (CharacterResNetLight on EMNIST ByClass 52 Letters)
- **Split:** 317,607 train / 35,290 validation / 58,405 independent test letter images (`A–Z`, `a–z`, upright orientation verified via `research/evaluation/emnist_orientation_check.png`, 10 epochs, batch size 256).
- **Observed Test Accuracy:** **87.72%** Top-1 (**99.58% Top-3 accuracy**, `Macro Precision = 0.8296`, `Macro Recall = 0.7754`, `Macro F1 = 0.7765`).
- **Inference Latency:** `1.002 ms/sample` on RTX 5050 CUDA (`2.173 ms/sample` on CPU).
- **Measured Case Ambiguity (Test Set):** Isolated lowercase letters with identical uppercase geometry exhibited high visual confusion (`o -> O: 93.35%`, `c -> C: 92.59%`, `s -> S: 91.08%`, `I -> l: 37.84%`), confirming the scientific necessity of displaying ambiguity advisories when lexical context is absent.

### 23.3 Offline Handwritten Text Recognition (TrOCR Small Handwritten)
- **Runtime Size:** `252.29 MB` local model directory (`models/pretrained/trocr-handwritten`, loaded with `local_files_only=True`).
- **Sanity Verification:** Single-line `"hello"` decoded as `'hello .'` in `394.3 ms` on CUDA; multi-line browser verification transcribed two segmented lines in `2,302.4 ms`.

### 23.4 Handwriting DNA Benchmark (Synthetic Style Test Fixtures)
Because private human participant handwriting samples are excluded until user-provided consent collection, pipeline behavior was benchmarked using three distinct synthetic writing-style fixtures (10 pages per fixture, 30 pages total, 1,664 patches, strict page-level split: 18 train / 6 val / 6 test pages):
- **HOG + LBP + Geometric SVM Baseline (1,792 features):** Patch accuracy `1.000`, Page accuracy `1.000`, Macro F1 `1.000`.
- **ResNet-18 Metric Embedding Network (CUDA, 201.5 MB peak VRAM, 60.6s):** Validation accuracy `1.000`, Held-out test accuracy `1.000`, Macro F1 `1.000`, Calibrated open-set threshold `0.450`.
*(Note: Synthetic fixture accuracy verifies code integrity and non-leakage; real human writer accuracy depends on consented human datasets.)*

### 23.5 Native CUDA vs. CPU Micro-Benchmark
- `16 × 3 × 128 × 128` Conv2D workload: **CPU `430.2` samples/sec (`37.188 ms/batch`)** vs. **RTX 5050 CUDA `5,622.7` samples/sec (`2.846 ms/batch`)** — **13.07× speedup**.

## 24. Results and Discussion

Experimental results demonstrate that transfer-learned ResNet-18 metric embeddings combined with page-level splitting avoid cross-split patch leakage and cleanly reject unregistered styles below calibrated cosine thresholds. For isolated character classification, Top-3 accuracy reaches `99.58%` while Top-1 (`87.72%`) is bounded primarily by scale-invariant upper/lower pairs (`C/c`, `O/o`, `S/s`, `I/l`), motivating the separate TrOCR word/line recognition pipeline for full English words and sentences.

## 25. Application Screenshots

Genuine screenshots captured during automated Chromium browser testing against the live FastAPI engine are stored in `research/screenshots/`:
- [Overview Dashboard](file:///D:/Decode%20Vision/research/screenshots/01_overview_dashboard.png)
- [Register Writer & Quality Audit](file:///D:/Decode%20Vision/research/screenshots/02_register_writer.png)
- [Writer Profiles](file:///D:/Decode%20Vision/research/screenshots/03_writer_profiles.png)
- [Handwriting DNA Training & Live Charts](file:///D:/Decode%20Vision/research/screenshots/04_train_model.png)
- [Check Writing DNA & Candidates](file:///D:/Decode%20Vision/research/screenshots/04b_check_dna.png)
- [Digit Recognition Canvas](file:///D:/Decode%20Vision/research/screenshots/05_digit_recognition.png)
- [Character Recognition Canvas](file:///D:/Decode%20Vision/research/screenshots/06_character_recognition.png)
- [Word & Text Recognition (TrOCR)](file:///D:/Decode%20Vision/research/screenshots/07_text_recognition.png)
- [Toolkit Labs — Feature Extraction](file:///D:/Decode%20Vision/research/screenshots/08_toolkit_features.png)
- [Developers & About (Dark & Light Themes)](file:///D:/Decode%20Vision/research/screenshots/09_about_developers.png)
- [Hardware Benchmark & Settings](file:///D:/Decode%20Vision/research/screenshots/10_settings_benchmark.png)

## 26. Testing

Full verification details are documented in [TEST_REPORT.md](TEST_REPORT.md):
- **Backend (`pytest`):** 13/13 passed (API auth, pairing, Host validation, SQLite integrity & backup, upload magic-byte rejection, path traversal, PDF sample upload, Toolkit Labs CV ops, CPU fallback, GPU benchmark, Digit/Character/TrOCR inference, DNA training, cancellation, open-set rejection, model invalidation).
- **Frontend (`tsc --noEmit` + `vite build` + `vitest`):** Typecheck clean, production build clean, 7/7 Vitest UI tests passed.
- **Browser E2E (`Playwright`):** End-to-end Chromium verification across all views, dark/light themes, and mobile responsiveness (`390×844`) completed with `0` console errors and `0` page errors.

## 27. Security and Privacy

- Loopback-only binding (`127.0.0.1`), Host header enforcement, explicit CORS allowlist, and one-time 6-digit browser pairing (`http://127.0.0.1:8765/pair`).
- Ephemeral desktop session tokens passed via Electron `contextBridge` (`nodeIntegration: false`, `contextIsolation: true`, `sandbox: true`) and restrictive CSP.
- Magic-byte file validation, decompression-bomb pixel caps, PDF page limits, filename sanitization, path traversal guards, Zip-Slip extraction protection, and `weights_only=True` checkpoint loading.

## 28. Limitations

- Initial language support covers **English** handwriting only.
- Isolated single characters (`O/0`, `I/l`, `S/5`, `Z/2`, `C/c`, `W/w`) exhibit inherent visual overlap without surrounding word context.
- Character segmentation via connected components degrades on tightly connected cursive scripts.
- Static scans do not measure physical pen pressure, tilt, or stroke order.
- Windows installer v1.0.0 is unsigned and may trigger an informational Windows SmartScreen notice until signed with an authorized certificate.

## 29. Future Scope

- Word-context disambiguation models combining CNN character proposals with language priors.
- Support for Devanagari / multilingual script datasets trained and independently benchmarked.
- Optional digital stylus (`PointerEvent.pressure` / `tiltX`) capture channels for dynamic signature & kinematics research.
- Code-signed MSIX/EXE distribution pipeline.

## 30. Conclusion

Decode Vision demonstrates that modern deep learning and classical computer vision can operate seamlessly on local consumer hardware—leveraging native CUDA acceleration on modern GPUs like the NVIDIA RTX 5050 while preserving complete offline privacy, open-set scientific honesty, and dual web/desktop accessibility.

## 31. References

1. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). *Gradient-based learning applied to document recognition.* Proceedings of the IEEE, 86(11), 2278–2324.
2. Cohen, G., Afshar, S., Tapson, J., & Van Schaik, A. (2017). *EMNIST: Extending MNIST to handwritten letters.* International Joint Conference on Neural Networks (IJCNN), 2921–2926.
3. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep residual learning for image recognition.* IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 770–778.
4. Schroff, F., Kalenichenko, D., & Philbin, J. (2015). *FaceNet: A unified embedding for face recognition and clustering.* IEEE CVPR, 815–823.
5. Li, M., Lv, T., Chen, J., Cui, L., Lu, Y., Florencio, D., Zhang, C., Li, Z., & Wei, F. (2023). *TrOCR: Transformer-based optical character recognition with pre-trained models.* AAAI Conference on Artificial Intelligence.
6. Dalal, N., & Triggs, B. (2005). *Histograms of oriented gradients for human detection.* IEEE CVPR, 886–893.
7. Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). *Multiresolution gray-scale and rotation invariant texture classification with local binary patterns.* IEEE TPAMI, 24(7), 971–987.
8. Paszke, A., et al. (2019). *PyTorch: An imperative style, high-performance deep learning library.* NeurIPS.
9. Bradski, G. (2000). *The OpenCV Library.* Dr. Dobb's Journal of Software Tools.
