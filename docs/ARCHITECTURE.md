# Decode Vision System Architecture

## 1. Local-First Hybrid Model

Decode Vision reuses a single React + TypeScript frontend and a single Python FastAPI + PyTorch AI engine across both **Online Website Mode (Netlify HTTPS)** and **Offline Desktop Mode (Electron + PyInstaller)**.

```mermaid
flowchart TB
    subgraph ClientModes ["Frontend Delivery Modes"]
        Web["Netlify HTTPS Web App\n(Static React + Vite Dist)"]
        Desktop["Electron Desktop Shell\n(Local HTTP Static Server + IPC Token)"]
    end

    subgraph SecurityLayer ["Loopback Security Boundary (127.0.0.1:8765)"]
        HostGuard["Host & CORS Origin Validator"]
        Pair["6-Digit Pairing / Desktop Token Auth"]
        UploadGuard["Magic-Byte, Dimension, PDF-Page & Zip-Slip Guard"]
    end

    subgraph CoreEngine ["Decode Vision Python AI Engine"]
        DeviceMgr["DeviceManager\n(CUDA SM120 Tensor Verify / CPU Fallback)"]
        CV["Computer Vision Pipeline\n(OpenCV + skimage + pypdfium2)"]
        DNA["Handwriting DNA\n(ResNet-18 Metric + HOG/LBP SVM + Open-Set)"]
        Rec["Recognition Engines\n(MNIST DigitNet, EMNIST52 CharNet, TrOCR)"]
        OCR["Toolkit Labs\n(RapidOCR, Studio, Scanner, Quality, Metrics)"]
        Jobs["Background ThreadPool Trainer\n(WebSocket + SSE Live Stream)"]
    end

    subgraph Persistence ["Local Platform User Storage"]
        SQLite[("SQLite WAL\ndecode_vision.db")]
        FS["Datasets / Processed Patches / Checkpoints / Exports"]
    end

    Web --> HostGuard
    Desktop --> HostGuard
    HostGuard --> Pair --> UploadGuard
    UploadGuard --> CV
    UploadGuard --> Rec
    UploadGuard --> OCR
    CV --> DNA
    DNA --> Jobs
    Jobs --> DeviceMgr
    Rec --> DeviceMgr
    DNA --> SQLite
    DNA --> FS
    Rec --> SQLite
```

## 2. Activity Flow — Handwriting DNA Pipeline

```mermaid
flowchart TD
    A["Upload PNG / JPG / BMP / PDF"] --> B["Magic-Byte & Dimension Validation"]
    B --> C["Grayscale + 90° Orientation Check"]
    C --> D["Morphological Background Normalization"]
    D --> E["Bilateral Denoising + Adaptive/Otsu Mask"]
    E --> F["Hough Line Deskew + Margin Cropping"]
    F --> G["Line Projection Segmentation & Patch Extraction (128x128)"]
    G --> H["Quality Audit & pHash Duplicate Filter"]
    H -->|"Accepted"| I["Page-Level 70/15/15 Split"]
    H -->|"Rejected/Dup"| J["Flagged with Actionable Warning"]
    I --> K["ResNet-18 Metric + Triplet Training & Baseline SVM"]
    K --> L["Validation Open-Set Threshold Calibration"]
    L --> M["Active Checkpoint + Writer Centroids Saved"]
```

## 3. Sequence Diagram — Browser Pairing & Inference

```mermaid
sequenceDiagram
    actor User
    participant Web as Netlify / Browser UI
    participant Engine as Local FastAPI (127.0.0.1:8765)
    participant GPU as CUDA / CPU Runtime

    User->>Web: Open Decode Vision
    Web->>Engine: GET /api/v1/health
    Engine-->>Web: { status: ok, pairing_required: true, execution_mode: CUDA }
    User->>Web: Click "Authorize Session"
    Web->>Engine: POST /api/v1/auth/pair/request
    Engine-->>Web: { pairing_id, approval_url }
    User->>Engine: View 6-digit code at 127.0.0.1:8765/pair
    User->>Web: Enter 6-digit code
    Web->>Engine: POST /api/v1/auth/pair/confirm
    Engine-->>Web: { session_token }
    User->>Web: Upload Handwriting / Draw on Canvas
    Web->>Engine: POST /api/v1/... + X-Decode-Session
    Engine->>GPU: Execute tensor inference
    GPU-->>Engine: Probabilities / Embeddings
    Engine-->>Web: JSON result + latency + device metadata
```
