# Decode Vision — REST & WebSocket API Documentation (v1)

Base URL (loopback only): `http://127.0.0.1:8765/api/v1`  
Interactive OpenAPI Docs: `http://127.0.0.1:8765/docs`

All endpoints except `/health`, `/system/gpu`, and `/auth/pair/*` require the `X-Decode-Session: <token>` header.

## System & Authorization
- `GET /api/v1/health` — Engine liveness, version, database check, CUDA/CPU status.
- `POST /api/v1/auth/pair/request` — Request 6-digit browser pairing session (`{ client_name }`).
- `POST /api/v1/auth/pair/confirm` — Exchange `pairing_id` + 6-digit `code` for `session_token`.
- `GET /api/v1/auth/session` — Validate current session token.
- `GET /api/v1/system/gpu` — Detailed PyTorch, CUDA version, SM capability, VRAM, and fallback diagnostics.
- `GET /api/v1/system/info` — Complete hardware, database integrity, overview stats, and model readiness.
- `POST /api/v1/system/benchmark` — Run real Conv2D CPU vs CUDA throughput benchmark.

## Handwriting DNA — Writers & Samples
- `GET /api/v1/writers` — List registered writers.
- `POST /api/v1/writers` — Create draft or active consented writer profile.
- `GET /api/v1/writers/{id}` — Retrieve writer details and uploaded sample quality records.
- `PATCH /api/v1/writers/{id}` — Update writer metadata/consent.
- `DELETE /api/v1/writers/{id}` — Delete writer, samples, embeddings, and invalidate affected models.
- `POST /api/v1/writers/{id}/photo` — Upload optional profile photo.
- `POST /api/v1/writers/{id}/samples` — Upload PNG/JPG/JPEG/BMP/PDF handwriting pages (runs 15-stage CV + duplicate filter).
- `PUT /api/v1/writers/{id}/samples/{sample_id}` — Replace a specific handwriting page.
- `DELETE /api/v1/writers/{id}/samples/{sample_id}` — Remove a handwriting sample.
- `GET /api/v1/writers/{id}/samples/{sample_id}/preview` — Side-by-side original, processed, line-segmented, and patch previews.
- `GET /api/v1/writers/{id}/export?confirmed_consent=true` — Download consented profile ZIP.

## Handwriting DNA — Training & Identification
- `GET /api/v1/training/dataset-summary` — Per-writer readiness and eligible counts.
- `POST /api/v1/training/start` — Launch background ResNet-18 metric / baseline SVM training job.
- `GET /api/v1/training/status/{job_id}` — Poll live epoch progress, metrics, confusion matrix, logs.
- `POST /api/v1/training/cancel/{job_id}` — Cooperatively cancel active training job.
- `WS /api/v1/training/ws/{job_id}?token=...` — Live WebSocket metrics stream.
- `GET /api/v1/training/events/{job_id}` — Server-Sent Events (SSE) stream.
- `POST /api/v1/dna/identify` — Analyze unknown page against enrolled centroids with open-set rejection.

## Text, Character & Number Recognition
- `POST /api/v1/recognition/digit` — MNIST DigitNet inference (single and segmented multi-digit).
- `POST /api/v1/recognition/character` — EMNIST52 CharacterResNetLight inference (`A–Z`, `a–z`).
- `POST /api/v1/recognition/text` — Line-segmented offline TrOCR handwritten text recognition.
- `POST /api/v1/recognition/text/export` — Export text to `txt`, `docx`, or `pdf`.

## Toolkit Labs & Storage
- `POST /api/v1/toolkit/ocr` · `/htr` · `/preprocess` · `/segment` · `/features` · `/features/export` · `/edges` · `/scan` · `/quality`
- `GET /api/v1/toolkit/performance` · `/toolkit/dataset` · `/toolkit/dataset/export`
- `GET /api/v1/models` · `/history` · `/settings` · `PATCH /settings`
- `POST /api/v1/storage/backup` · `/storage/restore` · `GET /api/v1/storage/integrity`
