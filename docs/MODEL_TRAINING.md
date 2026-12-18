# Decode Vision — Model Training & Evaluation Guide

## 1. Public Recognition Models (`scripts/train-models.ps1`)
- **DigitNet (MNIST):** Trained on 54,000 MNIST training samples (6,000 validation), evaluated on 10,000 independent MNIST test images.
- **CharacterNet (EMNIST ByClass 52 Letters):** Trained exclusively on classes `10..61` (`A–Z`, `a–z`) after correcting EMNIST column-major transposition (`arr.T`). Visual orientation verification is saved to `research/evaluation/emnist_orientation_check.png`.
- **TrOCR Handwritten (`microsoft/trocr-small-handwritten`):** Cached locally under `models/pretrained/trocr-handwritten` and loaded strictly offline (`local_files_only=True`).

## 2. Handwriting DNA Training Workflow
- **Page-Level Split:** Accepted pages per writer are split 70% Train / 15% Validation / 15% Test *before* patch extraction or training augmentation so patches from the same physical page never leak across splits.
- **Baseline Model:** HOG (9 orientations, 16×16 cell) + uniform LBP (P=16, R=2) + 10 stroke-geometry descriptors → `StandardScaler` + balanced RBF `SVC`.
- **Primary Deep Learning Model:** `ResNet-18` (ImageNet-1K transfer backbone) → 256-D L2-normalized projection head trained with `AdamW` + Cosine Annealing LR + joint Cosine Cross-Entropy and Batch-Hard Triplet Margin Loss.
- **Open-Set Calibration:** Computes intra-writer 10th-percentile vs. cross-writer 90th-percentile cosine similarities on the validation split to calibrate the unknown-writer rejection threshold.
