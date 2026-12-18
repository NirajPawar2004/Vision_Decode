# Decode Vision — Model Cards

## 1. Decode Vision DigitNet (`digit_cnn_mnist.pt`)
- **Task:** Handwritten digit classification (`0–9`) with connected-component multi-digit segmentation.
- **Architecture:** 4-layer Conv2D + BatchNorm + MaxPool + Dropout + 2-layer MLP classifier (~1.6M parameters).
- **Training Data:** Official MNIST training set (60,000 samples split 54,000 train / 6,000 validation), evaluated independently on the official 10,000 MNIST test set.
- **Input Requirements:** `1 × 28 × 28` normalized grayscale tensor (`mean=0.1307, std=0.3081`), white ink centered in a `20×20` bounding box inside `28×28`.
- **Limitations:** Touching or heavily overlapping digits depend on vertical projection valley splitting; non-numeric symbols are coerced to nearest digit class.

## 2. Decode Vision CharacterNet (`character_cnn_emnist52.pt`)
- **Task:** Case-sensitive English letter classification (`A–Z`, `a–z`, 52 classes).
- **Architecture:** `CharacterResNetLight` (stem + 3 residual stages 64→128→256 + global average pooling).
- **Training Data:** EMNIST ByClass filtered strictly to classes `10..61` (`A–Z`, `a–z`), upright orientation verified (`arr.T`).
- **Known Ambiguous Pairs:** `O/o/0`, `I/l/1`, `S/s/5`, `Z/z/2`, `C/c`, `K/k`, `P/p`, `V/v`, `W/w`, `X/x`. Because single-character inputs lack lexical context, visually identical uppercase and lowercase shapes inherently overlap.

## 3. Offline Handwritten Text Recognition (`microsoft/trocr-small-handwritten`)
- **Task:** English handwritten word and segmented text-line transcription.
- **License:** MIT License.
- **Runtime Policy:** Loaded strictly with `local_files_only=True` from bundled `models/pretrained/trocr-handwritten`.
- **Limitations:** English text only. Multi-line pages depend on upstream projection line segmentation. Token scores represent length-normalized beam log-probability proxies, not calibrated word certainty.

## 4. Handwriting DNA (`ResNet18WriterMetricNet` & `HOG+LBP+Geometric SVM`)
- **Task:** Closed- and open-set writer similarity analysis across enrolled consented profiles.
- **Architecture:** Transfer-learned `ResNet-18` (BSD-3-Clause ImageNet-1K backbone) + 256-D L2-normalized projection head trained jointly with Cosine Classifier Cross-Entropy and Batch-Hard Triplet Margin Loss, compared experimentally against an RBF SVM over HOG + LBP + stroke geometry features.
- **Open-Set Rejection:** Unknown/unregistered handwriting is rejected when page-mean centroid cosine similarity falls below the validation-calibrated threshold.
- **Limitations:** Static images cannot capture pen pressure, velocity, or stroke ordering. Accuracy depends on collecting 10–15 varied pages per writer across multiple sessions.
