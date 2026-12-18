"""CNN architecture and MNIST-compatible 28x28 preprocessing for handwritten digits."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


class DigitConvNet(nn.Module):
    """Compact high-accuracy CNN for 1x28x28 handwritten digit classification (0-9)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def extract_white_on_black_foreground(image: np.ndarray) -> np.ndarray:
    """Convert light-or-dark background handwritten input into white strokes on clean black canvas."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    # Check border pixels to infer background polarity
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    is_light_bg = float(np.median(border)) > 127.0
    if is_light_bg:
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        # Illumination normalization for camera photos
        bg = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
        norm = cv2.divide(blurred.astype(np.float32), np.maximum(bg.astype(np.float32), 1.0), scale=255.0)
        norm_u8 = np.clip(norm, 0, 255).astype(np.uint8)
        _, inv = cv2.threshold(norm_u8, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Keep antialiased stroke intensity inside foreground mask
        fg = np.where(inv > 0, 255 - norm_u8, 0).astype(np.uint8)
        if np.max(fg) > 0:
            fg = cv2.normalize(fg, None, 0, 255, cv2.NORM_MINMAX)
        return fg
    else:
        _, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
        return np.where(mask > 0, gray, 0).astype(np.uint8)


def normalize_crop_to_28x28(crop_white_on_black: np.ndarray) -> Tuple[torch.Tensor, np.ndarray]:
    """Center a cropped white-on-black symbol into a 20x20 box inside a 28x28 MNIST-style tensor."""
    ys, xs = np.where(crop_white_on_black > 18)
    if len(xs) == 0 or len(ys) == 0:
        empty = np.zeros((28, 28), dtype=np.uint8)
        tensor = torch.zeros((1, 1, 28, 28), dtype=torch.float32)
        return tensor, empty

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    tight = crop_white_on_black[y0:y1, x0:x1]

    # Slightly thicken hairline canvas strokes so 28x28 downsampling preserves connectivity
    h, w = tight.shape
    if max(h, w) > 80:
        k = max(2, max(h, w) // 48)
        tight = cv2.dilate(tight, np.ones((k, k), np.uint8), iterations=1)

    # Scale longest edge to 20px inside 28x28 frame
    scale = 20.0 / float(max(h, w))
    new_w = max(1, min(20, int(round(w * scale))))
    new_h = max(1, min(20, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(tight, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    # Center by center-of-mass (LeCun MNIST alignment)
    y_off = (28 - new_h) // 2
    x_off = (28 - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    arr = canvas.astype(np.float32) / 255.0
    total = float(arr.sum())
    if total > 1e-3:
        yy, xx = np.mgrid[0:28, 0:28]
        cy = float((yy * arr).sum() / total)
        cx = float((xx * arr).sum() / total)
        shift_x = int(round(13.5 - cx))
        shift_y = int(round(13.5 - cy))
        if abs(shift_x) <= 4 and abs(shift_y) <= 4:
            mat = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            canvas = cv2.warpAffine(canvas, mat, (28, 28), borderValue=0)

    norm_tensor = ((canvas.astype(np.float32) / 255.0) - MNIST_MEAN) / MNIST_STD
    tensor = torch.from_numpy(norm_tensor).unsqueeze(0).unsqueeze(0)
    return tensor, canvas
