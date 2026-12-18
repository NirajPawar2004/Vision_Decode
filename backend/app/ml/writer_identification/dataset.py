"""Page-level dataset splitting (preventing patch leakage) and realistic handwriting augmentations."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from app.computer_vision.io_utils import load_bgr_image


@dataclass
class PatchRecord:
    writer_id: int
    writer_code: str
    writer_name: str
    sample_id: int
    patch_path: Path


@dataclass
class SplitDataset:
    writer_ids: List[int]
    id_to_index: Dict[int, int]
    index_to_writer: Dict[int, Dict[str, str]]
    train_patches: List[PatchRecord]
    val_patches: List[PatchRecord]
    test_patches: List[PatchRecord]
    train_pages_count: int
    val_pages_count: int
    test_pages_count: int
    split_notes: str


def split_pages_by_writer(
    writer_pages: Dict[int, List[Tuple[int, List[Path], str, str]]],
    *,
    seed: int = 42,
) -> SplitDataset:
    """
    Split accepted handwriting pages strictly at the original-page level per writer
    before patch indexing so no page's patches appear in multiple splits.
    Target split: ~70% train / ~15% val / ~15% test (adjusted safely for smaller sample counts).
    """
    rng = random.Random(seed)
    writer_ids = sorted(writer_pages.keys())
    id_to_index = {wid: idx for idx, wid in enumerate(writer_ids)}
    index_to_writer: Dict[int, Dict[str, str]] = {}

    train_patches: List[PatchRecord] = []
    val_patches: List[PatchRecord] = []
    test_patches: List[PatchRecord] = []
    train_pages_count = 0
    val_pages_count = 0
    test_pages_count = 0

    for wid in writer_ids:
        pages = list(writer_pages[wid])
        if not pages:
            continue
        rng.shuffle(pages)
        n = len(pages)

        if n >= 7:
            n_val = max(1, round(n * 0.15))
            n_test = max(1, round(n * 0.15))
            n_train = max(1, n - n_val - n_test)
        elif n >= 3:
            n_val = 1
            n_test = 1
            n_train = n - 2
        elif n == 2:
            n_val = 1
            n_test = 0
            n_train = 1
        else:
            n_val = 0
            n_test = 0
            n_train = 1

        train_slice = pages[:n_train]
        val_slice = pages[n_train : n_train + n_val]
        test_slice = pages[n_train + n_val :]

        train_pages_count += len(train_slice)
        val_pages_count += len(val_slice)
        test_pages_count += len(test_slice)

        for sid, patch_paths, w_code, w_name in train_slice:
            index_to_writer[id_to_index[wid]] = {"writer_id": str(wid), "writer_code": w_code, "full_name": w_name}
            for p in patch_paths:
                train_patches.append(PatchRecord(wid, w_code, w_name, sid, p))
        for sid, patch_paths, w_code, w_name in val_slice:
            for p in patch_paths:
                val_patches.append(PatchRecord(wid, w_code, w_name, sid, p))
        for sid, patch_paths, w_code, w_name in test_slice:
            for p in patch_paths:
                test_patches.append(PatchRecord(wid, w_code, w_name, sid, p))

    # Fallback if tiny fixture omitted test_slice
    split_notes = "Page-level 70/15/15 split applied strictly before patch training/augmentation."
    if test_pages_count == 0 and val_pages_count > 0:
        split_notes = "Small dataset adjustment: validation pages used for held-out evaluation."

    return SplitDataset(
        writer_ids=writer_ids,
        id_to_index=id_to_index,
        index_to_writer=index_to_writer,
        train_patches=train_patches,
        val_patches=val_patches,
        test_patches=test_patches,
        train_pages_count=train_pages_count,
        val_pages_count=val_pages_count,
        test_pages_count=test_pages_count,
        split_notes=split_notes,
    )


class WriterPatchDataset(Dataset):
    """PyTorch Dataset loading handwriting patches with realistic writer-preserving augmentations."""

    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(
        self,
        records: List[PatchRecord],
        id_to_index: Dict[int, int],
        *,
        augment: bool = False,
        patch_size: int = 128,
    ) -> None:
        self.records = records
        self.id_to_index = id_to_index
        self.augment = augment
        self.patch_size = patch_size

        if augment:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((patch_size, patch_size)),
                    transforms.RandomApply(
                        [
                            transforms.RandomAffine(
                                degrees=5.0,
                                translate=(0.04, 0.04),
                                scale=(0.94, 1.06),
                                fill=255,
                            )
                        ],
                        p=0.65,
                    ),
                    transforms.RandomApply(
                        [transforms.ColorJitter(brightness=0.12, contrast=0.15)],
                        p=0.5,
                    ),
                    transforms.RandomApply(
                        [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))],
                        p=0.2,
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(self.IMAGENET_MEAN, self.IMAGENET_STD),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((patch_size, patch_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(self.IMAGENET_MEAN, self.IMAGENET_STD),
                ]
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        rec = self.records[idx]
        img = Image.open(rec.patch_path).convert("RGB")
        if self.augment and random.random() < 0.25:
            # Mild salt-and-pepper / scanner speckle noise simulation
            arr = np.array(img, dtype=np.int16)
            noise = np.random.normal(0, 4.0, arr.shape).astype(np.int16)
            arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
        tensor = self.transform(img)
        label = self.id_to_index[rec.writer_id]
        return tensor, label, rec.sample_id


def patch_array_to_tensor(patch_gray_or_bgr: np.ndarray, patch_size: int = 128) -> torch.Tensor:
    """Deterministic inference transform for a single 128x128 handwriting patch."""
    if patch_gray_or_bgr.ndim == 2:
        rgb = cv2.cvtColor(patch_gray_or_bgr, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(patch_gray_or_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    tfm = transforms.Compose(
        [
            transforms.Resize((patch_size, patch_size)),
            transforms.ToTensor(),
            transforms.Normalize(WriterPatchDataset.IMAGENET_MEAN, WriterPatchDataset.IMAGENET_STD),
        ]
    )
    return tfm(pil)
