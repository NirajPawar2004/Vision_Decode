"""Prepare bundled pretrained models (ResNet-18, TrOCR) and train/evaluate MNIST & EMNIST52 CNNs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, resnet18

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.core.device import get_device_manager
from app.ml.character_recognition.model import (
    EMNIST52_CLASSES,
    EMNIST52_MEAN,
    EMNIST52_STD,
    CharacterResNetLight,
)
from app.ml.digit_recognition.model import MNIST_MEAN, MNIST_STD, DigitConvNet
from app.ml.model_registry import atomic_torch_save, compute_file_sha256


class EMNISTLetters52Wrapper(Dataset):
    """Wraps torchvision EMNIST(split='byclass'), fixes Matlab transpose, and filters to 52 A-Z/a-z classes."""

    def __init__(self, base_dataset: datasets.EMNIST, indices: List[int], transform: Any = None) -> None:
        self.base = base_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        raw_idx = self.indices[idx]
        img, orig_label = self.base[raw_idx]
        # Fix EMNIST transpose so characters are upright and un-mirrored
        arr = np.array(img, dtype=np.uint8).T
        upright_img = Image.fromarray(arr)
        if self.transform is not None:
            tensor = self.transform(upright_img)
        else:
            tensor = transforms.ToTensor()(upright_img)
        # orig_label is 10..61 -> shift to 0..51 matching EMNIST52_CLASSES
        return tensor, int(orig_label) - 10


def save_emnist_orientation_grid(dataset: EMNISTLetters52Wrapper, out_path: Path) -> None:
    """Save a visual grid of upright EMNIST letters for manual orientation verification."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = 10
    rows = 4
    cell = 44
    canvas = Image.new("RGB", (cols * cell, rows * cell), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    seen = {}
    for i in range(min(2500, len(dataset))):
        t, lbl = dataset[i]
        ch = EMNIST52_CLASSES[lbl]
        if ch not in seen and ch in ("A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R", "S", "T", "W", "Z", "a", "b", "d", "e", "f", "g", "h", "m", "n", "p", "q", "r", "t", "y"):
            seen[ch] = (t.squeeze(0).numpy() * 255).astype(np.uint8)
        if len(seen) >= cols * rows:
            break
    for idx, (ch, arr) in enumerate(seen.items()):
        r, c = divmod(idx, cols)
        tile = Image.fromarray(arr).resize((28, 28))
        canvas.paste(tile.convert("RGB"), (c * cell + 8, r * cell + 14))
        draw.text((c * cell + 4, r * cell + 2), ch, fill=(34, 211, 238))
    canvas.save(out_path)


def prepare_resnet18_backbone(models_dir: Path) -> Dict[str, Any]:
    target = models_dir / "pretrained" / "resnet18-f37072fd.pth"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        print("[1/4] Downloading Torchvision ResNet-18 ImageNet1K weights...")
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        torch.save(model.state_dict(), target)
    sha = compute_file_sha256(target)
    size_bytes = target.stat().st_size
    print(f"      ResNet-18 ready: {target} ({size_bytes / 1e6:.2f} MB, sha256={sha[:12]}...)")
    return {"file_path": "models/pretrained/resnet18-f37072fd.pth", "sha256": sha, "size_bytes": size_bytes}


def prepare_trocr(models_dir: Path, device: torch.device) -> Dict[str, Any]:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    target_dir = models_dir / "pretrained" / "trocr-handwritten"
    target_dir.mkdir(parents=True, exist_ok=True)
    repo_id = "microsoft/trocr-small-handwritten"
    config_file = target_dir / "config.json"
    if not config_file.exists():
        print(f"[2/4] Downloading {repo_id} for offline HTR...")
        processor = TrOCRProcessor.from_pretrained(repo_id)
        model = VisionEncoderDecoderModel.from_pretrained(repo_id)
        processor.save_pretrained(str(target_dir))
        model.save_pretrained(str(target_dir))
    else:
        print(f"[2/4] Loading cached local TrOCR from {target_dir}...")
        processor = TrOCRProcessor.from_pretrained(str(target_dir), local_files_only=True)
        model = VisionEncoderDecoderModel.from_pretrained(str(target_dir), local_files_only=True)

    # Sanity check inference & measure latency
    model.to(device).eval()
    img = Image.new("RGB", (320, 80), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 36)
    except Exception:
        font = ImageFont.load_default()
    draw.text((24, 18), "hello", fill=(10, 10, 10), font=font)

    t0 = time.perf_counter()
    pixel_values = processor(images=img, return_tensors="pt").pixel_values.to(device)
    with torch.no_grad():
        ids = model.generate(pixel_values, max_new_tokens=16)
    decoded = processor.batch_decode(ids, skip_special_tokens=True)[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    total_size = sum(f.stat().st_size for f in target_dir.rglob("*") if f.is_file())
    weights_bin = target_dir / "model.safetensors"
    if not weights_bin.exists():
        weights_bin = target_dir / "pytorch_model.bin"
    sha = compute_file_sha256(weights_bin) if weights_bin.exists() else None
    print(f"      TrOCR ready ({total_size / 1e6:.2f} MB) | sanity decoded='{decoded}' in {latency_ms:.1f} ms")
    return {
        "file_path": "models/pretrained/trocr-handwritten",
        "sha256": sha,
        "size_bytes": total_size,
        "sanity_decoded": decoded,
        "sanity_latency_ms": round(latency_ms, 2),
    }


def measure_inference_latency(model: nn.Module, sample_shape: tuple[int, ...], device: torch.device) -> float:
    model = model.to(device).eval()
    x = torch.randn(*sample_shape, device=device)
    with torch.no_grad():
        for _ in range(5):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(50):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return round(((time.perf_counter() - t0) * 1000.0) / 50.0, 3)


def train_mnist(data_dir: Path, models_dir: Path, eval_dir: Path, device: torch.device, epochs: int = 8) -> Dict[str, Any]:
    print(f"[3/4] Training DigitConvNet on MNIST ({epochs} epochs on {device})...")
    weights_path = models_dir / "weights" / "digit_cnn_mnist.pt"

    train_tfm = transforms.Compose(
        [
            transforms.RandomAffine(degrees=8, translate=(0.06, 0.06), scale=(0.92, 1.08)),
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )
    eval_tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )

    full_train = datasets.MNIST(root=str(data_dir), train=True, download=True, transform=train_tfm)
    full_train_eval = datasets.MNIST(root=str(data_dir), train=True, download=False, transform=eval_tfm)
    test_ds = datasets.MNIST(root=str(data_dir), train=False, download=True, transform=eval_tfm)

    # Split 60,000 -> 54,000 train / 6,000 val
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(full_train))
    train_idx = perm[:54000].tolist()
    val_idx = perm[54000:].tolist()

    train_loader = DataLoader(Subset(full_train, train_idx), batch_size=128, shuffle=True, num_workers=0)
    val_loader = DataLoader(Subset(full_train_eval, val_idx), batch_size=256, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    model = DigitConvNet(num_classes=10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None
    history = []
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_ok = 0
        tr_n = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(bx)
            loss = crit(out, by)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * bx.size(0)
            tr_ok += int((out.argmax(1) == by).sum().item())
            tr_n += bx.size(0)
        sched.step()

        model.eval()
        val_ok = 0
        val_n = 0
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                val_loss += float(crit(out, by).item()) * bx.size(0)
                val_ok += int((out.argmax(1) == by).sum().item())
                val_n += bx.size(0)

        va = val_ok / val_n
        ta = tr_ok / tr_n
        history.append(
            {
                "epoch": ep,
                "train_loss": round(tr_loss / tr_n, 4),
                "val_loss": round(val_loss / val_n, 4),
                "train_accuracy": round(ta, 4),
                "val_accuracy": round(va, 4),
            }
        )
        print(f"      Epoch {ep}/{epochs}: train_acc={ta*100:.2f}% | val_acc={va*100:.2f}%")
        if va > best_val_acc:
            best_val_acc = va
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    train_secs = round(time.perf_counter() - t_start, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device).eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            preds = model(bx.to(device)).argmax(1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(by.numpy().tolist())

    test_acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    sha = atomic_torch_save({"model_state_dict": best_state, "test_accuracy": test_acc}, weights_path)
    cpu_lat = measure_inference_latency(model, (1, 1, 28, 28), torch.device("cpu"))
    gpu_lat = measure_inference_latency(model, (1, 1, 28, 28), device) if device.type == "cuda" else None

    eval_report = {
        "model": "Decode Vision DigitNet (MNIST)",
        "architecture": "DigitConvNet",
        "dataset": "MNIST (0-9)",
        "split_methodology": "Official MNIST 60,000 train split partitioned 54,000 train / 6,000 val (seed=42); evaluated on official 10,000 test split",
        "sample_counts": {"train": 54000, "val": 6000, "test": len(test_ds)},
        "training_params": {"epochs": epochs, "batch_size": 128, "optimizer": "AdamW", "lr": 0.001},
        "training_seconds": train_secs,
        "device_used": str(device),
        "test_accuracy": round(test_acc, 4),
        "macro_precision": round(float(prec), 4),
        "macro_recall": round(float(rec), 4),
        "macro_f1": round(float(f1), 4),
        "latency_cpu_ms_per_sample": cpu_lat,
        "latency_gpu_ms_per_sample": gpu_lat,
        "history": history,
        "confusion_matrix": cm,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "digit_mnist_eval.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print(f"      MNIST Test Accuracy = {test_acc*100:.2f}%, Macro F1 = {f1:.4f} (saved {weights_path})")
    return {"file_path": "models/weights/digit_cnn_mnist.pt", "sha256": sha, "size_bytes": weights_path.stat().st_size}


def train_emnist52(data_dir: Path, models_dir: Path, eval_dir: Path, device: torch.device, epochs: int = 10) -> Dict[str, Any]:
    print(f"[4/4] Preparing EMNIST ByClass (52 English letters A-Z, a-z) & training CharacterResNetLight on {device}...")
    weights_path = models_dir / "weights" / "character_cnn_emnist52.pt"

    base_train = datasets.EMNIST(root=str(data_dir), split="byclass", train=True, download=True)
    base_test = datasets.EMNIST(root=str(data_dir), split="byclass", train=False, download=True)

    # Filter strictly to classes 10..61 (A-Z, a-z), excluding 0..9 digits
    train_letter_indices = torch.where(base_train.targets >= 10)[0].tolist()
    test_letter_indices = torch.where(base_test.targets >= 10)[0].tolist()

    train_tfm = transforms.Compose(
        [
            transforms.RandomAffine(degrees=6, translate=(0.05, 0.05), scale=(0.94, 1.06)),
            transforms.ToTensor(),
            transforms.Normalize((EMNIST52_MEAN,), (EMNIST52_STD,)),
        ]
    )
    eval_tfm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((EMNIST52_MEAN,), (EMNIST52_STD,)),
        ]
    )

    # Save upright verification grid before training
    vis_ds = EMNISTLetters52Wrapper(base_train, train_letter_indices[:3000], transform=transforms.ToTensor())
    save_emnist_orientation_grid(vis_ds, eval_dir / "emnist_orientation_check.png")

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(train_letter_indices))
    split_pt = int(len(perm) * 0.9)
    tr_idx = [train_letter_indices[i] for i in perm[:split_pt]]
    va_idx = [train_letter_indices[i] for i in perm[split_pt:]]

    train_ds = EMNISTLetters52Wrapper(base_train, tr_idx, transform=train_tfm)
    val_ds = EMNISTLetters52Wrapper(base_train, va_idx, transform=eval_tfm)
    test_ds = EMNISTLetters52Wrapper(base_test, test_letter_indices, transform=eval_tfm)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)

    model = CharacterResNetLight(num_classes=52).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None
    history = []
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_ok = 0
        tr_n = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(bx)
            loss = crit(out, by)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * bx.size(0)
            tr_ok += int((out.argmax(1) == by).sum().item())
            tr_n += bx.size(0)
        sched.step()

        model.eval()
        val_ok = 0
        val_n = 0
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                val_loss += float(crit(out, by).item()) * bx.size(0)
                val_ok += int((out.argmax(1) == by).sum().item())
                val_n += bx.size(0)

        va = val_ok / val_n
        ta = tr_ok / tr_n
        history.append(
            {
                "epoch": ep,
                "train_loss": round(tr_loss / tr_n, 4),
                "val_loss": round(val_loss / val_n, 4),
                "train_accuracy": round(ta, 4),
                "val_accuracy": round(va, 4),
            }
        )
        print(f"      Epoch {ep}/{epochs}: train_acc={ta*100:.2f}% | val_acc={va*100:.2f}%")
        if va > best_val_acc:
            best_val_acc = va
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    train_secs = round(time.perf_counter() - t_start, 2)
    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device).eval()

    y_true, y_pred = [], []
    top3_correct = 0
    with torch.no_grad():
        for bx, by in test_loader:
            logits = model(bx.to(device)).cpu()
            preds = logits.argmax(1).numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(by.numpy().tolist())
            top3 = torch.topk(logits, k=3, dim=1).indices.numpy()
            for t, row3 in zip(by.numpy(), top3):
                if t in row3:
                    top3_correct += 1

    test_acc = float(accuracy_score(y_true, y_pred))
    top3_acc = float(top3_correct / len(y_true))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(52)))

    # Compute real upper-vs-lower ambiguity rates for O/o, S/s, C/c, Z/z, I/l
    ambig_stats = {}
    for pair in [("O", "o"), ("S", "s"), ("C", "c"), ("Z", "z"), ("I", "l"), ("V", "v"), ("W", "w"), ("X", "x")]:
        i1 = EMNIST52_CLASSES.index(pair[0])
        i2 = EMNIST52_CLASSES.index(pair[1])
        total_1 = int(cm[i1].sum())
        total_2 = int(cm[i2].sum())
        conf_1_as_2 = round(float(cm[i1, i2] / max(1, total_1)), 4)
        conf_2_as_1 = round(float(cm[i2, i1] / max(1, total_2)), 4)
        ambig_stats[f"{pair[0]}_vs_{pair[1]}"] = {
            f"{pair[0]}_predicted_as_{pair[1]}": conf_1_as_2,
            f"{pair[1]}_predicted_as_{pair[0]}": conf_2_as_1,
        }

    sha = atomic_torch_save({"model_state_dict": best_state, "test_accuracy": test_acc}, weights_path)
    cpu_lat = measure_inference_latency(model, (1, 1, 28, 28), torch.device("cpu"))
    gpu_lat = measure_inference_latency(model, (1, 1, 28, 28), device) if device.type == "cuda" else None

    eval_report = {
        "model": "Decode Vision CharacterNet (EMNIST ByClass 52 Letters)",
        "architecture": "CharacterResNetLight",
        "dataset": "EMNIST ByClass filtered strictly to 52 English letter classes (A-Z, a-z)",
        "split_methodology": "EMNIST ByClass letter samples split 90% train / 10% val (seed=42); evaluated on official EMNIST ByClass test split letters",
        "sample_counts": {"train": len(tr_idx), "val": len(va_idx), "test": len(test_letter_indices)},
        "training_params": {"epochs": epochs, "batch_size": 256, "optimizer": "AdamW", "lr": 0.0012},
        "training_seconds": train_secs,
        "device_used": str(device),
        "test_accuracy": round(test_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "macro_precision": round(float(prec), 4),
        "macro_recall": round(float(rec), 4),
        "macro_f1": round(float(f1), 4),
        "ambiguous_case_confusion_rates": ambig_stats,
        "latency_cpu_ms_per_sample": cpu_lat,
        "latency_gpu_ms_per_sample": gpu_lat,
        "history": history,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }
    (eval_dir / "character_emnist52_eval.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print(f"      EMNIST-52 Test Accuracy = {test_acc*100:.2f}%, Top-3 = {top3_acc*100:.2f}%, Macro F1 = {f1:.4f}")
    return {"file_path": "models/weights/character_cnn_emnist52.pt", "sha256": sha, "size_bytes": weights_path.stat().st_size}


def update_manifest(models_dir: Path, updates: Dict[str, Dict[str, Any]]) -> None:
    manifest_path = models_dir / "manifests" / "models_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest.get("models", []):
        mid = entry["id"]
        if mid in updates:
            entry["sha256"] = updates[mid].get("sha256")
            entry["size_bytes"] = updates[mid].get("size_bytes")
            entry["status"] = "ready"
        elif mid == "rapidocr-onnx":
            try:
                import rapidocr_onnxruntime  # noqa: F401
                entry["status"] = "ready"
            except Exception:
                entry["status"] = "missing"
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and train Decode Vision baseline/recognition models.")
    parser.add_argument("--mnist-epochs", type=int, default=8)
    parser.add_argument("--emnist-epochs", type=int, default=10)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    models_dir = REPO_ROOT / "models"
    data_dir = REPO_ROOT / "datasets" / "public_benchmarks"
    eval_dir = REPO_ROOT / "research" / "evaluation"
    data_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    dev_mgr = get_device_manager("auto")
    device = dev_mgr.get_torch_device()
    print(f"Execution Device: {device} | GPU={dev_mgr.diagnostics.gpu_name} | CC={dev_mgr.diagnostics.compute_capability}")

    updates: Dict[str, Dict[str, Any]] = {}
    if not args.skip_download:
        updates["resnet18-imagenet1k"] = prepare_resnet18_backbone(models_dir)
        updates["trocr-handwritten"] = prepare_trocr(models_dir, device)

    updates["digit-cnn-mnist"] = train_mnist(data_dir, models_dir, eval_dir, device, epochs=args.mnist_epochs)
    updates["character-cnn-emnist52"] = train_emnist52(data_dir, models_dir, eval_dir, device, epochs=args.emnist_epochs)
    update_manifest(models_dir, updates)
    print("All models prepared, trained, evaluated, and manifest updated!")


if __name__ == "__main__":
    main()
