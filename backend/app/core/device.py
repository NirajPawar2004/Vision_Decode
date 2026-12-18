"""Hardware and native CUDA acceleration detection, validation, and benchmarking."""

from __future__ import annotations

import logging
import platform
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import psutil
import torch

logger = logging.getLogger("decode_vision.device")


@dataclass
class DeviceDiagnostics:
    """Snapshot of PyTorch, CUDA, GPU, and host hardware status."""

    pytorch_version: str
    cuda_built_version: Optional[str]
    cuda_available: bool
    cuda_device_count: int
    gpu_name: Optional[str]
    compute_capability: Optional[str]
    supported_cuda_arches: List[str]
    gpu_total_memory_mb: Optional[float]
    gpu_free_memory_mb: Optional[float]
    gpu_allocated_memory_mb: Optional[float]
    cuda_tensor_verified: bool
    requested_mode: str
    active_device: str
    execution_mode: str  # "CUDA" | "CPU"
    fallback_reason: Optional[str]
    amp_supported: bool
    cpu_name: str
    cpu_cores_physical: Optional[int]
    cpu_cores_logical: Optional[int]
    ram_total_gb: float
    ram_used_gb: float
    ram_percent: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DeviceManager:
    """Manages execution device probing, CUDA tensor verification, OOM safety, and benchmarking."""

    def __init__(self, preferred_mode: str = "auto") -> None:
        self._preferred_mode = preferred_mode.lower() if preferred_mode else "auto"
        self._diagnostics: Optional[DeviceDiagnostics] = None
        self.refresh(self._preferred_mode)

    @property
    def diagnostics(self) -> DeviceDiagnostics:
        if self._diagnostics is None:
            return self.refresh(self._preferred_mode)
        return self._diagnostics

    @property
    def preferred_mode(self) -> str:
        return self._preferred_mode

    def get_torch_device(self, override: Optional[str] = None) -> torch.device:
        """Return a verified torch.device for inference or training."""
        mode = (override or self._preferred_mode or "auto").lower()
        if mode == "cpu":
            return torch.device("cpu")
        diag = self.refresh(mode)
        if diag.execution_mode == "CUDA":
            return torch.device("cuda:0")
        return torch.device("cpu")

    def refresh(self, preferred_mode: Optional[str] = None) -> DeviceDiagnostics:
        """Re-probe PyTorch, CUDA runtime, GPU compute capability, and memory."""
        if preferred_mode is not None:
            self._preferred_mode = preferred_mode.lower()

        mode = self._preferred_mode
        pytorch_version = torch.__version__
        cuda_built_version = torch.version.cuda
        cuda_available = bool(torch.cuda.is_available())
        cuda_device_count = torch.cuda.device_count() if cuda_available else 0

        supported_arches: List[str] = []
        if hasattr(torch.cuda, "get_arch_list"):
            try:
                supported_arches = list(torch.cuda.get_arch_list())
            except Exception:
                supported_arches = []

        gpu_name: Optional[str] = None
        compute_capability: Optional[str] = None
        gpu_total_mb: Optional[float] = None
        gpu_free_mb: Optional[float] = None
        gpu_alloc_mb: Optional[float] = None
        cuda_tensor_verified = False
        fallback_reason: Optional[str] = None
        active_device = "cpu"
        execution_mode = "CPU"
        amp_supported = False

        if cuda_available and cuda_device_count > 0:
            try:
                props = torch.cuda.get_device_properties(0)
                gpu_name = props.name
                major, minor = torch.cuda.get_device_capability(0)
                compute_capability = f"sm_{major}{minor} ({major}.{minor})"
                gpu_total_mb = round(props.total_memory / (1024 * 1024), 1)
                free_bytes, total_bytes = torch.cuda.mem_get_info(0)
                gpu_free_mb = round(free_bytes / (1024 * 1024), 1)
                gpu_total_mb = round(total_bytes / (1024 * 1024), 1)
                gpu_alloc_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2)
            except Exception as exc:
                fallback_reason = f"Failed to query CUDA device properties: {exc}"
                logger.warning(fallback_reason)

        if mode == "cpu":
            fallback_reason = "CPU execution explicitly selected by user configuration."
        elif not cuda_available or cuda_device_count == 0:
            if cuda_built_version is None:
                fallback_reason = "Installed PyTorch runtime is a CPU-only build without CUDA support."
            else:
                fallback_reason = (
                    "No compatible NVIDIA CUDA GPU or driver runtime detected; falling back to CPU."
                )
        else:
            # Execute a real CUDA tensor operation to verify SM architecture compatibility (e.g., SM 120 Blackwell)
            try:
                a = torch.randn((64, 64), dtype=torch.float32, device="cuda:0")
                b = torch.matmul(a, a.transpose(0, 1))
                _ = float(b.sum().item())
                torch.cuda.synchronize(0)
                del a, b
                cuda_tensor_verified = True
                active_device = "cuda:0"
                execution_mode = "CUDA"
                # Ampere+ / Turing+ support fp16/bf16 AMP reliably
                major, _ = torch.cuda.get_device_capability(0)
                amp_supported = major >= 7
                gpu_alloc_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2)
                free_bytes, _ = torch.cuda.mem_get_info(0)
                gpu_free_mb = round(free_bytes / (1024 * 1024), 1)
            except Exception as exc:
                cuda_tensor_verified = False
                active_device = "cpu"
                execution_mode = "CPU"
                fallback_reason = (
                    f"CUDA tensor verification failed on {gpu_name or 'GPU'} "
                    f"({compute_capability or 'unknown arch'}): {exc}. Falling back to CPU."
                )
                logger.warning(fallback_reason)

        mem = psutil.virtual_memory()
        cpu_name = platform.processor() or platform.machine() or "Unavailable"

        self._diagnostics = DeviceDiagnostics(
            pytorch_version=pytorch_version,
            cuda_built_version=cuda_built_version,
            cuda_available=cuda_available,
            cuda_device_count=cuda_device_count,
            gpu_name=gpu_name,
            compute_capability=compute_capability,
            supported_cuda_arches=supported_arches,
            gpu_total_memory_mb=gpu_total_mb,
            gpu_free_memory_mb=gpu_free_mb,
            gpu_allocated_memory_mb=gpu_alloc_mb,
            cuda_tensor_verified=cuda_tensor_verified,
            requested_mode=mode,
            active_device=active_device,
            execution_mode=execution_mode,
            fallback_reason=fallback_reason,
            amp_supported=amp_supported,
            cpu_name=cpu_name,
            cpu_cores_physical=psutil.cpu_count(logical=False),
            cpu_cores_logical=psutil.cpu_count(logical=True),
            ram_total_gb=round(mem.total / (1024 ** 3), 2),
            ram_used_gb=round(mem.used / (1024 ** 3), 2),
            ram_percent=round(mem.percent, 1),
        )
        return self._diagnostics

    def clear_cache(self) -> None:
        """Safely empty CUDA cache if CUDA is active."""
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception as exc:
                logger.debug("Ignoring CUDA cache clear error: %s", exc)

    def recommend_batch_size(self, requested_batch_size: int, device: torch.device) -> int:
        """Adapt batch size safely based on available GPU memory."""
        if device.type != "cuda":
            return max(2, min(requested_batch_size, 32))
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
            free_gb = free_bytes / (1024 ** 3)
            if free_gb < 2.0:
                return min(requested_batch_size, 4)
            if free_gb < 4.0:
                return min(requested_batch_size, 8)
            return max(2, min(requested_batch_size, 64))
        except Exception:
            return min(requested_batch_size, 16)

    def run_benchmark(self, iterations: int = 20) -> Dict[str, Any]:
        """Run a real PyTorch Conv2D + MatMul micro-benchmark on CPU and CUDA (if verified)."""
        diag = self.refresh()
        results: Dict[str, Any] = {
            "iterations": iterations,
            "input_shape": [16, 3, 128, 128],
            "cpu": None,
            "cuda": None,
            "speedup": None,
            "diagnostics": diag.to_dict(),
        }

        def _bench_device(dev: torch.device) -> Dict[str, Any]:
            conv = torch.nn.Sequential(
                torch.nn.Conv2d(3, 32, kernel_size=3, padding=1),
                torch.nn.BatchNorm2d(32),
                torch.nn.ReLU(),
                torch.nn.Conv2d(32, 64, kernel_size=3, padding=1),
                torch.nn.AdaptiveAvgPool2d((1, 1)),
            ).to(dev)
            conv.eval()
            x = torch.randn(16, 3, 128, 128, device=dev)

            with torch.no_grad():
                for _ in range(3):  # warmup
                    _ = conv(x)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)

                start = time.perf_counter()
                for _ in range(iterations):
                    _ = conv(x)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                elapsed_ms = (time.perf_counter() - start) * 1000.0

            avg_ms = elapsed_ms / iterations
            return {
                "device": str(dev),
                "total_ms": round(elapsed_ms, 2),
                "avg_batch_ms": round(avg_ms, 3),
                "samples_per_sec": round((16 * iterations) / (elapsed_ms / 1000.0), 1),
            }

        results["cpu"] = _bench_device(torch.device("cpu"))

        if diag.cuda_tensor_verified:
            results["cuda"] = _bench_device(torch.device("cuda:0"))
            cpu_ms = results["cpu"]["avg_batch_ms"]
            cuda_ms = results["cuda"]["avg_batch_ms"]
            if cuda_ms > 0:
                results["speedup"] = round(cpu_ms / cuda_ms, 2)
            self.clear_cache()

        return results


_device_manager: Optional[DeviceManager] = None


def get_device_manager(preferred_mode: Optional[str] = None) -> DeviceManager:
    """Get or initialize singleton DeviceManager."""
    global _device_manager
    if _device_manager is None:
        _device_manager = DeviceManager(preferred_mode or "auto")
    elif preferred_mode is not None and preferred_mode.lower() != _device_manager.preferred_mode:
        _device_manager.refresh(preferred_mode)
    return _device_manager
