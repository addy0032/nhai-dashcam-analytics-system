"""High-utilization VRAM management utilities for NVIDIA RTX 4060 Laptop (8 GB VRAM).

Supports persistent multi-model GPU residency (~4.9 GB weights) while guarding against
Windows 11 WDDM PCIe shared-RAM spillover (~6.8-7.2 GB active ceiling).
"""

from __future__ import annotations

import gc
import logging
from typing import Any

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

_CUDA_CONFIGURED = False


def configure_cuda_performance() -> None:
    """Enable TF32 matmul, cuDNN benchmark autotuning, and WDDM-safe VRAM pool cap once."""
    global _CUDA_CONFIGURED
    if _CUDA_CONFIGURED:
        return
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            # Cap PyTorch allocator pool at ~73% (~5.98 GB on 8 GB RTX 4060) so resident ModelPool (~4.9 GB)
            # + concurrent onnxruntime-gpu (256 MB) + CUDA context + Windows 11 DWM stay < 7.1 GB physical VRAM.
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if total_gb <= 9.0:
                torch.cuda.set_per_process_memory_fraction(0.73, device=0)
        except Exception:
            pass
    _CUDA_CONFIGURED = True


def get_device(preferred: str = "cuda") -> torch.device:
    """Return CUDA device if requested and available, otherwise CPU."""
    configure_cuda_performance()
    if preferred.startswith("cuda") and torch.cuda.is_available():
        return torch.device(preferred)
    return torch.device("cpu")


def trim_cuda_cache_if_high(threshold_mb: float = 4950.0) -> None:
    """Release fragmented allocator blocks if reserved VRAM approaches WDDM spill ceiling."""
    if not torch.cuda.is_available():
        return
    reserved_mb = torch.cuda.memory_reserved() / (1024 ** 2)
    if reserved_mb >= threshold_mb:
        torch.cuda.empty_cache()


def unload_model(*models: Any) -> None:
    """Explicitly move models off GPU, delete references, and clear CUDA cache."""
    for m in models:
        if m is None:
            continue
        try:
            if hasattr(m, "to"):
                m.to("cpu")
        except Exception:
            pass
        del m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def log_vram(tag: str = "") -> dict[str, float]:
    """Return and log current GPU memory usage in MB."""
    if not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0}
    alloc = torch.cuda.memory_allocated() / (1024 ** 2)
    reserved = torch.cuda.memory_reserved() / (1024 ** 2)
    peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
    logger.debug(
        "[VRAM %s] allocated=%.1f MB, reserved=%.1f MB, peak=%.1f MB",
        tag,
        alloc,
        reserved,
        peak,
    )
    return {"allocated_mb": alloc, "reserved_mb": reserved, "peak_mb": peak}


def cap_image_long_side(
    image: np.ndarray,
    max_long_side: int = 1536,
    divisible_by: int = 1,
) -> tuple[np.ndarray, float]:
    """Downscale image proportionally if max(H, W) exceeds max_long_side."""
    h, w = image.shape[:2]
    long_side = max(h, w)
    if long_side <= max_long_side and (divisible_by <= 1 or (w % divisible_by == 0 and h % divisible_by == 0)):
        return image, 1.0

    scale = min(1.0, max_long_side / float(long_side))
    new_w = max(divisible_by, int(round(w * scale)))
    new_h = max(divisible_by, int(round(h * scale)))
    if divisible_by > 1:
        new_w = max(divisible_by, (new_w // divisible_by) * divisible_by)
        new_h = max(divisible_by, (new_h // divisible_by) * divisible_by)

    if new_w == w and new_h == h:
        return image, 1.0

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, new_w / float(w)
