"""GPU device detection and management."""

from __future__ import annotations

import numpy as np

try:
    import torch

    GPU_AVAILABLE = torch.cuda.is_available()
    TORCH_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False
    TORCH_AVAILABLE = False


def get_device() -> "torch.device":
    """Return the best available device (cuda > cpu)."""
    if GPU_AVAILABLE:
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_name() -> str:
    """Return a human-readable device name."""
    if GPU_AVAILABLE:
        return f"GPU: {torch.cuda.get_device_name(0)}"
    if TORCH_AVAILABLE:
        import os
        n_cores = os.cpu_count() or 1
        return f"CPU ({n_cores} threads, PyTorch available)"
    return "CPU (no PyTorch)"


def to_tensor(
    arr: np.ndarray,
    device: "torch.device | None" = None,
    dtype: "torch.dtype | None" = None,
) -> "torch.Tensor":
    """Convert numpy array to torch tensor on the specified device."""
    if device is None:
        device = get_device()
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if dtype is not None:
        t = t.to(dtype=dtype)
    return t.to(device)


def to_numpy(tensor: "torch.Tensor") -> np.ndarray:
    """Convert torch tensor to numpy array."""
    return tensor.detach().cpu().numpy()
