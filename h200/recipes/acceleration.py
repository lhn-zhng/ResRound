"""Select the offline CUDA kernels or the inspectable PyTorch reference."""
from functools import lru_cache
import os
import shutil
import warnings

import torch


@lru_cache(maxsize=None)
def _unavailable(device_index):
    if torch.cuda.get_device_capability(device_index)[0] < 9:
        return "compute capability 9.0 or newer is required"
    cc = os.environ.get("CC")
    if not (shutil.which(cc) if cc else shutil.which("gcc") or shutil.which("clang")):
        return "no host C compiler; set CC to gcc, clang, or the offline zig-cc wrapper"
    try:
        from triton.runtime import driver
        with torch.cuda.device(device_index):
            target = driver.active.get_current_target()
        if target.backend != "cuda":
            return f"unexpected Triton backend {target.backend}"
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


@lru_cache(maxsize=None)
def _warn(reason):
    warnings.warn(f"H200 CUDA kernels unavailable ({reason}). Using the PyTorch reference.",
                  RuntimeWarning, stacklevel=3)


def enabled(tensor):
    if not tensor.is_cuda:
        return False
    mode = os.environ.get("H200_ACCEL", "auto")
    if mode == "0":
        return False
    if mode not in {"auto", "1"}:
        raise ValueError("H200_ACCEL must be auto, 1 (require acceleration), or 0 (reference)")
    reason = _unavailable(tensor.device.index)
    if reason is None:
        return True
    if mode == "1":
        raise RuntimeError(f"H200 acceleration requested but unavailable: {reason}")
    _warn(reason)
    return False
