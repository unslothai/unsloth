# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import os

HIDDEN_ACCELERATORS = {
    "CUDA_VISIBLE_DEVICES": "",
    "ZE_AFFINITY_MASK": "-1",
}

_REAL_ACCELERATOR: bool | None = None
_REAL_CUDA: bool | None = None


def _ask(probe) -> bool:
    try:
        return bool(probe())
    except Exception:
        # torch.accelerator (torch<2.6) and XPU-less torch.xpu raise.
        return False


def _record() -> None:
    global _REAL_ACCELERATOR, _REAL_CUDA
    try:
        import torch
    except Exception:
        _REAL_ACCELERATOR, _REAL_CUDA = False, False
        return
    _REAL_CUDA = _ask(lambda: hasattr(torch, "cuda") and torch.cuda.is_available())
    _REAL_ACCELERATOR = (
        _REAL_CUDA
        or _ask(lambda: hasattr(torch, "xpu") and torch.xpu.is_available())
        or _ask(lambda: hasattr(torch, "accelerator") and torch.accelerator.is_available())
    )


def has_real_accelerator() -> bool:
    if _REAL_ACCELERATOR is None:
        _record()
    return _REAL_ACCELERATOR


def has_real_cuda() -> bool:
    if _REAL_CUDA is None:
        _record()
    return _REAL_CUDA


def has_real_nvidia() -> bool:
    """False on every ROCm build, including one whose only sign is the +rocm version tag."""
    if not has_real_cuda():
        return False
    import torch

    return not torch.version.hip and "rocm" not in str(torch.__version__).lower()


def hide_accelerators(env = None):
    env = os.environ if env is None else env
    env.update(HIDDEN_ACCELERATORS)
    return env
