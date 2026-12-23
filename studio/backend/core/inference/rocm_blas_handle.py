# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Discrete Radeon cards: a render thread takes its hipBLAS memory (up to about 110 MiB) before PyTorch's cache fills
the card.

hipBLAS allocates it at a thread's first matrix product, outside PyTorch, whose cache gives nothing back for that. With
0 MiB free the call fails or hipBLASLt ends the process: Krea-2 on an R9700, third picture of a later start, on a new
worker thread. NVIDIA renders on one persistent thread (``diffusion_render_thread``)."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Optional

# "0": the thread's first product takes the memory, as before.
HANDLE_ENV = "UNSLOTH_ROCM_BLAS_HANDLE"
ROOM_MIB = 768
_THREAD = threading.local()


def _card(device: Any) -> Optional[int]:
    """The index of a discrete ROCm card, else None."""
    if os.environ.get(HANDLE_ENV, "").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        import torch

        from .host_pinning import rocm_is_integrated
        from .rocm_bf16 import is_rocm_torch

        dev = torch.device(device)
        if dev.type != "cuda" or not is_rocm_torch(torch) or rocm_is_integrated(dev):
            return None
        return torch.cuda.current_device() if dev.index is None else int(dev.index)
    except Exception:  # noqa: BLE001 - unreadable: render as before
        return None


def _free_mib(index: int) -> int:
    from utils.hardware import trusted_mem_get_info
    return int(trusted_mem_get_info(index)[0]) >> 20


def _multiply(index: int) -> None:
    """One small product per library: 32-bit and 16-bit ones load different kernels."""
    import torch
    with torch.inference_mode():
        for dtype in (torch.float32, torch.bfloat16):
            one = torch.ones(16, 16, dtype = dtype, device = f"cuda:{index}")
            torch.mm(one, one)


def take_handle(device: Any, logger: Any = None) -> None:
    """Once per thread and card, on the thread that renders. PyTorch's unused cache goes back first when the card is
    nearly full; without room even then nothing is taken. PyTorch gets no limit. Never raises."""
    index = _card(device)
    taken = _THREAD.__dict__.setdefault("cards", set())
    if index is None or index in taken:
        return
    try:
        import torch

        free = _free_mib(index)
        if free < ROOM_MIB:
            torch.cuda.empty_cache()
            free = _free_mib(index)
        if free >= ROOM_MIB:
            _multiply(index)
            taken.add(index)
    except Exception as exc:  # noqa: BLE001 - the render takes its own, as before
        (logger or logging.getLogger(__name__)).debug("diffusion.rocm_blas: not taken (%s)", exc)
