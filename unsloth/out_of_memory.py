# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools
import re
import sys

import torch

__all__ = ["is_out_of_memory", "out_of_memory_errors", "load_triton_kernels_on_a_full_card"]

_OUT_OF_MEMORY = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
# The card is named, so host memory or a user's own "out of memory" does not count.
_FULL_CARD = re.compile(
    r"\b(cuda|hip|xpu|mps|npu)\b.{0,40}\bout of memory"
    r"|\b(cudaErrorMemoryAllocation|hipErrorOutOfMemory|CUDA_ERROR_OUT_OF_MEMORY)\b",
    re.IGNORECASE,
)


def is_out_of_memory(error):
    """PyTorch's OutOfMemoryError, or a driver or cuBLAS error for a full card. Errors like an illegal address are not."""
    if isinstance(error, _OUT_OF_MEMORY):
        return True
    text = str(error) if isinstance(error, RuntimeError) else ""
    return "ALLOC_FAILED" in text or _FULL_CARD.search(text) is not None


def out_of_memory_errors():
    """`except out_of_memory_errors():` catches both. Python evaluates it only once something was raised."""
    if torch.compiler.is_dynamo_compiling():
        # Nothing is raised while tracing, and torch 2.6 cannot trace sys.exc_info.
        return (_OUT_OF_MEMORY,)
    error = sys.exc_info()[1]
    # A failed compile quotes the error it wraps: its own handlers decide.
    compiling = type(error).__module__.startswith(("torch._dynamo", "torch._inductor"))
    if not compiling and is_out_of_memory(error):
        return (_OUT_OF_MEMORY, type(error))
    return (_OUT_OF_MEMORY,)


def load_triton_kernels_on_a_full_card():
    """The driver has no room for a kernel while PyTorch keeps unused memory: give that back and load once more."""
    try:
        from triton.compiler import CompiledKernel
    except Exception:
        return
    load = getattr(CompiledKernel, "_init_handles", None)
    # unsloth_zoo sets the same mark on its own retry: only one of the two is installed.
    if load is None or getattr(load, "_unsloth_loads_again", False):
        return

    @functools.wraps(load)
    def _init_handles(self):
        if self.module is not None:
            return
        for last in (False, True):
            try:
                return load(self)
            except out_of_memory_errors():
                if hasattr(self, "_run"):
                    self._run = (
                        None  # Triton 3.5+ would take the kernel for loaded and launch nothing
                    )
                # XPU has no CUDA calls; memory freed while a graph records is unsafe.
                if (
                    last
                    or not torch.cuda.is_initialized()
                    or torch.cuda.is_current_stream_capturing()
                ):
                    raise
            torch.cuda.empty_cache()

    _init_handles._unsloth_loads_again = True
    CompiledKernel._init_handles = _init_handles
