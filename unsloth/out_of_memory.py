# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One answer to "did the GPU run out of memory": PyTorch and the driver raise different errors for it."""

import functools
import re
import sys

import torch

__all__ = ["is_out_of_memory", "out_of_memory_errors", "load_triton_kernels_on_a_full_card"]

_OUT_OF_MEMORY = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)
# The card is named, so host memory or a user's own "out of memory" does not count.
_FULL_CARD = re.compile(r"\b(cuda|hip|xpu|mps|npu)\b.{0,40}\bout of memory", re.IGNORECASE)


def is_out_of_memory(error):
    """PyTorch's allocator raises OutOfMemoryError. The driver (a kernel load, a stream, a graph) raises
    torch.AcceleratorError "CUDA error: out of memory", a plain RuntimeError before torch 2.8, and a library
    such as cuBLAS "CUBLAS_STATUS_ALLOC_FAILED". Other errors, such as an illegal address, are no reason to try again."""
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
    # A failed compile quotes the error it wraps: its own handlers decide, as for PyTorch's error.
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
    if load is None or getattr(load, "_unsloth_full_card", False):
        return

    @functools.wraps(load)
    def _init_handles(self):
        if self.module is not None:
            return
        try:
            return load(self)
        except out_of_memory_errors():
            if torch.cuda.is_current_stream_capturing():
                raise
        torch.cuda.empty_cache()
        load(self)

    _init_handles._unsloth_full_card = True
    CompiledKernel._init_handles = _init_handles
