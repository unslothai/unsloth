# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""What a full card raises, and what a broken one raises."""

import pathlib
import runpy

import pytest
import torch


def the_test_itself():
    """unsloth.out_of_memory for a test that runs a function without importing unsloth."""
    path = pathlib.Path(__file__).resolve().parent.parent / "unsloth" / "out_of_memory.py"
    found = runpy.run_path(str(path))
    return {name: found[name] for name in found["__all__"]}


def driver_error(what):
    """The driver's error: torch.AcceleratorError, a RuntimeError before torch 2.8."""
    message = f"CUDA error: {what}"
    try:
        return getattr(torch, "AcceleratorError", RuntimeError)(message)
    except TypeError:  # it wants an error code in some versions
        return RuntimeError(message)


def full_card_errors():
    return {
        "allocator": torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB"),
        "driver": driver_error("out of memory"),
        "old-torch": RuntimeError("CUDA error: out of memory"),
        "cublas": RuntimeError(
            "CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"
        ),
    }


FULL_CARD = pytest.mark.parametrize("full_card", ["allocator", "driver", "old-torch", "cublas"])
BROKEN_CARD = ["device-side assert triggered", "an illegal memory access was encountered"]
