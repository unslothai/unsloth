# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)
from unsloth.kernels import cuda_runtime, hip_runtime
from unsloth.out_of_memory import is_out_of_memory

FULL = 2  # CUDA_ERROR_OUT_OF_MEMORY and hipErrorOutOfMemory


@pytest.fixture(
    params = [(cuda_runtime, "cu", "CUDA"), (hip_runtime, "hip", "HIP")], ids = ["cuda", "hip"]
)
def driver(request, monkeypatch):
    """Runtime whose driver answers a kernel load with the next of `codes`."""
    runtime, prefix, vendor = request.param
    codes, emptied = [], []
    library = types.SimpleNamespace(
        **{
            f"{prefix}ModuleLoadData": lambda *args: codes.pop(0),
            f"{prefix}ModuleGetFunction": lambda *args: 0,
        }
    )
    monkeypatch.setattr(runtime, "library", lambda name: library)
    monkeypatch.setattr(runtime, "_build", lambda source, options: b"kernel")
    monkeypatch.setattr(runtime, "arch", lambda index: 75 if prefix == "cu" else "gfx1151")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kernels = {}
    load = lambda: runtime.function(kernels, "key", 0, "name", "source", {})
    return types.SimpleNamespace(
        runtime = runtime, vendor = vendor, codes = codes, emptied = emptied, kernels = kernels, load = load
    )


def test_a_kernel_loads_again_once_pytorch_gave_its_unused_memory_back(driver):
    driver.codes[:] = [FULL, 0]
    assert driver.load() is driver.load() is driver.kernels["key"]
    assert len(driver.emptied) == 1


def test_a_card_that_stays_full_raises_pytorchs_own_error(driver, monkeypatch):
    driver.codes[:] = [FULL, FULL]
    with pytest.raises(torch.cuda.OutOfMemoryError, match = f"{driver.vendor} out of memory"):
        driver.load()
    assert len(driver.emptied) == 1 and not driver.kernels
    # Memory freed while a graph records is unsafe.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    driver.codes[:] = [FULL]
    with pytest.raises(torch.cuda.OutOfMemoryError):
        driver.load()
    assert len(driver.emptied) == 1
    # The next try loads it.
    driver.codes[:] = [0]
    assert driver.load() is driver.kernels["key"]


def test_other_errors_stay_what_they_are(driver):
    driver.codes[:] = [200]  # invalid image
    with pytest.raises(RuntimeError, match = "error 200") as raised:
        driver.load()
    assert not is_out_of_memory(raised.value) and not driver.emptied
    compiler = "nvrtcVersion" if driver.vendor == "CUDA" else "hiprtcVersion"
    with pytest.raises(
        RuntimeError, match = "error 2"
    ) as raised:  # the compiler counts its own errors
        driver.runtime.check(FULL, compiler)
    assert not is_out_of_memory(raised.value)
