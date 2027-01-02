# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)
from unsloth import out_of_memory
from unsloth.kernels import (
    cuda_runtime,
    gguf_lora_rows_hip,
    hip_runtime,
    nf4_experts_cuda,
    nf4_lora_rows_cuda,
    nf4_lora_rows_hip,
    nf4_rows_hip,
    packed_experts_cuda,
)
from unsloth.out_of_memory import NoRoomForKernel

FULL = 2  # CUDA_ERROR_OUT_OF_MEMORY and hipErrorOutOfMemory


@pytest.fixture
def card(monkeypatch):
    """A card whose driver answers each kernel load with the next of `codes`."""
    card = types.SimpleNamespace(codes = [], emptied = [], builds = [], now = 100.0, recording = False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: card.emptied.append(1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: card.recording)
    monkeypatch.setattr(out_of_memory, "_LOADS", {"failed": 0, "again": 0.0})
    monkeypatch.setattr(out_of_memory.time, "monotonic", lambda: card.now)
    return card


@pytest.fixture(params = ["load", "lookup"])
def stage(request):
    """Where a full card shows: drivers that load lazily ask for the memory when the kernel is looked up."""
    return request.param


@pytest.fixture(
    params = [(cuda_runtime, "cu", "CUDA"), (hip_runtime, "hip", "HIP")], ids = ["cuda", "hip"]
)
def driver(request, card, stage, monkeypatch):
    runtime, prefix, card.vendor = request.param
    card.loaded = 0

    def load(*args):
        code = card.codes.pop(0) if stage == "load" else 0
        card.loaded += code == 0
        return code

    def unload(*args):
        card.loaded -= 1

    library = types.SimpleNamespace(
        **{
            f"{prefix}ModuleLoadData": load,
            f"{prefix}ModuleGetFunction": lambda *args: (
                card.codes.pop(0) if stage == "lookup" else 0
            ),
            f"{prefix}ModuleUnload": unload,
        }
    )
    monkeypatch.setattr(runtime, "library", lambda name: library)
    monkeypatch.setattr(runtime, "_build", lambda *args: card.builds.append(1) or b"kernel")
    monkeypatch.setattr(runtime, "arch", lambda index: 75 if prefix == "cu" else "gfx1151")
    card.kernels = {}
    card.load = lambda: runtime.function(card.kernels, "key", 0, "name", "source", {})
    return card


def test_a_kernel_loads_again_once_pytorch_gave_its_unused_memory_back(driver):
    driver.codes[:] = [FULL, 0]
    assert driver.load() is driver.load() is driver.kernels["key"]
    assert len(driver.emptied) == 1 and driver.loaded == 1


def test_a_card_that_stays_full_is_asked_three_times(driver):
    driver.codes[:] = [FULL] * 6
    for failed in (1, 2):
        for _ in range(5):  # no new try, and no build, a moment later
            with pytest.raises(NoRoomForKernel):
                driver.load()
        assert len(driver.emptied) == len(driver.builds) == failed
        driver.now += 60
    with pytest.raises(RuntimeError, match = f"{driver.vendor} error 2 in") as raised:
        driver.load()
    assert (
        type(raised.value) is RuntimeError
    )  # the callers switch the kernel off, with their message
    assert len(driver.emptied) == 3 and not driver.codes and not driver.loaded


def test_a_kernel_works_again_once_memory_is_free(driver):
    driver.codes[:] = [FULL, FULL, 0]
    with pytest.raises(NoRoomForKernel):
        driver.load()
    driver.now += 60
    assert driver.load() is driver.kernels["key"]


def test_a_graph_recording_ends_instead_of_keeping_the_slower_way(driver):
    driver.recording = True
    driver.codes[:] = [FULL, 0]
    for _ in range(2):
        with pytest.raises(torch.cuda.OutOfMemoryError):
            driver.load()
    assert not driver.emptied  # memory freed while a graph records is unsafe
    driver.recording, driver.now = False, driver.now + 60
    assert driver.load() is driver.kernels["key"]


def test_other_errors_stay_what_they_are(driver):
    driver.codes[:] = [200]  # invalid image
    with pytest.raises(RuntimeError, match = "error 200") as raised:
        driver.load()
    assert type(raised.value) is RuntimeError and not driver.emptied


def _raises(error):
    def run(*args, **kwargs):
        raise error

    return run


X = torch.zeros(1, 1, 64, dtype = torch.float16)


@pytest.mark.parametrize(
    "module, inner, call, slower",
    [
        (nf4_experts_cuda, "_run", lambda m: m._guarded(True, X), False),
        (
            packed_experts_cuda,
            "_run",
            lambda m: m.grouped_rows(X[0], None, 12, (1, 64, 64), None, None, None),
            False,
        ),
        (
            gguf_lora_rows_hip,
            "gguf_lora_rows",
            lambda m: m._one_launch(X, None, 12, 64, 64, None, None, 0.0, None, None),
            None,
        ),
    ],
    ids = ["nf4-experts", "gguf-experts", "gguf-radeon"],
)
def test_a_call_without_room_takes_the_slower_way_and_keeps_the_kernel(
    monkeypatch, module, inner, call, slower
):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: X.device.index)
    monkeypatch.setattr(torch.cuda, "device", lambda index: torch.no_grad())
    monkeypatch.setattr(module, inner, _raises(NoRoomForKernel("full")))
    monkeypatch.setattr(module, "_FAILED", type(module._FAILED)())
    assert call(module) is slower and not module._FAILED
    monkeypatch.setattr(module, inner, _raises(RuntimeError("CUDA error 2 in a kernel load")))
    assert call(module) is slower and len(module._FAILED) == 1
