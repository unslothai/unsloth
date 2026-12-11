# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""MoE autotuning puts the CUDA stack limit back after its benchmarks.

A benchmarked grouped GEMM tile that spills past the 1 KiB default stack (fwd 128x256x64 at 4 warps: 7 KiB per
thread on an A100) makes the driver grow cudaLimitStackSize, and the driver keeps that stack reserved for every
resident thread until the process exits (1.4 GiB on an A100), outside torch's allocator. CPU only: the driver is a
fake that records cuCtxGetLimit / cuCtxSetLimit."""

import contextlib
import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

MOE_DIR = ROOT / "unsloth" / "kernels" / "moe"


@pytest.fixture
def ac(monkeypatch, tmp_path):
    for name, path in (
        ("unsloth", ROOT / "unsloth"),
        ("unsloth.kernels", ROOT / "unsloth" / "kernels"),
        ("unsloth.kernels.moe", MOE_DIR),
    ):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("UNSLOTH_MOE_RESTORE_CUDA_STACK", raising = False)
    module = importlib.import_module("unsloth.kernels.moe.autotune_cache")
    yield module
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            sys.modules.pop(name, None)


class FakeDriver:
    def __init__(self, limit = 1024):
        self.limit = limit
        self.sets = []

    def cuCtxGetLimit(self, ref, which):
        assert which == 0  # CU_LIMIT_STACK_SIZE
        ref._obj.value = self.limit
        return 0

    def cuCtxSetLimit(self, which, value):
        assert which == 0
        self.limit = value.value
        self.sets.append(value.value)
        return 0


@pytest.fixture
def driver(ac, monkeypatch):
    fake = FakeDriver()
    monkeypatch.setattr(ac, "_cuda_driver", lambda: fake)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    return fake


def _spilling_tuner(fake, grown = 7728):
    def run(*args, **kwargs):
        fake.limit = (
            grown  # what the driver does when it launches a tile with a 7.5 KiB stack frame
        )
        return ("fwd", "dX", "dW")

    return run


@pytest.mark.parametrize("device", [None, "cuda:0"])
def test_tuning_restores_grown_stack_limit(ac, driver, monkeypatch, device):
    monkeypatch.setattr(ac, "_run_moe_autotuning_on", _spilling_tuner(driver))
    configs = ac._run_moe_autotuning(128, 2048, 768, 8, torch.bfloat16, 8192, device = device)
    assert configs == ("fwd", "dX", "dW")
    assert driver.limit == 1024
    assert driver.sets == [1024]


def test_restores_to_the_entry_value_not_a_default(ac, driver, monkeypatch):
    driver.limit = 4096  # raised earlier by something else: tuning does not shrink below it
    monkeypatch.setattr(ac, "_run_moe_autotuning_on", _spilling_tuner(driver))
    ac._run_moe_autotuning(128, 2048, 768, 8, torch.bfloat16, 8192)
    assert driver.limit == 4096


def test_no_set_when_tuning_did_not_grow_the_limit(ac, driver, monkeypatch):
    monkeypatch.setattr(ac, "_run_moe_autotuning_on", lambda *a, **k: ("fwd", "dX", "dW"))
    ac._run_moe_autotuning(128, 2048, 768, 8, torch.bfloat16, 8192)
    assert driver.sets == []


def test_restores_when_tuning_raises(ac, driver, monkeypatch):
    def failing(*args, **kwargs):
        driver.limit = 7728
        raise RuntimeError("tuning failed")

    monkeypatch.setattr(ac, "_run_moe_autotuning_on", failing)
    with pytest.raises(RuntimeError):
        ac._run_moe_autotuning(128, 2048, 768, 8, torch.bfloat16, 8192)
    assert driver.limit == 1024


def test_never_resets_during_graph_capture(ac, driver, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(ac, "_run_moe_autotuning_on", _spilling_tuner(driver))
    ac._run_moe_autotuning(128, 2048, 768, 8, torch.bfloat16, 8192)
    assert driver.sets == []


def test_opt_out_and_rocm_skip_the_driver(ac, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_RESTORE_CUDA_STACK", "0")
    ac._CUDA_DRIVER.clear()
    assert ac._cuda_driver() is None
    monkeypatch.delenv("UNSLOTH_MOE_RESTORE_CUDA_STACK")
    monkeypatch.setattr(torch.version, "hip", "6.2", raising = False)
    ac._CUDA_DRIVER.clear()
    assert ac._cuda_driver() is None


def test_missing_driver_is_a_no_op(ac, monkeypatch):
    monkeypatch.setattr(ac, "_cuda_driver", lambda: None)
    monkeypatch.setattr(ac, "_run_moe_autotuning_on", lambda *a, **k: ("fwd", "dX", "dW"))
    assert ac._run_moe_autotuning(128, 2048, 768, 8, torch.bfloat16, 8192) == ("fwd", "dX", "dW")
