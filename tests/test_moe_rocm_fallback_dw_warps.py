# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ROCm MoE fallback and UNSLOTH_MOE_DISABLE_AUTOTUNE dW configs run at 4 warps; ROCm is simulated."""

import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
pytest.importorskip("pandas")  # grouped_gemm kernels/tuning.py imports it

from torch_version_tag import drop_rocm_tag  # noqa: E402

BF16, F16, F32 = torch.bfloat16, torch.float16, torch.float32
SHAPES = [(512, 256), (2048, 768), (1024, 352), (2880, 2880)]


@pytest.fixture
def ac(monkeypatch):
    for name, path in (
        ("unsloth", ROOT / "unsloth"),
        ("unsloth.kernels", ROOT / "unsloth" / "kernels"),
        ("unsloth.kernels.moe", ROOT / "unsloth" / "kernels" / "moe"),
    ):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            monkeypatch.delitem(sys.modules, name)
    module = importlib.import_module("unsloth.kernels.moe.autotune_cache")
    yield module
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            sys.modules.pop(name, None)


class _Utils:
    def get_device_properties(self, index):
        return {"max_shared_mem": 65536}


def _rocm(ac, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (11, 5))
    monkeypatch.setattr(torch.version, "hip", "7.13.0")
    driver = types.SimpleNamespace(active = types.SimpleNamespace(utils = _Utils()))
    monkeypatch.setattr(ac.triton.runtime, "driver", driver)


def _pick(
    ac,
    which,
    n,
    k,
    act,
    weight = None,
):
    fn = ac._get_heuristic_configs if which == "heuristic" else ac._get_default_configs
    return fn(n_dim = n, k_dim = k, dtype = act, weight_dtype = weight)


def _gemms():
    for hidden, inter in SHAPES:
        yield 2 * inter, hidden
        yield hidden, inter


@pytest.mark.parametrize("which", ["heuristic", "default"])
@pytest.mark.parametrize("act", [BF16, F16, None])
def test_rocm_fallback_dw_runs_at_4_warps(ac, monkeypatch, which, act):
    # gfx1151 tunes the fitted dW tile to 4 warps; fwd / dX keep 8.
    _rocm(ac, monkeypatch)
    for n, k in _gemms():
        fwd, dx, dw = _pick(ac, which, n, k, act)
        assert (fwd.num_warps, dx.num_warps, dw.num_warps) == (8, 8, 4), (which, act, n, k)


@pytest.mark.parametrize("which", ["heuristic", "default"])
def test_rocm_fp32_fallback_dw_keeps_8_warps(ac, monkeypatch, which):
    # Only 16-bit dW was measured at 4 warps.
    _rocm(ac, monkeypatch)
    for n, k in _gemms():
        for weight in (None, BF16):
            assert _pick(ac, which, n, k, F32, weight)[2].num_warps == 8


def test_rocm_disable_autotune_and_tuning_failure_use_4_dw_warps(ac, monkeypatch):
    _rocm(ac, monkeypatch)
    monkeypatch.setattr(ac, "load_cached_config", lambda *a, **k: None)
    monkeypatch.setattr(ac, "save_cached_config", lambda *a, **k: None)

    def tune(*a, **k):
        raise RuntimeError("tuning failed")

    monkeypatch.setattr(ac, "_run_moe_autotuning", tune)
    for env in ("1", "0"):
        monkeypatch.setenv("UNSLOTH_MOE_DISABLE_AUTOTUNE", env)
        ac.clear_cache()
        configs = ac.get_or_autotune_moe_kernels(
            num_experts = 128, hidden_dim = 2048, intermediate_dim = 768, top_k = 8, dtype = BF16
        )
        assert [c.num_warps for c in configs] == [8, 8, 4], env


def test_rocm_tuned_and_cached_configs_keep_their_warps(ac, monkeypatch):
    # Only the fallbacks change: a tuned or cached dW config keeps the warps it was tuned with.
    _rocm(ac, monkeypatch)
    from unsloth.kernels.moe.grouped_gemm.kernels.tuning import (
        KernelConfigBackward_dW,
        KernelConfigBackward_dX,
        KernelConfigForward,
    )

    def tuned(cls):
        return cls(BLOCK_SIZE_M = 64, BLOCK_SIZE_N = 64, BLOCK_SIZE_K = 128, num_warps = 8, num_stages = 3)

    cached = {
        "config_fwd": tuned(KernelConfigForward).__dict__,
        "config_bwd_dx": tuned(KernelConfigBackward_dX).__dict__,
        "config_bwd_dw": tuned(KernelConfigBackward_dW).__dict__,
    }
    monkeypatch.setattr(ac, "load_cached_config", lambda *a, **k: dict(cached))
    monkeypatch.delenv("UNSLOTH_MOE_DISABLE_AUTOTUNE", raising = False)
    ac.clear_cache()
    configs = ac.get_or_autotune_moe_kernels(
        num_experts = 128, hidden_dim = 2048, intermediate_dim = 768, top_k = 8, dtype = BF16
    )
    assert [c.num_warps for c in configs] == [8, 8, 8]


@pytest.mark.parametrize(
    "capability,smem",
    [
        ((7, 5), 65536),
        ((8, 0), 166912),
        ((8, 9), 101376),
        ((9, 0), 232448),
        ((10, 0), 232448),
        ((12, 0), 101376),
    ],
)
def test_nvidia_fallback_warps_unchanged(ac, monkeypatch, capability, smem):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(torch.version, "hip", None)
    drop_rocm_tag(monkeypatch, torch)
    monkeypatch.setattr(ac, "_device_smem_per_block", lambda *a, **k: smem)
    for which in ("heuristic", "default"):
        for n, k in _gemms():
            for act in (BF16, F16, F32, None):
                assert [c.num_warps for c in _pick(ac, which, n, k, act)] == [8, 8, 8]


def test_no_gpu_fallback_warps_unchanged(ac, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "hip", "7.13.0")
    for which in ("heuristic", "default"):
        assert [c.num_warps for c in _pick(ac, which, 1536, 2048, BF16)] == [8, 8, 8]
