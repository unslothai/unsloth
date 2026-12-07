# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import os
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("pandas")

MOE_DIR = ROOT / "unsloth" / "kernels" / "moe"
GFX1151 = ("AMD Radeon 8060S", 11, 5, 20, "amdgpu-test")
QWEN3_GATE_UP = dict(num_experts = 128, hidden_dim = 2048, intermediate_dim = 768, top_k = 8)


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
    for var in ("UNSLOTH_MOE_DISABLE_AUTOTUNE", "UNSLOTH_MOE_AUTOTUNE_FULL"):
        monkeypatch.delenv(var, raising = False)
    module = importlib.import_module("unsloth.kernels.moe.autotune_cache")
    at = importlib.import_module("unsloth.kernels.moe.grouped_gemm.kernels.autotuning")
    module.clear_cache()
    at._DEVICE_ARCHS.clear()
    yield module, at
    module.clear_cache()
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe."):
            sys.modules.pop(name, None)


def _device(
    monkeypatch,
    ac,
    arch = "gfx1151:sramecc-:xnack-",
    hip = "7.13.0",
    version = None,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (11, 5))
    monkeypatch.setattr(torch.version, "hip", hip)
    if version is not None:
        monkeypatch.setattr(torch.version, "__version__", version)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: types.SimpleNamespace(gcnArchName = arch, name = "AMD Radeon 8060S"),
    )
    monkeypatch.setattr(ac, "_device_model", lambda *a, **k: GFX1151)
    monkeypatch.setattr(ac, "_device_smem_per_block", lambda *a, **k: 65536)


def _tiles(configs):
    return tuple(
        (c.BLOCK_SIZE_M, c.BLOCK_SIZE_N, c.BLOCK_SIZE_K, c.num_warps, c.num_stages) for c in configs
    )


def _no_tune(*a, **k):
    raise AssertionError("autotuning ran although pretuned configs exist")


def test_pretuned_entries_are_grid_and_shortlist_configs(ac):
    _, at = ac
    grids = {
        "fwd": at.get_forward_configs(),
        "dX": at.get_dX_kernel_configs(),
        "dW": at.get_dW_kernel_configs(),
    }
    for arch, table in at._ROCM_PRETUNED_CONFIGS.items():
        for shape, tiles in table.items():
            assert len(shape) == 3 and len(tiles) == 3
            for kind, tile in zip(("fwd", "dX", "dW"), tiles):
                assert tile in {at._config_tuple(c) for c in grids[kind]}, (arch, shape, kind)
                assert tile in at._ROCM_AUTOTUNE_SHORTLISTS[arch][kind], (arch, shape, kind)


def test_first_run_uses_pretuned_without_tuning(ac, monkeypatch):
    ac, at = ac
    _device(monkeypatch, ac)
    monkeypatch.setattr(ac, "_run_moe_autotuning", _no_tune)
    configs = ac.get_or_autotune_moe_kernels(dtype = torch.bfloat16, **QWEN3_GATE_UP)
    assert _tiles(configs) == at._ROCM_PRETUNED_CONFIGS["gfx1151"][(128, 2048, 768)]
    # Not written to disk: a later full tune is not shadowed by a shipped default.
    cache_dir = Path(os.environ["HOME"]) / ".cache" / "unsloth" / "moe_autotune"
    assert not list(cache_dir.glob("*.json"))


def test_pretuned_on_rocm_wheel_without_hip(ac, monkeypatch):
    ac, at = ac
    _device(monkeypatch, ac, hip = None, version = "2.11.0+rocm7.14.0")
    assert (
        at.pretuned_configs(128, 768, 1024, torch.bfloat16)
        == at._ROCM_PRETUNED_CONFIGS["gfx1151"][(128, 768, 1024)]
    )


def test_disk_entry_wins_over_pretuned(ac, monkeypatch):
    ac, at = ac
    _device(monkeypatch, ac)
    from unsloth.kernels.moe.grouped_gemm.kernels.tuning import (
        KernelConfigBackward_dW,
        KernelConfigBackward_dX,
        KernelConfigForward,
    )

    tuned = (
        KernelConfigForward(
            BLOCK_SIZE_M = 64, BLOCK_SIZE_N = 64, BLOCK_SIZE_K = 64, num_warps = 4, num_stages = 3
        ),
        KernelConfigBackward_dX(
            BLOCK_SIZE_M = 64, BLOCK_SIZE_N = 64, BLOCK_SIZE_K = 64, num_warps = 4, num_stages = 3
        ),
        KernelConfigBackward_dW(
            BLOCK_SIZE_M = 64, BLOCK_SIZE_N = 64, BLOCK_SIZE_K = 64, num_warps = 4, num_stages = 3
        ),
    )
    key = ac._get_cache_key(
        dtype = torch.bfloat16, device_capability = (11, 5), device_model = GFX1151, **QWEN3_GATE_UP
    )
    ac.save_cached_config(key, *tuned)
    monkeypatch.setattr(ac, "_run_moe_autotuning", _no_tune)
    configs = ac.get_or_autotune_moe_kernels(dtype = torch.bfloat16, **QWEN3_GATE_UP)
    assert _tiles(configs) == _tiles(tuned)


@pytest.mark.parametrize("how", ["env", "force"])
def test_full_tune_requests_skip_pretuned(ac, monkeypatch, how):
    ac, _ = ac
    _device(monkeypatch, ac)
    calls = []

    def tune(*a, **k):
        calls.append(a)
        return ac._get_heuristic_configs(n_dim = 1536, k_dim = 2048, dtype = torch.bfloat16)

    monkeypatch.setattr(ac, "_run_moe_autotuning", tune)
    if how == "env":
        monkeypatch.setenv("UNSLOTH_MOE_AUTOTUNE_FULL", "1")
        ac.get_or_autotune_moe_kernels(dtype = torch.bfloat16, **QWEN3_GATE_UP)
    else:
        ac.get_or_autotune_moe_kernels(dtype = torch.bfloat16, force_autotune = True, **QWEN3_GATE_UP)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "case",
    ["fp16", "fp32_weights", "unknown_shape", "gfx942", "cuda"],
)
def test_pretuned_declines(ac, monkeypatch, case):
    cache, at = ac
    if case == "gfx942":
        _device(monkeypatch, cache, arch = "gfx942:sramecc+:xnack-")
    elif case == "cuda":
        _device(monkeypatch, cache, hip = None, version = "2.11.0+cu130")
    else:
        _device(monkeypatch, cache)
    dtype, weight_dtype, shape = torch.bfloat16, None, (128, 2048, 768)
    if case == "fp16":
        dtype = torch.float16
    elif case == "fp32_weights":
        weight_dtype = torch.float32
    elif case == "unknown_shape":
        shape = (96, 2048, 768)
    assert at.pretuned_configs(*shape, dtype, weight_dtype) is None


def test_other_shapes_still_tune(ac, monkeypatch):
    ac, _ = ac
    _device(monkeypatch, ac)
    calls = []

    def tune(*a, **k):
        calls.append(a)
        return ac._get_heuristic_configs(n_dim = 1536, k_dim = 2048, dtype = torch.bfloat16)

    monkeypatch.setattr(ac, "_run_moe_autotuning", tune)
    ac.get_or_autotune_moe_kernels(
        dtype = torch.bfloat16, num_experts = 96, hidden_dim = 2048, intermediate_dim = 768, top_k = 8
    )
    assert len(calls) == 1


@pytest.mark.parametrize("version", ["3.8.0", "3.9.0+rocm7.14"])
def test_pretuned_tiles_fit_lds_on_newer_triton(ac, monkeypatch, version):
    # Triton 3.8+ compiles the 4-stage forward tiles to 73,728 B of LDS (gfx1151 has 65,536 B).
    ac, at = ac
    _device(monkeypatch, ac)
    monkeypatch.setattr(at.triton, "__version__", version)
    for shape in at._ROCM_PRETUNED_CONFIGS["gfx1151"]:
        configs = ac._pretuned_moe_configs(*shape, torch.bfloat16, torch.bfloat16, device = 0)
        assert configs is not None, shape
        for kind, config in zip(("fwd", "dX", "dW"), configs):
            assert ac._estimate_lds_rocm(kind, config, 2, 2) <= 65536, (shape, kind)
            assert config.num_stages <= 3, (shape, kind)


def test_pretuned_tiles_kept_on_measured_triton(ac, monkeypatch):
    ac, at = ac
    _device(monkeypatch, ac)
    monkeypatch.setattr(at.triton, "__version__", "3.6.0")
    configs = ac._pretuned_moe_configs(128, 768, 1024, torch.bfloat16, torch.bfloat16, device = 0)
    assert _tiles(configs) == at._ROCM_PRETUNED_CONFIGS["gfx1151"][(128, 768, 1024)]
