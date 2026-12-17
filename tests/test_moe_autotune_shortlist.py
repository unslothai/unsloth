# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")
pytest.importorskip("pandas")

KINDS = ("fwd", "dX", "dW")


@pytest.fixture
def at(monkeypatch):
    for name, path in (
        ("unsloth", ROOT / "unsloth"),
        ("unsloth.kernels", ROOT / "unsloth" / "kernels"),
        ("unsloth.kernels.moe", ROOT / "unsloth" / "kernels" / "moe"),
        ("unsloth.kernels.moe.grouped_gemm", ROOT / "unsloth" / "kernels" / "moe" / "grouped_gemm"),
    ):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(path)]
        monkeypatch.setitem(sys.modules, name, pkg)
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe.grouped_gemm."):
            monkeypatch.delitem(sys.modules, name)
    interface = types.ModuleType("unsloth.kernels.moe.grouped_gemm.interface")
    interface.supports_tma = lambda: False
    monkeypatch.setitem(sys.modules, interface.__name__, interface)
    module = importlib.import_module("unsloth.kernels.moe.grouped_gemm.kernels.autotuning")
    tuning = importlib.import_module("unsloth.kernels.moe.grouped_gemm.kernels.tuning")
    props = tuning.DeviceProperties(NUM_SM = 40, NUM_REGS = 65536, SIZE_SMEM = 65536, WARP_SIZE = 32)
    monkeypatch.setattr(tuning, "get_device_properties", lambda: props)
    monkeypatch.delenv("UNSLOTH_MOE_AUTOTUNE_FULL", raising = False)
    module._DEVICE_ARCHS.clear()
    yield module
    for name in list(sys.modules):
        if name.startswith("unsloth.kernels.moe.grouped_gemm."):
            sys.modules.pop(name, None)


def _device(
    monkeypatch,
    arch,
    hip = "7.13.0",
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **k: types.SimpleNamespace(gcnArchName = arch, name = "test"),
    )


def _grid(at, kind):
    return {
        "fwd": at.get_forward_configs,
        "dX": at.get_dX_kernel_configs,
        "dW": at.get_dW_kernel_configs,
    }[kind]()


def _kwargs(
    kind,
    num_tokens = 4096 * 8,
    num_experts = 128,
    dtype = torch.bfloat16,
):
    t = torch.empty(1, dtype = dtype)
    kw = {
        "NUM_TOKENS": num_tokens,
        "NUM_EXPERTS": num_experts,
        "PERMUTE_X": True,
        "PERMUTE_Y": False,
    }
    kw.update({"fwd": {"x_ptr": t}, "dX": {"w_ptr": t}, "dW": {"x_ptr": t}}[kind])
    return kw


def _prune(at, kind, configs, **kw):
    fn = {
        "fwd": at.prune_kernel_configs_fwd,
        "dX": at.prune_dX_configs,
        "dW": at.prune_kernel_configs_backward_dW,
    }[kind]
    return fn(configs, None, **_kwargs(kind, **kw))


def _full(at, kind, configs, **kw):
    fn = {
        "fwd": at._prune_kernel_configs_fwd,
        "dX": at._prune_dX_configs,
        "dW": at._prune_kernel_configs_backward_dW,
    }[kind]
    return fn(configs, None, **_kwargs(kind, **kw))


def _tuples(configs):
    return [
        (
            c.kwargs["BLOCK_SIZE_M"],
            c.kwargs["BLOCK_SIZE_N"],
            c.kwargs["BLOCK_SIZE_K"],
            c.num_warps,
            c.num_stages,
        )
        for c in configs
    ]


@pytest.mark.parametrize("kind", KINDS)
def test_shortlist_entries_are_grid_configs(at, kind):
    for arch, table in at._ROCM_AUTOTUNE_SHORTLISTS.items():
        grid = set(_tuples(_grid(at, kind)))
        missing = [t for t in table[kind] if t not in grid]
        assert not missing, (arch, kind, missing)
        assert len(set(table[kind])) == len(table[kind])


def test_gfx1151_dw_shortlist_is_four_warps(at):
    assert {t[3] for t in at._ROCM_AUTOTUNE_SHORTLISTS["gfx1151"]["dW"]} == {4}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("arch", ["gfx1151", "gfx1151:xnack-"])
def test_gfx1151_benches_only_the_shortlist(at, monkeypatch, kind, arch):
    _device(monkeypatch, arch)
    full = _full(at, kind, _grid(at, kind))
    short = _prune(at, kind, _grid(at, kind))
    wanted = set(at._ROCM_AUTOTUNE_SHORTLISTS["gfx1151"][kind])
    assert short and set(_tuples(short)) <= wanted
    assert len(short) < len(full)
    assert set(_tuples(short)) <= set(_tuples(full))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("env", ["1", "true", "ON"])
def test_full_autotune_env_keeps_grid(at, monkeypatch, kind, env):
    _device(monkeypatch, "gfx1151")
    monkeypatch.setenv("UNSLOTH_MOE_AUTOTUNE_FULL", env)
    assert _tuples(_prune(at, kind, _grid(at, kind))) == _tuples(_full(at, kind, _grid(at, kind)))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "arch,hip", [("gfx942", "7.13.0"), ("gfx90a", "6.4"), ("gfx1100", "7.13.0"), (None, None)]
)
def test_other_devices_keep_grid(at, monkeypatch, kind, arch, hip):
    _device(monkeypatch, arch, hip)
    assert at.autotune_shortlist(kind) is None
    assert _tuples(_prune(at, kind, _grid(at, kind))) == _tuples(_full(at, kind, _grid(at, kind)))


def test_no_cuda_keeps_grid(at, monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.13.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert at._current_device_arch() is None
    assert at.autotune_shortlist("fwd") is None


@pytest.mark.parametrize("kind", KINDS)
def test_empty_shortlist_falls_back_to_grid(at, monkeypatch, kind):
    _device(monkeypatch, "gfx1151")
    grid = [
        c
        for c in _grid(at, kind)
        if _tuples([c])[0] not in set(at._ROCM_AUTOTUNE_SHORTLISTS["gfx1151"][kind])
    ]
    assert grid
    assert _tuples(_prune(at, kind, list(grid))) == _tuples(_full(at, kind, list(grid)))


@pytest.mark.parametrize("kind", KINDS)
def test_shortlist_pruned_to_nothing_falls_back(at, monkeypatch, kind):
    _device(monkeypatch, "gfx1151")
    # Overflows shared memory, so the shortlist prunes to nothing and the full grid is benched.
    big = (128, 256, 256, 8, 5)
    monkeypatch.setitem(at._ROCM_AUTOTUNE_SHORTLISTS, "gfx1151", {kind: (big,)})
    grid = _grid(at, kind)
    assert big in _tuples(grid)
    assert big not in _tuples(_full(at, kind, _grid(at, kind)))
    got = _prune(at, kind, _grid(at, kind))
    assert got and _tuples(got) == _tuples(_full(at, kind, _grid(at, kind)))


def test_arch_lookup_is_cached(at, monkeypatch):
    calls = []

    def props(*a, **k):
        calls.append(a)
        return types.SimpleNamespace(gcnArchName = "gfx1151:sramecc-:xnack-")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.version, "hip", "7.13.0")
    monkeypatch.setattr(torch.cuda, "get_device_properties", props)
    assert at._current_device_arch() == "gfx1151"
    assert at._current_device_arch() == "gfx1151"
    assert len(calls) == 1


def _m_sizes(at, kind, num_tokens, top_k, num_experts):
    kw = _kwargs(kind, num_tokens = num_tokens, num_experts = num_experts)
    kw["TOPK"] = top_k
    fn = {
        "fwd": at._prune_kernel_configs_fwd,
        "dX": at._prune_dX_configs,
        "dW": at._prune_kernel_configs_backward_dW,
    }
    return {c.kwargs["BLOCK_SIZE_M"] for c in fn[kind](_grid(at, kind), None, **kw)}


@pytest.mark.parametrize("kind", KINDS)
def test_row_tile_pruning_counts_top_k(at, kind):
    # 1024 tokens, 128 experts: top-8 gives 64 rows/expert (keeps the 128 tile), top-1 gives 8 (prunes it).
    assert _m_sizes(at, kind, 1024, 8, 128) == {64, 128}
    assert _m_sizes(at, kind, 1024, 1, 128) == {64}
    assert _m_sizes(at, kind, 16, 1, 128) == {64}


@pytest.mark.parametrize("kind", KINDS)
def test_row_tile_pruning_without_top_k(at, kind):
    kw = _kwargs(kind, num_tokens = 1024, num_experts = 128)
    fn = {
        "fwd": at._prune_kernel_configs_fwd,
        "dX": at._prune_dX_configs,
        "dW": at._prune_kernel_configs_backward_dW,
    }
    assert {c.kwargs["BLOCK_SIZE_M"] for c in fn[kind](_grid(at, kind), None, **kw)} == {64}


def _dims_kwargs(
    kind,
    n,
    k,
    dtype = torch.bfloat16,
):
    kw = _kwargs(kind, num_tokens = 4096, num_experts = 128)
    kw.update({"TOPK": 1, "N": n, "K": k})
    if kind == "dX":
        kw["dY_ptr"] = torch.empty(1, dtype = dtype)
    return kw


@pytest.mark.parametrize("kind", KINDS)
def test_shortlist_keeps_only_tiles_dividing_dims(at, monkeypatch, kind):
    _device(monkeypatch, "gfx1151")
    kw = _dims_kwargs(kind, 2880, 2880)
    fn = {
        "fwd": at.prune_kernel_configs_fwd,
        "dX": at.prune_dX_configs,
        "dW": at.prune_kernel_configs_backward_dW,
    }[kind]
    got = _tuples(fn(_grid(at, kind), None, **kw))
    if kind == "dW":
        # dW masks N and K, so its 128-wide K tile still compiles at 2880.
        assert set(got) == set(at.autotune_shortlist("dW"))
    else:
        assert any(2880 % k == 0 and (kind == "fwd" or 2880 % n == 0) for _, n, k, _, _ in got)


def test_dx_shortlist_skipped_for_float32_grad(at, monkeypatch):
    _device(monkeypatch, "gfx1151")
    kw = _dims_kwargs("dX", 2048, 768, dtype = torch.float32)
    got = at.prune_dX_configs(_grid(at, "dX"), None, **kw)
    full = at._prune_dX_configs(_grid(at, "dX"), None, **kw)
    assert _tuples(got) == _tuples(full)
