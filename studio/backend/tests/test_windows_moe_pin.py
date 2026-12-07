# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A spilled MoE on Windows CUDA pins past the RAM share cap while max(4 GiB, 15%) stays free."""

import types

import pytest

import core.inference.llama_cpp as lc
from core.inference.llama_cpp import LlamaCppBackend


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.delenv(lc._WIN_MOE_PIN_ENV, raising = False)
    fake_sys = types.SimpleNamespace(platform = "win32")
    monkeypatch.setattr(lc, "sys", fake_sys)
    monkeypatch.setattr(
        LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True)
    )
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 256
    return b


def test_a_windows_cuda_moe_ignores_the_share_cap(backend):
    assert backend._win_moe_pin_ignores_share()


def test_a_dense_model_keeps_the_share_cap(backend):
    backend._n_experts = 0
    assert not backend._win_moe_pin_ignores_share()


def test_linux_keeps_the_share_cap(backend, monkeypatch):
    monkeypatch.setattr(lc, "sys", types.SimpleNamespace(platform = "linux"))
    assert not backend._win_moe_pin_ignores_share()


def test_a_non_cuda_windows_build_keeps_the_share_cap(backend, monkeypatch):
    # HIP, Vulkan, SYCL and CPU builds have no ggml-cuda library beside llama-server.
    monkeypatch.setattr(
        LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(lambda binary = None: False)
    )
    assert not backend._win_moe_pin_ignores_share()


@pytest.mark.parametrize(
    "libs, pins",
    [
        (["ggml-base.dll", "ggml-cuda.dll"], True),
        (["ggml-base.dll", "ggml-hip.dll"], False),
        (["ggml-base.dll", "ggml-vulkan.dll"], False),
        (["ggml-base.dll", "ggml-sycl.dll"], False),
        (["ggml-base.dll", "ggml-cpu.dll"], False),
    ],
)
def test_the_build_libraries_decide(monkeypatch, tmp_path, libs, pins):
    monkeypatch.delenv(lc._WIN_MOE_PIN_ENV, raising = False)
    monkeypatch.setattr(lc, "sys", types.SimpleNamespace(platform = "win32"))
    for name in libs:
        (tmp_path / name).write_bytes(b"")
    binary = str(tmp_path / "llama-server.exe")
    monkeypatch.setattr(LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda: binary))
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: tmp_path)
    monkeypatch.setattr(LlamaCppBackend, "_binary_revision", staticmethod(lambda b: None))
    monkeypatch.setattr(LlamaCppBackend, "_SYSMEM_FALLBACK_RISK", {})
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 128
    assert b._win_moe_pin_ignores_share() is pins


def test_the_switch_restores_the_share_cap(backend, monkeypatch):
    monkeypatch.setenv(lc._WIN_MOE_PIN_ENV, "off")
    assert not backend._win_moe_pin_ignores_share()


def test_the_share_cap_is_skipped_only_after_the_availability_check(backend, monkeypatch):
    # The growth must still fit the available RAM: that check runs first and is untouched.
    calls = []

    def fit(**kw):
        calls.append(kw.get("avail_mib"))
        return None  # the growth does not fit the available RAM

    monkeypatch.setattr(backend, "_fit_derived_load_mode", fit, raising = False)
    monkeypatch.setattr(backend, "_host_memory_capacity_mib", lambda: 32768, raising = False)
    assert not backend._pinned_load_mode_keeps({"gpus": [(0, 8000)]}, 0, announce = False)
    assert calls == [None]


def _guarded(backend, monkeypatch, *, avail_mib, total_mib, need_mib):
    """The fit pins when the RAM it is granted (avail_mib less its headroom) holds need_mib."""

    def fit(**kw):
        granted = kw.get("avail_mib")
        granted = avail_mib if granted is None else granted
        return "none" if granted - lc._HOST_RAM_HEADROOM_MIB >= need_mib else None

    monkeypatch.setattr(backend, "_fit_derived_load_mode", fit, raising = False)
    monkeypatch.setattr(backend, "_host_memory_capacity_mib", lambda: total_mib, raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail_mib)
    )
    return backend._pinned_load_mode_keeps({"gpus": [(0, 8000)]}, 0, announce = False)


def test_the_pin_past_the_share_leaves_the_free_floor(backend, monkeypatch):
    # 64 GB host, 40 GB available: the floor is 15% of 64 GB (9.6 GB). 25 GB pins (past the 40% share),
    # 34 GB would leave under the floor and falls back to the share cap, which refuses it.
    assert _guarded(backend, monkeypatch, avail_mib = 40960, total_mib = 65536, need_mib = 25600)
    assert not _guarded(backend, monkeypatch, avail_mib = 40960, total_mib = 65536, need_mib = 34816)


@pytest.mark.parametrize("total_mib", [15 * 1024 + 800, 16384])
def test_a_16_gb_host_keeps_the_share_cap(backend, monkeypatch, total_mib):
    # 7 GB fits avail less the floor but is over 40% of 16 GB: the share cap still refuses it.
    assert not _guarded(backend, monkeypatch, avail_mib = 14336, total_mib = total_mib, need_mib = 7168)
    assert _guarded(backend, monkeypatch, avail_mib = 14336, total_mib = total_mib, need_mib = 6144)


def test_a_24_gb_host_keeps_six_gib_free(backend, monkeypatch):
    # 15% of 24 GB is 3.6 GB, so the 6 GiB floor applies: 20 GB available pins up to 14 GB.
    assert _guarded(backend, monkeypatch, avail_mib = 20480, total_mib = 24576, need_mib = 14336)
    assert not _guarded(backend, monkeypatch, avail_mib = 20480, total_mib = 24576, need_mib = 15360)


def test_a_pin_the_share_cap_refused_now_loads(monkeypatch):
    # 64 GB host, 40 GB available, 29.3 GB to pin: over the 40% share (25.6 GB), under avail less 15%.
    monkeypatch.delenv("UNSLOTH_WIN_MOE_PIN", raising = False)
    monkeypatch.setattr(lc, "sys", types.SimpleNamespace(platform = "win32"))
    monkeypatch.setattr(
        LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True)
    )
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 256
    assert _guarded(b, monkeypatch, avail_mib = 40960, total_mib = 65536, need_mib = 30000)
    monkeypatch.setenv("UNSLOTH_WIN_MOE_PIN", "off")
    assert not _guarded(b, monkeypatch, avail_mib = 40960, total_mib = 65536, need_mib = 30000)


def _cache_cap(backend, monkeypatch, *, avail_mib, total_mib, host_mib, planned_mib):
    """Cache sizing on a pinned load: host_mib pinned plus the cache and the server baseline."""

    def fit(**kw):
        granted = kw.get("avail_mib")
        granted = avail_mib if granted is None else granted
        need = kw.get("host_only_bytes", 0) // (1024 * 1024)
        return "none" if granted - lc._HOST_RAM_HEADROOM_MIB >= need else None

    monkeypatch.setattr(backend, "_fit_derived_load_mode", fit, raising = False)
    monkeypatch.setattr(backend, "_host_memory_capacity_mib", lambda: total_mib, raising = False)
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail_mib)
    )
    kwargs = {"gpus": [(0, 8000)], "host_only_bytes": host_mib * 1024 * 1024}
    return backend._win_moe_pin_cache_cap(kwargs, planned_mib, 0)


def test_a_grown_prompt_cache_keeps_the_free_floor(backend, monkeypatch):
    # 32 GiB host, 30 GiB available, 14 GiB pinned: a 13 GiB cache would leave 2 GiB free; the cap
    # keeps 6 GiB (30 - 6 - 14 - 1 server = 9 GiB of cache).
    got = _cache_cap(
        backend, monkeypatch, avail_mib = 30720, total_mib = 32768, host_mib = 14336, planned_mib = 13312
    )
    assert got == 30720 - 6144 - 14336 - lc._LLAMA_SERVER_HOST_MIB


def test_a_cache_that_keeps_the_floor_is_left_alone(backend, monkeypatch):
    got = _cache_cap(
        backend, monkeypatch, avail_mib = 30720, total_mib = 32768, host_mib = 8192, planned_mib = 9000
    )
    assert got == 9000


@pytest.mark.parametrize("total_mib", [16384, None])
def test_cache_sizing_is_untouched_where_the_rule_does_not_apply(backend, monkeypatch, total_mib):
    got = _cache_cap(
        backend, monkeypatch, avail_mib = 14336, total_mib = total_mib, host_mib = 8192, planned_mib = 5000
    )
    assert got == 5000


def test_cache_sizing_is_untouched_for_a_dense_model(backend, monkeypatch):
    backend._n_experts = 0
    got = _cache_cap(
        backend, monkeypatch, avail_mib = 30720, total_mib = 32768, host_mib = 14336, planned_mib = 13312
    )
    assert got == 13312
