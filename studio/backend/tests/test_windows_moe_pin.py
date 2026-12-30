# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    calls = []

    def fit(**kw):
        calls.append(kw.get("avail_mib"))
        return None  # the growth does not fit the available RAM

    monkeypatch.setattr(backend, "_fit_derived_load_mode", fit, raising = False)
    monkeypatch.setattr(backend, "_host_memory_capacity_mib", lambda: 32768, raising = False)
    assert not backend._pinned_load_mode_keeps({"gpus": [(0, 8000)]}, 0, announce = False)
    assert calls == [None]


def _guarded(backend, monkeypatch, *, avail_mib, total_mib, need_mib):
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
    # The floor is 15% of 64 GB: 25 GB pins past the share cap, but 34 GB would break the floor.
    assert _guarded(backend, monkeypatch, avail_mib = 40960, total_mib = 65536, need_mib = 25600)
    assert not _guarded(backend, monkeypatch, avail_mib = 40960, total_mib = 65536, need_mib = 34816)


@pytest.mark.parametrize("total_mib", [15 * 1024 + 800, 16384])
def test_a_16_gb_host_keeps_the_share_cap(backend, monkeypatch, total_mib):
    # 7 GB fits available less the floor but is over 40% of 16 GB.
    assert not _guarded(backend, monkeypatch, avail_mib = 14336, total_mib = total_mib, need_mib = 7168)
    assert _guarded(backend, monkeypatch, avail_mib = 14336, total_mib = total_mib, need_mib = 6144)


def test_a_24_gb_host_keeps_six_gib_free(backend, monkeypatch):
    # 15% of 24 GB is 3.6 GB, so the 6 GiB floor applies.
    assert _guarded(backend, monkeypatch, avail_mib = 20480, total_mib = 24576, need_mib = 14336)
    assert not _guarded(backend, monkeypatch, avail_mib = 20480, total_mib = 24576, need_mib = 15360)


def test_a_pin_the_share_cap_refused_now_loads(monkeypatch):
    # 29.3 GB to pin is over the 40% share but under available less 15%.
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
    # The cap keeps 6 GiB free: 30 - 6 - 14 pinned - 1 server = 9 GiB of cache.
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


def _linux_build(
    monkeypatch,
    tmp_path,
    libs,
    *,
    torch_rocm = False,
    unified = (),
):
    monkeypatch.delenv("UNSLOTH_ROCM_MOE_PIN", raising = False)
    monkeypatch.delenv(lc._WIN_MOE_PIN_ENV, raising = False)
    monkeypatch.setattr(lc, "sys", types.SimpleNamespace(platform = "linux"))
    for name in libs:
        (tmp_path / name).write_bytes(b"")
    binary = str(tmp_path / "llama-server")
    monkeypatch.setattr(LlamaCppBackend, "_find_llama_server_binary", staticmethod(lambda: binary))
    monkeypatch.setattr(lc, "_llama_lib_dir", lambda b: tmp_path)
    monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: torch_rocm))
    monkeypatch.setattr(
        LlamaCppBackend, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set(unified))
    )


_ROCM = ["libggml-base.so", "libggml-cpu.so", "libggml-hip.so"]
_CUDA = ["libggml-base.so", "libggml-cpu.so", "libggml-cuda.so"]
_VULKAN = ["libggml-base.so", "libggml-cpu.so", "libggml-vulkan.so"]


@pytest.mark.parametrize(
    "libs, torch_rocm, pins",
    [
        (_ROCM, False, True),
        (_CUDA, False, False),
        (_CUDA, True, False),
        (_VULKAN, False, False),
        (_VULKAN, True, False),
        (["libggml-base.so", "libggml-cpu.so"], False, False),
        (["libggml-base.so", "libggml-cpu.so"], True, False),
        ([], False, True),
    ],
)
def test_linux_the_build_decides(monkeypatch, tmp_path, libs, torch_rocm, pins):
    _linux_build(monkeypatch, tmp_path, libs, torch_rocm = torch_rocm)
    import utils.llama_cpp_path_settings as path_settings

    monkeypatch.setattr(path_settings, "host_gpu_vendors", lambda *a, **k: {"amd"})
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 256
    assert b._rocm_moe_pin_ignores_share([(0, 30000)]) is pins
    assert b._moe_pin_ignores_share([(0, 30000)]) is pins
    assert not b._win_moe_pin_ignores_share()


def test_linux_rocm_dense_keeps_the_share_cap(monkeypatch, tmp_path):
    _linux_build(monkeypatch, tmp_path, _ROCM)
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 0
    assert not b._moe_pin_ignores_share([(0, 30000)])


def test_linux_rocm_apu_keeps_the_share_cap(monkeypatch, tmp_path):
    _linux_build(monkeypatch, tmp_path, _ROCM, unified = {0})
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 256
    assert not b._moe_pin_ignores_share([(0, 30000)])
    assert b._moe_pin_ignores_share([(1, 30000)])


def test_rocm_rule_needs_linux(monkeypatch, tmp_path):
    _linux_build(monkeypatch, tmp_path, _ROCM)
    monkeypatch.setattr(lc, "sys", types.SimpleNamespace(platform = "darwin"))
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 256
    assert not b._moe_pin_ignores_share([(0, 30000)])


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_rocm_switch_restores_the_share_cap(monkeypatch, tmp_path, value):
    _linux_build(monkeypatch, tmp_path, _ROCM)
    monkeypatch.setenv("UNSLOTH_ROCM_MOE_PIN", value)
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 256
    assert not b._moe_pin_ignores_share([(0, 30000)])


def _linux_guarded(
    monkeypatch,
    tmp_path,
    libs,
    *,
    n_experts,
    avail_mib,
    total_mib,
    need_mib,
    env = None,
):
    _linux_build(monkeypatch, tmp_path, libs)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_ROCM_MOE_PIN", env)
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = n_experts
    return _guarded(b, monkeypatch, avail_mib = avail_mib, total_mib = total_mib, need_mib = need_mib)


@pytest.mark.parametrize(
    "libs, n_experts, total_gib, avail_gib, need_gib, pins",
    [
        (_ROCM, 256, 32, 28, 18, True),
        (_ROCM, 256, 32, 28, 19, False),
        (_ROCM, 256, 32, 20, 18, False),
        (_ROCM, 256, 32, 28, 12, True),
        (_ROCM, 256, 64, 60, 46, True),
        (_ROCM, 256, 64, 60, 47, False),
        (_ROCM, 256, 16, 15, 9, False),
        (_ROCM, 0, 32, 28, 18, False),
        (_CUDA, 256, 32, 28, 18, False),
        (_CUDA, 0, 32, 28, 18, False),
        (_VULKAN, 256, 32, 28, 18, False),
        (_VULKAN, 0, 32, 28, 18, False),
    ],
)
def test_linux_load_mode_matrix(
    monkeypatch, tmp_path, libs, n_experts, total_gib, avail_gib, need_gib, pins
):
    got = _linux_guarded(
        monkeypatch,
        tmp_path,
        libs,
        n_experts = n_experts,
        avail_mib = avail_gib * 1024,
        total_mib = total_gib * 1024,
        need_mib = need_gib * 1024,
    )
    assert got is pins


def test_rocm_switch_keeps_mmap_for_the_spill(monkeypatch, tmp_path):
    kw = dict(n_experts = 256, avail_mib = 28 * 1024, total_mib = 32 * 1024, need_mib = 18 * 1024)
    assert _linux_guarded(monkeypatch, tmp_path, _ROCM, **kw)
    assert not _linux_guarded(monkeypatch, tmp_path, _ROCM, env = "0", **kw)


def test_rocm_prompt_cache_keeps_the_free_floor(monkeypatch, tmp_path):
    _linux_build(monkeypatch, tmp_path, _ROCM)
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 256
    got = _cache_cap(
        b, monkeypatch, avail_mib = 30720, total_mib = 32768, host_mib = 14336, planned_mib = 13312
    )
    assert (
        got == 30720 - 6144 - lc._ROCM_MOE_PIN_LOAD_MARGIN_MIB - 14336 - lc._LLAMA_SERVER_HOST_MIB
    )
    monkeypatch.setenv("UNSLOTH_ROCM_MOE_PIN", "0")
    got = _cache_cap(
        b, monkeypatch, avail_mib = 30720, total_mib = 32768, host_mib = 14336, planned_mib = 13312
    )
    assert got == 13312


def test_rocm_prices_the_implicit_default_prompt_cache(monkeypatch, tmp_path):
    _linux_build(monkeypatch, tmp_path, _ROCM)
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 256
    keep_free = int(65536 * lc._WIN_MOE_PIN_FREE_FRAC) + lc._ROCM_MOE_PIN_LOAD_MARGIN_MIB
    got = _cache_cap(
        b, monkeypatch, avail_mib = 61440, total_mib = 65536, host_mib = 45056, planned_mib = None
    )
    assert got == 61440 - keep_free - 45056 - lc._LLAMA_SERVER_HOST_MIB
    got = _cache_cap(
        b, monkeypatch, avail_mib = 61440, total_mib = 65536, host_mib = 20480, planned_mib = None
    )
    assert got is None


def test_windows_prices_the_implicit_default_prompt_cache(backend, monkeypatch):
    keep_free = max(lc._WIN_MOE_PIN_FREE_MIB, int(65536 * lc._WIN_MOE_PIN_FREE_FRAC))
    got = _cache_cap(
        backend, monkeypatch, avail_mib = 61440, total_mib = 65536, host_mib = 45056, planned_mib = None
    )
    assert got == 61440 - keep_free - 45056 - lc._LLAMA_SERVER_HOST_MIB
    got = _cache_cap(
        backend, monkeypatch, avail_mib = 61440, total_mib = 65536, host_mib = 32768, planned_mib = None
    )
    assert got is None


def test_the_default_prompt_cache_is_untouched_where_the_rule_does_not_apply(backend, monkeypatch):
    backend._n_experts = 0
    got = _cache_cap(
        backend, monkeypatch, avail_mib = 61440, total_mib = 65536, host_mib = 45056, planned_mib = None
    )
    assert got is None


def test_the_rocm_load_margin_is_measured_not_zero():
    assert lc._ROCM_MOE_PIN_LOAD_MARGIN_MIB == 4 * 1024


def _past_share_flag(monkeypatch, tmp_path, libs, platform, *, need_gib):
    _linux_build(monkeypatch, tmp_path, libs)
    if platform == "win32":
        monkeypatch.setattr(lc, "sys", types.SimpleNamespace(platform = "win32"))
        monkeypatch.setattr(
            LlamaCppBackend, "_sysmem_fallback_risk", staticmethod(lambda binary = None: True)
        )
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 256
    b._rocm_pin_past_share = False
    kept = _guarded(
        b, monkeypatch, avail_mib = 28 * 1024, total_mib = 32 * 1024, need_mib = need_gib * 1024
    )
    return kept, b._rocm_pin_past_share


def test_a_rocm_pin_past_the_share_is_flagged_for_the_cache_check(monkeypatch, tmp_path):
    assert _past_share_flag(monkeypatch, tmp_path, _ROCM, "linux", need_gib = 18) == (True, True)


def test_a_rocm_pin_under_the_share_is_not_flagged(monkeypatch, tmp_path):
    assert _past_share_flag(monkeypatch, tmp_path, _ROCM, "linux", need_gib = 12) == (True, False)


def test_the_windows_rule_is_never_flagged(monkeypatch, tmp_path):
    assert _past_share_flag(
        monkeypatch, tmp_path, ["ggml-base.dll", "ggml-cuda.dll"], "win32", need_gib = 18
    ) == (True, False)


_WIN_ROCM = ["ggml-base.dll", "ggml-cpu.dll", "ggml-hip.dll"]
_WIN_CUDA = ["ggml-base.dll", "ggml-cpu.dll", "ggml-cuda.dll"]
_WIN_VULKAN = ["ggml-base.dll", "ggml-cpu.dll", "ggml-vulkan.dll"]


def _windows_build(
    monkeypatch,
    tmp_path,
    libs,
    *,
    torch_rocm = False,
    unified = (),
):
    _linux_build(monkeypatch, tmp_path, libs, torch_rocm = torch_rocm, unified = unified)
    monkeypatch.setattr(lc, "sys", types.SimpleNamespace(platform = "win32"))
    monkeypatch.setattr(LlamaCppBackend, "_binary_revision", staticmethod(lambda b: None))
    monkeypatch.setattr(LlamaCppBackend, "_SYSMEM_FALLBACK_RISK", {})


@pytest.mark.parametrize(
    "libs, torch_rocm, rocm_pins, cuda_pins",
    [
        (_WIN_ROCM, False, True, False),
        (_WIN_CUDA, False, False, True),
        (_WIN_CUDA, True, False, True),
        (_WIN_VULKAN, False, False, False),
        (_WIN_VULKAN, True, False, False),
        (["ggml-base.dll", "ggml-cpu.dll"], False, False, False),
        (["ggml-base.dll", "ggml-cpu.dll"], True, False, False),
        ([], False, True, False),
    ],
)
def test_windows_rocm_the_build_decides(
    monkeypatch, tmp_path, libs, torch_rocm, rocm_pins, cuda_pins
):
    _windows_build(monkeypatch, tmp_path, libs, torch_rocm = torch_rocm)
    import utils.llama_cpp_path_settings as path_settings

    monkeypatch.setattr(path_settings, "host_gpu_vendors", lambda *a, **k: {"amd"})
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 512
    assert b._rocm_moe_pin_ignores_share([(0, 16304)]) is rocm_pins
    assert b._win_moe_pin_ignores_share() is cuda_pins
    assert b._moe_pin_ignores_share([(0, 16304)]) is (rocm_pins or cuda_pins)


def test_windows_rocm_apu_dense_and_switch_keep_the_share_cap(monkeypatch, tmp_path):
    _windows_build(monkeypatch, tmp_path, _WIN_ROCM, unified = {0})
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 512
    assert not b._moe_pin_ignores_share([(0, 16304)])
    assert b._moe_pin_ignores_share([(1, 16304)])
    b._n_experts = 0
    assert not b._moe_pin_ignores_share([(1, 16384)])
    b._n_experts = 512
    monkeypatch.setenv("UNSLOTH_ROCM_MOE_PIN", "0")
    assert not b._moe_pin_ignores_share([(1, 16304)])


@pytest.mark.parametrize(
    "total_mib, avail_mib, need_mib, env, expected_pin, expected_past_share",
    [
        # #24172: the 21 GiB host side is over the 40% share (19.16 GiB).
        (49049, 40960, 21504, None, True, True),
        (49049, 40960, 14336, None, True, False),
        # #28293: leaves 10 GiB (>= 15% floor), so Windows ROCm pins without the Linux-only 4 GiB margin.
        (49049, 40960, 30720, None, True, True),
        # Leaves less than 15% free, so the 40% share cap applies and refuses.
        (49049, 40960, 34816, None, False, False),
        (49049, 40960, 21504, "off", False, False),
    ],
)
def test_windows_rocm_48gb_load_mode_and_cache_cap(
    monkeypatch, tmp_path, total_mib, avail_mib, need_mib, env, expected_pin, expected_past_share
):
    _windows_build(monkeypatch, tmp_path, _WIN_ROCM)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_ROCM_MOE_PIN", env)
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 512
    b._rocm_pin_past_share = False
    kept = _guarded(b, monkeypatch, avail_mib = avail_mib, total_mib = total_mib, need_mib = need_mib)
    assert kept is expected_pin
    assert b._rocm_pin_past_share is expected_past_share
    keep_free = max(lc._WIN_MOE_PIN_FREE_MIB, int(total_mib * lc._WIN_MOE_PIN_FREE_FRAC))
    # At 40 GiB free, 40960 - 7357 - 21504 - 1024 = 11075 > 8192 default, so no cap is needed.
    assert (
        _cache_cap(
            b,
            monkeypatch,
            avail_mib = avail_mib,
            total_mib = total_mib,
            host_mib = 21504,
            planned_mib = None,
        )
        is None
    )
    got_cap = _cache_cap(
        b, monkeypatch, avail_mib = 35840, total_mib = total_mib, host_mib = 21504, planned_mib = None
    )
    expected_cap = None if env == "off" else 35840 - keep_free - 21504 - lc._LLAMA_SERVER_HOST_MIB
    assert got_cap == expected_cap


@pytest.mark.parametrize("platform, expected_pin", [("win32", True), ("linux", False)])
def test_rocm_load_margin_is_linux_only_at_48gb_35gb_free(
    monkeypatch, tmp_path, platform, expected_pin
):
    # #28293: with 35 GiB free on a 48 GiB host and 27.5 GiB needed, 7.5 GiB stays free:
    # above the 15% floor (7.2 GiB) but below 15% + 4 GiB (11.2 GiB).
    total_mib, avail_mib, need_mib = 49049, 35840, 28160
    if platform == "win32":
        _windows_build(monkeypatch, tmp_path, _WIN_ROCM)
    else:
        _linux_build(monkeypatch, tmp_path, _ROCM)
    b = LlamaCppBackend.__new__(LlamaCppBackend)
    b._n_experts = 512
    b._rocm_pin_past_share = False
    kept = _guarded(b, monkeypatch, avail_mib = avail_mib, total_mib = total_mib, need_mib = need_mib)
    assert kept is expected_pin
    keep_free = max(lc._WIN_MOE_PIN_FREE_MIB, int(total_mib * lc._WIN_MOE_PIN_FREE_FRAC))
    if platform == "linux":
        keep_free += lc._ROCM_MOE_PIN_LOAD_MARGIN_MIB
    # Host side past both the 40% Windows and 50% Linux share caps isolates the free-RAM margin.
    got_cap = _cache_cap(
        b, monkeypatch, avail_mib = 39936, total_mib = total_mib, host_mib = 25600, planned_mib = None
    )
    assert got_cap == 39936 - keep_free - 25600 - lc._LLAMA_SERVER_HOST_MIB
