"""A spilled MoE on Windows CUDA pins (--load-mode none) whenever its host-side weights fit the
available RAM; the total-RAM share cap no longer keeps it memory-mapped."""

import types

import pytest

import core.inference.llama_cpp as lc
from core.inference.llama_cpp import LlamaCppBackend


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.delenv(lc._WIN_MOE_PIN_ENV, raising = False)
    fake_sys = types.SimpleNamespace(platform = "win32")
    monkeypatch.setattr(lc, "sys", fake_sys)
    monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: False))
    monkeypatch.setattr(
        LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda binary = None: False)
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


@pytest.mark.parametrize("rocm, vulkan", [(True, False), (False, True)])
def test_rocm_and_vulkan_keep_the_share_cap(backend, monkeypatch, rocm, vulkan):
    monkeypatch.setattr(LlamaCppBackend, "_host_torch_is_rocm", staticmethod(lambda: rocm))
    monkeypatch.setattr(
        LlamaCppBackend, "_is_vulkan_backend", staticmethod(lambda binary = None: vulkan)
    )
    assert not backend._win_moe_pin_ignores_share()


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


def test_a_small_host_keeps_four_gib_free(backend, monkeypatch):
    # 16 GB host: 15% is 2.4 GB, so the 4 GiB floor applies.
    assert _guarded(backend, monkeypatch, avail_mib = 12288, total_mib = 16384, need_mib = 7168)
    assert not _guarded(backend, monkeypatch, avail_mib = 12288, total_mib = 16384, need_mib = 9216)
