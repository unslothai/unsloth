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
