# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys

import pytest

import core.inference.llama_cpp as lc


def _row(
    name,
    total = 32624,
    free = 32000,
):
    return (f"{name} ({total} MiB, {free} MiB free)",)


@pytest.mark.parametrize(
    "name, arch",
    [
        ("AMD Radeon AI PRO R9700", "gfx1201"),
        ("AMD Radeon RX 9070 XT", "gfx1201"),
        ("AMD Radeon(TM) 8060S Graphics", "gfx1151"),
        ("AMD Radeon 8050S Graphics", "gfx1151"),
        ("AMD Radeon(TM) 8065S Graphics", "gfx1151"),
        ("AMD Radeon 8065S", "gfx1151"),
        ("AMD Radeon 8065SX", None),
        ("AMD Radeon 8045S", None),
        ("AMD Radeon(TM) 890M Graphics", None),
        ("AMD Radeon RX 7900 XTX", "gfx1100"),
        ("AMD Radeon RX 7600", "gfx1102"),
        ("AMD Radeon RX 6700 XT", "gfx1031"),
        ("AMD Radeon PRO W6800", "gfx1030"),
        ("AMD Radeon RX 7700S", None),
        ("AMD Radeon RX 9060 XT", "gfx1200"),
        ("AMD Radeon Graphics", None),
    ],
)
def test_listed_arch_by_name(name, arch):
    assert lc._hip_listed_arch([("ROCm0", *_row(name))]) == arch


def test_listed_arch_needs_one_rocm0():
    r9700 = ("ROCm0", *_row("AMD Radeon AI PRO R9700"))
    assert lc._hip_listed_arch(None) is None
    assert lc._hip_listed_arch([]) is None
    assert lc._hip_listed_arch([("ROCm1", r9700[1])]) is None
    assert lc._hip_listed_arch([r9700, ("ROCm1", *_row("AMD Radeon AI PRO R9700"))]) is None
    assert lc._hip_listed_arch([("ROCm0", "garbled")]) is None


@pytest.fixture
def chat_only(monkeypatch):
    import core.training.worker  # noqa: F401 - import before simulating a chat-only install

    backend = lc.LlamaCppBackend
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(lc, "_HIP_ORDINAL_MASK_ENV", ("TEST_HIP_MASK",))
    monkeypatch.delenv("TEST_HIP_MASK", raising = False)
    monkeypatch.setattr(lc, "_hip_inventory_cache", {})
    monkeypatch.setenv("UNSLOTH_LLAMA_HIP_LIST_DEVICES", "1")
    monkeypatch.setattr(backend, "_installed_ggml_backends", staticmethod(lambda b: {"hip"}))
    state = {
        "listed": [("ROCm0", *_row("AMD Radeon(TM) 8060S Graphics", 100575, 100418))],
        "spawns": 0,
    }

    def run(binary):
        state["spawns"] += 1
        return list(state["listed"])

    monkeypatch.setattr(backend, "_run_list_device_rows", staticmethod(run))
    return state


def test_load_reuses_the_inventory_listing(chat_only):
    with lc._load_probe_memo_scope():
        # The APU is dropped from the inventory, but its arch is kept for the launch env.
        assert lc.LlamaCppBackend.hip_device_inventory("server") == []
        assert lc._hip_listed_arch_for_load("server", {}) == "gfx1151"
        assert lc._hip_listed_arch_for_load("server", {}) == "gfx1151"
        assert chat_only["spawns"] == 1
        assert lc._hip_listed_arch_for_load("other", {}) is None
        assert chat_only["spawns"] == 1
    with lc._load_probe_memo_scope():
        assert lc._hip_listed_arch_for_load("server", {}) is None


@pytest.mark.parametrize("chip", ["8060S", "8065S"])
def test_listed_strix_halo_has_a_drafter_budget(chat_only, monkeypatch, chip):
    """Without a budget Auto drops the drafter model (Muse)."""
    chat_only["listed"] = [("ROCm0", *_row(f"AMD Radeon(TM) {chip} Graphics", 100575, 100418))]
    backend = lc.LlamaCppBackend()
    monkeypatch.setattr(backend, "_igpu_dedicated_memory_bytes", lambda **kw: 0)
    monkeypatch.setattr(backend, "_linux_apu_carve_out_free_mib", lambda: 0)
    monkeypatch.setattr(backend, "_available_system_memory_mib", lambda: 115836)
    with lc._load_probe_memo_scope():
        assert backend.hip_device_inventory("server") == []
        assert backend._listed_strix_halo_free_mib("server") == 115836


def test_switch_and_overrides(chat_only):
    with lc._load_probe_memo_scope():
        lc.LlamaCppBackend.hip_device_inventory("server")
        for env in (
            {"UNSLOTH_HIP_LISTED_ARCH": "0"},
            {"UNSLOTH_HIP_LISTED_ARCH": "off"},
            {"HSA_OVERRIDE_GFX_VERSION": "11.5.1"},
        ):
            assert lc._hip_listed_arch_for_load("server", env) is None
        assert lc._hip_listed_arch_for_load(None, {}) is None


def test_not_filled_by_display_mask_or_rocm_torch(chat_only, monkeypatch):
    with lc._load_probe_memo_scope():
        lc.LlamaCppBackend.hip_device_inventory("server", display = True)
        assert lc._hip_listed_arch_for_load("server", {}) is None
    monkeypatch.setattr(lc, "_HIP_ORDINAL_MASK_ENV", ("HIP_VISIBLE_DEVICES",))
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "GPU-0123abcd")
    with lc._load_probe_memo_scope():
        lc.LlamaCppBackend.hip_device_inventory("server")
        assert lc._hip_listed_arch_for_load("server", {}) is None
    monkeypatch.delenv("HIP_VISIBLE_DEVICES")
    monkeypatch.setitem(sys.modules, "torch", type(sys)("torch"))
    monkeypatch.setattr(lc.LlamaCppBackend, "_torch_is_rocm", staticmethod(lambda t: True))
    with lc._load_probe_memo_scope():
        lc.LlamaCppBackend.hip_device_inventory("server")
        assert lc._hip_listed_arch_for_load("server", {}) is None
