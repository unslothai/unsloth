# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#24472: a Windows Strix Halo with 96 GB set aside for the GPU in the BIOS (128 GB, the OS sees
about 32 GB). Vulkan reads 114507 MiB total, 108782 MiB free; about 22 GB of RAM is available."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_dsv41_measured_auto_sizing as m  # noqa: E402

from core.inference import llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

VK_TOTAL = 114_507
VK_FREE = 108_782
VK_ROW = VK_FREE - 1024  # _apply_igpu_host_reserve_mib
OS_RAM = 32_804
HOST_AVAIL = 22_156
CARVE_OUT = 96 * 1024
# Registry DedicatedVideoMemory less WDDM dedicated + shared usage.
CARVE_OUT_FREE = CARVE_OUT - (VK_TOTAL - VK_FREE)
CTX = 155_904


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for k in ("UNSLOTH_UNIFIED_FIT_MARGIN_MIB", "UNSLOTH_UNIFIED_RAM_CAP"):
        monkeypatch.delenv(k, raising = False)
    monkeypatch.setattr(LlamaCppBackend, "_INTEGRATED_CUDA_IDS", {})
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    monkeypatch.setattr(LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: OS_RAM))
    monkeypatch.setattr(
        LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: HOST_AVAIL)
    )


def _carve_out(monkeypatch, free_mib):
    monkeypatch.setattr(
        LlamaCppBackend, "_windows_apu_carve_out_free_mib", staticmethod(lambda: free_mib)
    )


def _plan(tmp_path, monkeypatch):
    monkeypatch.setattr(
        LlamaCppBackend,
        "_unified_host_available_mib",
        lambda self, rocm_apu = False: HOST_AVAIL,
        raising = False,
    )
    monkeypatch.setattr(lc, "_kv_host_fallback_available", lambda _binary, env = None: True)
    box = dict(m.GFX1151, memory = [(0, VK_ROW, 0)], ram_gib = HOST_AVAIL / 1024)
    cmd, _backend = m._auto(tmp_path, n_ctx = CTX, **box)
    return cmd, [float(cmd[i + 1]) for i, t in enumerate(cmd) if t == "--fit-target"]


def test_admission_trusts_the_registry_carve_out(monkeypatch):
    _carve_out(monkeypatch, CARVE_OUT_FREE)
    # main credited free - total RAM + host RAM: the 96086 MiB of the report.
    assert LlamaCppBackend._igpu_backed_free_mib(VK_FREE, headroom_mib = 2048) == VK_FREE


def test_admission_without_a_carve_out_reading_keeps_the_ram_estimate(monkeypatch):
    _carve_out(monkeypatch, None)
    assert LlamaCppBackend._igpu_backed_free_mib(VK_FREE, headroom_mib = 2048) == (
        VK_FREE - OS_RAM + HOST_AVAIL - 2048
    )


def test_the_unseen_pool_never_exceeds_the_reading(monkeypatch):
    _carve_out(monkeypatch, CARVE_OUT_FREE)
    assert LlamaCppBackend._igpu_unseen_pool_mib(VK_ROW) == CARVE_OUT_FREE
    assert LlamaCppBackend._igpu_unseen_pool_mib(10_000) == 10_000
    monkeypatch.setattr(lc, "_is_wsl", lambda: True)
    assert LlamaCppBackend._igpu_unseen_pool_mib(VK_ROW) == 0


def test_vulkan_fit_target_is_the_margin_not_the_host_ram_gap(tmp_path, monkeypatch):
    _carve_out(monkeypatch, CARVE_OUT_FREE)
    cmd, targets = _plan(tmp_path, monkeypatch)
    assert len(targets) == 1, cmd
    margin = max(lc._unified_fit_margin_mib(p, env = {}) for p in (VK_ROW, VK_TOTAL))
    # The fitter may fill the carve-out: llama.cpp keeps only the unified margin free.
    assert targets[0] <= margin + 1, targets


def test_vulkan_fit_target_without_a_carve_out_reading_is_unchanged(tmp_path, monkeypatch):
    _carve_out(monkeypatch, None)
    _cmd, targets = _plan(tmp_path, monkeypatch)
    margin = lc._unified_fit_margin_mib(VK_ROW, env = {})
    assert max(targets) == pytest.approx(
        margin + VK_ROW - (HOST_AVAIL - 2560 + VK_ROW - OS_RAM), abs = 1
    )


def test_spawn_passes_one_fit_target_the_last(monkeypatch):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    # The integrity margin, then the paged-load headroom appended after it.
    cmd = ["llama-server", "-m", "x.gguf", "--fit-target", "89559", "-c", "155904"]
    cmd += ["--fit-target", "104919"]
    out = backend._device_fit_target_argv(cmd, {}, None)
    assert [t for t in out if t in ("--fit-target", "-fitt")] == ["--fit-target"]
    assert out[out.index("--fit-target") + 1] == "104919"
    assert out[:3] == cmd[:3] and "155904" in out


def test_spawn_dedupe_keeps_a_lone_pair_and_mixed_spellings(monkeypatch):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    one = ["llama-server", "--fit-target", "1024"]
    assert backend._device_fit_target_argv(one, {}, None) == one
    mixed = ["llama-server", "-fitt", "2048", "--fit", "on", "--fit-target", "3072"]
    assert backend._device_fit_target_argv(mixed, {}, None) == [
        "llama-server",
        "--fit",
        "on",
        "--fit-target",
        "3072",
    ]
