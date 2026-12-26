# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""On a Windows RTX Spark, mlocking an oversized model drained RAM and crashed llama-server."""

from __future__ import annotations

import pytest

import core.inference.llama_cpp as llama_cpp_module
import core.inference.llama_server_args as _lsa
from core.inference.llama_cpp import LlamaCppBackend

from .test_llama_cpp_placement import _backend, _launch

GIB = 1024**3

# Readings from the Spark's Studio backend log.
_SPARK_DRIVER_FREE_MIB = 63_432
_SPARK_POOL_MIB = 112_350
_SPARK_AVAIL_MIB = 55 * 1024


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for key in (
        _lsa.OVERSIZED_KEEP_MLOCK_ENV,
        "UNSLOTH_HOST_OVERSIZED_NO_MLOCK",
        "UNSLOTH_ALLOW_HOST_OFFLOAD",
    ):
        monkeypatch.delenv(key, raising = False)


def _locked(cmd):
    return _lsa.resolve_effective_memory_state(cmd, {})[0]


def _windows_spark_launch(
    tmp_path,
    monkeypatch,
    *,
    gguf_gib,
    apu_guard = True,
    host_guard = True,
    driver_free_mib = _SPARK_DRIVER_FREE_MIB,
):
    import utils.model_memory_settings as mms

    monkeypatch.setattr(mms, "get_model_memory_settings", lambda: (True, False))
    monkeypatch.setattr(mms, "capture_model_memory_settings", lambda publish: (True, False))
    monkeypatch.setattr(llama_cpp_module.sys, "platform", "win32")
    monkeypatch.setattr(llama_cpp_module, "_metal_capable_host", lambda: False)
    monkeypatch.setattr(llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: 60 * 1024)
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, driver_free_mib, _SPARK_POOL_MIB)])
    backend.probe_server_capabilities = lambda *a, **k: {
        "supports_load_mode": True,
        "help_probe_ok": True,
        "flags": ["--load-mode", "--fit"],
    }
    backend._get_gguf_size_bytes = lambda _p, **_k: int(gguf_gib * GIB)
    backend._gguf_read_bytes = lambda _p, **_k: int(gguf_gib * GIB)
    if apu_guard:
        backend._apu_ram_shortfall_message = LlamaCppBackend._apu_ram_shortfall_message
    if host_guard:
        backend._launch_host_shortfall_message = (
            lambda *a, **k: LlamaCppBackend._launch_host_shortfall_message(backend, *a, **k)
        )
    backend._integrated_cuda_probe_is_free = lambda *a, **k: True
    backend._integrated_cuda_selection_is_all_shared = lambda *a, **k: True
    backend._available_system_memory_mib = lambda *a, **k: _SPARK_AVAIL_MIB
    backend._lazy_read_host_bytes = lambda *a, **k: 0
    backend._weights_in_host_memory = lambda *a, **k: True
    return _launch(backend, gguf, n_ctx = 8192)["cmd"], backend


@pytest.mark.parametrize("gguf_gib", [124.0, 217.0])
@pytest.mark.parametrize(
    "apu_guard, host_guard",
    [(True, True), (True, False), (False, True)],
    ids = ["both", "apu_only", "host_only"],
)
def test_windows_spark_oversized_load_launches_unlocked(
    tmp_path, monkeypatch, gguf_gib, apu_guard, host_guard
):
    cmd, backend = _windows_spark_launch(
        tmp_path, monkeypatch, gguf_gib = gguf_gib, apu_guard = apu_guard, host_guard = host_guard
    )
    assert not _locked(cmd), cmd
    assert "mmap+mlock" not in cmd and "--mlock" not in cmd, cmd
    assert cmd[len(cmd) - 1 - cmd[::-1].index("--load-mode") + 1] == "mmap", cmd
    assert llama_cpp_module._PAGEABLE_LOCK_DROPPED_NOTE.strip() in (backend.last_load_warning or "")


def test_windows_spark_zero_free_reading_still_unlocks(tmp_path, monkeypatch):
    cmd, _b = _windows_spark_launch(tmp_path, monkeypatch, gguf_gib = 124.0, driver_free_mib = 0)
    assert not _locked(cmd), cmd


def test_windows_spark_model_that_fits_keeps_the_lock(tmp_path, monkeypatch):
    cmd, _b = _windows_spark_launch(tmp_path, monkeypatch, gguf_gib = 20.0)
    assert _locked(cmd), cmd
    assert "mmap+mlock" in cmd, cmd


def test_windows_spark_kill_switch_keeps_the_lock(tmp_path, monkeypatch):
    monkeypatch.setenv(_lsa.OVERSIZED_KEEP_MLOCK_ENV, "1")
    cmd, _b = _windows_spark_launch(tmp_path, monkeypatch, gguf_gib = 124.0)
    assert _locked(cmd), cmd
