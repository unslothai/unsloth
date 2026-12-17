# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keep model in memory on Apple Silicon: DeepSeek-V4.1-Flash UD-IQ1_S (217 GB) on a 128 GB M5 Max
still launched --load-mode mmap+mlock after #24095. Metal has no GPU row, so neither the APU check
nor the host-RAM shortfall that #24095 keys on fires. macOS refused the lock this time (EAGAIN at the
wire cap), but a partial lock can still pin most of RAM. A load whose resident weights (the GGUF less
lazily read tables) exceed the Metal working set or the RAM available now loads pageable."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import test_metal_explicit_context_guard as g  # noqa: E402

import core.inference.llama_cpp as llama_cpp_module  # noqa: E402
import core.inference.llama_server_args as _lsa  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402

GIB = 1024**3
MIB = 1024**2
# M5 Max (0625 / 0632): recommendedMaxWorkingSetSize 115448.73 MB, 128 GB RAM.
WORKING_SET = 115_448_730_000


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for k in ("UNSLOTH_METAL_OVERSIZED_NO_MLOCK", _lsa.OVERSIZED_KEEP_MLOCK_ENV):
        monkeypatch.delenv(k, raising = False)


def _mac_keep_resident(
    tmp_path,
    monkeypatch,
    *,
    gguf_gib,
    lazy_gib = 0.0,
    avail_gib = 120,
):
    import utils.hardware.hardware as hardware
    import utils.model_memory_settings as mms

    monkeypatch.setattr(mms, "get_model_memory_settings", lambda: (True, False))
    monkeypatch.setattr(mms, "capture_model_memory_settings", lambda publish: (True, False))
    monkeypatch.setattr(llama_cpp_module, "_metal_capable_host", lambda: True)
    monkeypatch.setattr(hardware, "_metal_recommended_working_set_bytes", lambda **k: WORKING_SET)
    backend = LlamaCppBackend()
    backend.probe_server_capabilities = lambda *a, **k: {
        "supports_load_mode": True,
        "help_probe_ok": True,
        "flags": ["--load-mode", "--fit"],
    }
    backend._lazy_read_host_bytes = lambda *a, **k: int(lazy_gib * GIB)
    backend._weights_in_host_memory = lambda *a, **k: True
    got = g._launch(
        tmp_path,
        monkeypatch,
        n_ctx = 8192,
        backend = backend,
        weights_bytes = int(gguf_gib * GIB),
        budget_bytes = 110_100 * MIB,
    )
    backend._available_system_memory_mib = lambda *a, **k: int(avail_gib * 1024)
    return got["cmd"], backend


def _locked(cmd):
    return _lsa.resolve_effective_memory_state(cmd, {})[0]


def _launch(tmp_path, monkeypatch, **kw):
    # The harness pins host RAM to unknown; this check reads it, so set it before the load.
    real = g._launch

    def launch(*a, **k):
        b = k["backend"]
        b._available_system_memory_mib = lambda *x, **y: int(kw.get("avail_gib", 120) * 1024)
        return real(*a, **k)

    monkeypatch.setattr(g, "_launch", launch)
    return _mac_keep_resident(tmp_path, monkeypatch, **kw)


def test_mac_0632_an_oversized_model_loads_pageable(tmp_path, monkeypatch):
    # 217 GB less the 103 GB Engram table read lazily: 114 GB resident, past 110 GB of working set.
    cmd, backend = _launch(tmp_path, monkeypatch, gguf_gib = 217.0, lazy_gib = 103.0)
    assert not _locked(cmd), cmd
    assert "mmap+mlock" not in cmd
    assert llama_cpp_module._PAGEABLE_LOCK_DROPPED_NOTE.strip() in (backend.last_load_warning or "")


def test_a_model_that_fits_keeps_the_lock(tmp_path, monkeypatch):
    cmd, _backend = _launch(tmp_path, monkeypatch, gguf_gib = 20.0)
    assert _locked(cmd), cmd


@pytest.mark.parametrize(
    "gguf_gib, lazy_gib, avail_gib, want",
    [
        (217.0, 103.0, 120, True),  # 114 GiB resident, past the 115.4 GB (107.5 GiB) working set
        (60.0, 0.0, 40, True),  # fits the working set, not the RAM available
        (60.0, 0.0, 120, False),
        (217.0, 0.0, None, True),  # unreadable RAM: the working set alone decides
        # Mac 0666: 280.7 GB UD-IQ2_XXS less 125.89 GB of lazy tables, 155 GB resident
        (261.4, 117.2, 100, True),
        # Under the working set and under the RAM available, but inside its 2 GiB headroom
        (60.0, 0.0, 61, True),
        (60.0, 0.0, 63, False),
    ],
)
def test_the_oversized_check(monkeypatch, gguf_gib, lazy_gib, avail_gib, want):
    import utils.hardware.hardware as hardware

    monkeypatch.setattr(llama_cpp_module, "_metal_capable_host", lambda: True)
    monkeypatch.setattr(hardware, "_metal_recommended_working_set_bytes", lambda **k: WORKING_SET)
    backend = LlamaCppBackend()
    backend._get_gguf_size_bytes = lambda _p: int(gguf_gib * GIB)
    backend._lazy_read_host_bytes = lambda *a, **k: int(lazy_gib * GIB)
    backend._available_system_memory_mib = lambda: None if avail_gib is None else avail_gib * 1024
    got = backend._metal_load_oversized("/m.gguf", caps = {}, extra_args = [], env = {})
    assert got is want


def test_not_apple_silicon_is_left_to_the_other_checks(monkeypatch):
    monkeypatch.setattr(llama_cpp_module, "_metal_capable_host", lambda: False)
    backend = LlamaCppBackend()
    backend._get_gguf_size_bytes = lambda _p: 500 * GIB
    assert backend._metal_load_oversized("/m.gguf", caps = {}, extra_args = [], env = {}) is False


def test_kill_switch_keeps_the_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_METAL_OVERSIZED_NO_MLOCK", "0")
    cmd, _backend = _launch(tmp_path, monkeypatch, gguf_gib = 217.0, lazy_gib = 103.0)
    assert _locked(cmd), cmd


def test_mac_0666_iq2_xxs_loads_pageable(tmp_path, monkeypatch):
    # 280.7 GB UD-IQ2_XXS, 125.89 GB of lookup tables read lazily, 3 GiB RAM left: kept mmap+mlock
    # before, wiring 129.9 GB and cutting decode from 4.44 to 1.13 chunks/s.
    cmd, backend = _launch(tmp_path, monkeypatch, gguf_gib = 261.4, lazy_gib = 117.2, avail_gib = 3)
    assert not _locked(cmd), cmd
    assert "mmap+mlock" not in cmd
    assert llama_cpp_module._PAGEABLE_LOCK_DROPPED_NOTE.strip() in (backend.last_load_warning or "")
