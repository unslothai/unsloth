# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keep model in memory page-locks the weights (--load-mode mmap+mlock). A load larger than the RAM
left cannot be locked: on a host with an unlimited RLIMIT_MEMLOCK (DGX Spark) mlock faults in and
pins every page until the OOM killer ends llama-server with -9. The oversized override drops the
lock and maps pageable instead; UNSLOTH_OVERSIZED_KEEP_MLOCK=1 keeps it."""

from __future__ import annotations

import pytest

import core.inference.llama_server_args as _lsa
from core.inference.llama_cpp import LlamaCppBackend
import core.inference.llama_cpp as llama_cpp_module

from .test_llama_cpp_placement import _backend, _launch

GIB = 1024**3


@pytest.fixture(autouse = True)
def _no_kill_switch(monkeypatch):
    monkeypatch.delenv("UNSLOTH_OVERSIZED_KEEP_MLOCK", raising = False)


def _state(argv, env = None):
    return _lsa.resolve_effective_memory_state(argv, env or {})


@pytest.mark.parametrize(
    "argv, expect",
    [
        (["--load-mode", "mmap+mlock"], ["--load-mode", "mmap"]),
        (["--load-mode=mmap+mlock"], ["--load-mode", "mmap"]),
        (["-lm", "mmap+mlock"], ["-lm", "mmap"]),
        (["--load-mode", "mlock"], ["--load-mode", "mmap"]),
        (["--mlock"], []),
        (["--no-mmap", "--mlock"], []),
        (["--load-mode", "mmap+mlock", "--no-mmap"], ["--load-mode", "mmap"]),
    ],
)
def test_drop_lock_leaves_a_pageable_unlocked_mapping(argv, expect):
    out, overridden = _lsa.force_pageable_load(list(argv), {}, drop_lock = True)
    assert overridden, out
    assert out == expect, out
    assert _state(out) == (False, False)


def test_drop_lock_rewrites_the_env_twins():
    env = {"LLAMA_ARG_MLOCK": "1", "LLAMA_ARG_LOAD_MODE": "mmap+mlock"}
    out, overridden = _lsa.force_pageable_load([], env, drop_lock = True)
    assert out == []
    assert "LLAMA_ARG_MLOCK" not in env
    assert env["LLAMA_ARG_LOAD_MODE"] == "mmap"
    assert set(overridden) == {"LLAMA_ARG_MLOCK", "LLAMA_ARG_LOAD_MODE"}
    assert _state(out, env) == (False, False)


def test_drop_lock_leaves_an_unlocked_pageable_launch_alone():
    for argv in (["--load-mode", "mmap"], ["--load-mode", "dio"], ["--fit", "on"]):
        assert _lsa.force_pageable_load(list(argv), {}, drop_lock = True) == (list(argv), [])


def test_without_drop_lock_the_lock_still_survives():
    """Control: the default keeps the old contract (a lock that maps is left alone)."""
    assert _lsa.force_pageable_load(["--load-mode", "mmap+mlock"], {}) == (
        ["--load-mode", "mmap+mlock"],
        [],
    )


def test_the_kill_switch_reads_true_values_only():
    assert _lsa.oversized_lock_drop_enabled({}) is True
    assert _lsa.oversized_lock_drop_enabled({_lsa.OVERSIZED_KEEP_MLOCK_ENV: "0"}) is True
    assert _lsa.oversized_lock_drop_enabled({_lsa.OVERSIZED_KEEP_MLOCK_ENV: "1"}) is False
    assert _lsa.oversized_lock_drop_enabled({_lsa.OVERSIZED_KEEP_MLOCK_ENV: "true"}) is False


# The argv tail Studio 2026.12.9 launched on a DGX Spark (discussion 214): Keep model in memory on.
_SPARK_TAIL = ["--fit", "on", "--load-mode", "mmap+mlock", "--no-mmproj-offload"]


def test_an_oversized_locked_load_is_unlocked():
    backend = LlamaCppBackend()
    backend._memory_mlock_applicable = True
    out, note = backend._page_an_oversized_unmapped_load(list(_SPARK_TAIL), {}, True)
    assert out == ["--fit", "on", "--load-mode", "mmap", "--no-mmproj-offload"]
    assert note == llama_cpp_module._PAGEABLE_LOCK_DROPPED_NOTE
    assert backend._memory_mlock_applicable is False
    assert _state(out) == (False, False)


def test_a_silent_preview_unlocks_without_touching_the_backend(caplog):
    """The estimate's announce=False preview must not log the override or flip the reload hint."""
    backend = LlamaCppBackend()
    backend._memory_mlock_applicable = True
    with caplog.at_level("WARNING"):
        out, note = backend._page_an_oversized_unmapped_load(
            list(_SPARK_TAIL), {}, True, announce = False
        )
    assert out == ["--fit", "on", "--load-mode", "mmap", "--no-mmproj-offload"]
    assert note is None
    assert backend._memory_mlock_applicable is True
    assert not [r for r in caplog.records if "page-locking" in r.getMessage()]


def test_a_locked_load_that_fits_keeps_its_lock():
    backend = LlamaCppBackend()
    backend._memory_mlock_applicable = True
    out, note = backend._page_an_oversized_unmapped_load(list(_SPARK_TAIL), {}, False)
    assert out == _SPARK_TAIL and note is None
    assert backend._memory_mlock_applicable is True


def test_the_kill_switch_keeps_the_lock(monkeypatch):
    monkeypatch.setenv(_lsa.OVERSIZED_KEEP_MLOCK_ENV, "1")
    backend = LlamaCppBackend()
    out, note = backend._page_an_oversized_unmapped_load(list(_SPARK_TAIL), {}, True)
    assert out == _SPARK_TAIL and note is None


def test_an_unmapped_locked_load_maps_without_the_lock():
    """--load-mode mlock (a full locked copy) used to become mmap+mlock, still an OOM kill."""
    backend = LlamaCppBackend()
    out, note = backend._page_an_oversized_unmapped_load(["--load-mode", "mlock"], {}, True)
    assert out == ["--load-mode", "mmap"]
    assert note == (
        llama_cpp_module._PAGEABLE_OVERRIDE_NOTE + llama_cpp_module._PAGEABLE_LOCK_DROPPED_NOTE
    )


def test_the_text_only_reprice_keeps_the_lock_note():
    backend = LlamaCppBackend()
    apu_msg = "This model needs about 70 GB but only about 60 GB of memory is available."
    backend._last_load_warning = apu_msg + llama_cpp_module._PAGEABLE_LOCK_DROPPED_NOTE
    backend._reprice_after_dropping_pinned_projector(
        apu_msg = apu_msg,
        host_msg = None,
        model_size = 50 * GIB,
        pinned_bytes = 2 * GIB,
        avail_mib = 60 * 1024,
    )
    assert backend._last_load_warning == llama_cpp_module._PAGEABLE_LOCK_DROPPED_NOTE.strip()


def _spark_launch(tmp_path, monkeypatch, *, gguf_gib, avail_mib):
    """A whole load on a GB10-like host: one integrated CUDA SoC, 124544 MiB pool, Keep model in
    memory on; returns the argv handed to llama-server."""
    import utils.model_memory_settings as mms

    monkeypatch.setattr(mms, "get_model_memory_settings", lambda: (True, False))
    monkeypatch.setattr(mms, "capture_model_memory_settings", lambda publish: (True, False))
    backend, gguf = _backend(tmp_path, vulkan = False, memory = [(0, avail_mib - 1024, 124_544)])
    backend.probe_server_capabilities = lambda *a, **k: {
        "supports_load_mode": True,
        "help_probe_ok": True,
        "flags": ["--load-mode", "--fit"],
    }
    backend._get_gguf_size_bytes = lambda _p, **_k: gguf_gib * GIB
    backend._gguf_read_bytes = lambda _p, **_k: gguf_gib * GIB
    backend._apu_ram_shortfall_message = LlamaCppBackend._apu_ram_shortfall_message
    backend._integrated_cuda_probe_is_free = lambda *a, **k: True
    backend._integrated_cuda_selection_is_all_shared = lambda *a, **k: True
    backend._available_system_memory_mib = lambda *a, **k: avail_mib
    backend._lazy_read_host_bytes = lambda *a, **k: 0
    backend._weights_in_host_memory = lambda *a, **k: True
    return _launch(backend, gguf, n_ctx = 8192)["cmd"], backend


def test_a_spark_load_larger_than_ram_launches_unlocked(tmp_path, monkeypatch):
    """Discussion 214: 281 GB on a 128 GB GB10 launched with --load-mode mmap+mlock and was OOM-killed."""
    cmd, backend = _spark_launch(tmp_path, monkeypatch, gguf_gib = 262, avail_mib = 113 * 1024)
    assert _state(cmd)[0] is False, cmd
    assert "mmap+mlock" not in cmd and "--mlock" not in cmd, cmd
    assert cmd[len(cmd) - 1 - cmd[::-1].index("--load-mode") + 1] == "mmap", cmd
    assert llama_cpp_module._PAGEABLE_LOCK_DROPPED_NOTE.strip() in (backend.last_load_warning or "")


def test_a_spark_load_that_fits_keeps_the_lock(tmp_path, monkeypatch):
    cmd, _backend_obj = _spark_launch(tmp_path, monkeypatch, gguf_gib = 20, avail_mib = 113 * 1024)
    assert _state(cmd)[0] is True, cmd
    assert "mmap+mlock" in cmd, cmd
