# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keep model in memory on a host with no usable GPU: Spark 0358 (CUDA gone, "Auto: no GPU could
be enumerated") launched DeepSeek-V4.1-Flash UD-IQ1_S (217 GB) with --load-mode mmap+mlock. RAM
reached 0 GB available and the page file grew to 17.7 GB. #24095 keys on a GPU row's shortfall,
which a launch with no GPU never has. Such a launch and the CPU fallback now price the whole model in host RAM (and Windows commit headroom) and load it pageable."""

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


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for k in (
        "UNSLOTH_HOST_OVERSIZED_NO_MLOCK",
        "UNSLOTH_METAL_OVERSIZED_NO_MLOCK",
        "UNSLOTH_ALLOW_HOST_OFFLOAD",
        _lsa.OVERSIZED_KEEP_MLOCK_ENV,
    ):
        monkeypatch.delenv(k, raising = False)


def _caps():
    return {"supports_load_mode": True, "help_probe_ok": True, "flags": ["--load-mode", "--fit"]}


class _HostRamBackend(LlamaCppBackend):
    """The harness pins host RAM to unknown; this check reads it, so keep the reading."""

    avail_mib = 100 * 1024

    def __setattr__(self, name, value):
        if name != "_available_system_memory_mib":
            super().__setattr__(name, value)

    def _available_system_memory_mib(self, *a, **k):
        return self.avail_mib


def _no_gpu_keep_resident(
    tmp_path,
    monkeypatch,
    *,
    gguf_gib,
    avail_gib = 100,
):
    import utils.model_memory_settings as mms

    monkeypatch.setattr(mms, "get_model_memory_settings", lambda: (True, False))
    monkeypatch.setattr(mms, "capture_model_memory_settings", lambda publish: (True, False))
    monkeypatch.setattr(llama_cpp_module, "_metal_capable_host", lambda: False)
    backend = _HostRamBackend()
    object.__setattr__(backend, "avail_mib", int(avail_gib * 1024))
    backend.probe_server_capabilities = lambda *a, **k: _caps()
    backend._lazy_read_host_bytes = lambda *a, **k: 0
    backend._weights_in_host_memory = lambda *a, **k: True
    backend._gguf_read_bytes = lambda _p, **_k: int(gguf_gib * GIB)
    got = g._launch(
        tmp_path,
        monkeypatch,
        n_ctx = 8192,
        backend = backend,
        weights_bytes = int(gguf_gib * GIB),
        budget_bytes = 110_100 * MIB,
    )
    return got["cmd"], backend


def _locked(cmd):
    return _lsa.resolve_effective_memory_state(cmd, {})[0]


def test_spark_0358_no_gpu_oversized_model_loads_pageable(tmp_path, monkeypatch):
    cmd, backend = _no_gpu_keep_resident(tmp_path, monkeypatch, gguf_gib = 217.0)
    assert not _locked(cmd), cmd
    assert "mmap+mlock" not in cmd
    assert llama_cpp_module._PAGEABLE_LOCK_DROPPED_NOTE.strip() in (backend.last_load_warning or "")


def test_no_gpu_model_that_fits_keeps_the_lock(tmp_path, monkeypatch):
    cmd, _backend = _no_gpu_keep_resident(tmp_path, monkeypatch, gguf_gib = 20.0)
    assert _locked(cmd), cmd


@pytest.mark.parametrize(
    "env_key, value",
    [("UNSLOTH_HOST_OVERSIZED_NO_MLOCK", "0"), (_lsa.OVERSIZED_KEEP_MLOCK_ENV, "1")],
)
def test_opt_outs_keep_the_lock(tmp_path, monkeypatch, env_key, value):
    monkeypatch.setenv(env_key, value)
    cmd, _backend = _no_gpu_keep_resident(tmp_path, monkeypatch, gguf_gib = 217.0)
    assert _locked(cmd), cmd


@pytest.mark.parametrize(
    "platform, gguf_gib, avail_gib, commit_gib, want",
    [
        ("linux", 217.0, 100, None, True),
        ("linux", 60.0, 100, None, False),
        ("win32", 60.0, 100, 40, True),  # RAM holds it, commit headroom does not
        ("win32", 60.0, 100, 90, False),
        ("linux", 217.0, None, None, False),  # unreadable RAM keeps the lock as asked
    ],
)
def test_the_host_check(monkeypatch, platform, gguf_gib, avail_gib, commit_gib, want):
    monkeypatch.setattr(llama_cpp_module.sys, "platform", platform)
    monkeypatch.setattr(
        llama_cpp_module,
        "_windows_host_commit_headroom_mib",
        lambda: None if commit_gib is None else commit_gib * 1024,
    )
    backend = LlamaCppBackend()
    backend.probe_server_capabilities = lambda *a, **k: _caps()
    backend._lazy_read_host_bytes = lambda *a, **k: 0
    backend._gguf_read_bytes = lambda _p, **_k: int(gguf_gib * GIB)
    backend._available_system_memory_mib = lambda: None if avail_gib is None else avail_gib * 1024
    got = backend._host_lock_oversized(["llama-server", "-m", "/m.gguf"], {})
    assert got is want


def _vulkan_install(
    tmp_path,
    monkeypatch,
    platform = "linux",
):
    prefix, suffix, exe = (
        ("", "dll", "llama-server.exe") if platform == "win32" else ("lib", "so", "llama-server")
    )
    bindir = tmp_path / "install" / "build" / "bin"
    bindir.mkdir(parents = True)
    binary = bindir / exe
    binary.write_bytes(b"llama-server")
    binary.chmod(0o755)
    for stem in ("ggml-base", "ggml-cpu", "ggml-cpu-haswell", "ggml-vulkan", "llama"):
        (bindir / f"{prefix}{stem}.{suffix}").write_bytes(b"x")
    monkeypatch.setattr(llama_cpp_module.sys, "platform", platform)
    monkeypatch.setattr(
        LlamaCppBackend, "_is_unsloth_managed_binary", staticmethod(lambda _binary: True)
    )
    monkeypatch.setattr(
        LlamaCppBackend, "_is_llama_install_tree", staticmethod(lambda _binary: True)
    )
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    return str(binary)


@pytest.mark.parametrize(
    "gguf_gib, avail_gib, commit_gib, want_locked",
    [
        (217.0, 100, None, False),
        (20.0, 100, None, True),
        (60.0, 100, 40, False),  # Windows: past the commit headroom
    ],
)
def test_cpu_fallback_replay_of_an_oversized_model_drops_the_lock(
    tmp_path, monkeypatch, gguf_gib, avail_gib, commit_gib, want_locked
):
    binary = _vulkan_install(tmp_path, monkeypatch, "linux" if commit_gib is None else "win32")
    if commit_gib is not None:
        monkeypatch.setattr(
            llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: commit_gib * 1024
        )
    backend = LlamaCppBackend()
    backend._llama_server_env_for_binary = lambda _binary: {
        "PATH": "/staged",
        "LD_LIBRARY_PATH": "/staged",
    }
    backend.probe_server_capabilities = lambda *a, **k: _caps()
    backend._lazy_read_host_bytes = lambda *a, **k: 0
    backend._gguf_read_bytes = lambda _p, **_k: int(gguf_gib * GIB)
    cmd = [binary, "-m", "/m.gguf", "-c", "8192", "--load-mode", "mmap+mlock"]
    prepared = backend._prepare_cpu_fallback_launch(
        binary, cmd, {}, _caps(), avail_mib = avail_gib * 1024
    )
    try:
        assert prepared is not None
        assert _locked(prepared[0]) is want_locked, prepared[0]
    finally:
        backend._cleanup_cpu_fallback_runtime()
