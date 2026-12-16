# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows full offload keeps context checkpoints: without them a hybrid or SWA model re-reads the whole prompt every turn."""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import pytest  # noqa: E402

from test_llama_cpp_placement import _backend_non_vulkan, _launch  # noqa: E402

from core.inference.llama_cpp import LlamaCppBackend  # noqa: E402
import core.inference.llama_cpp as llama_cpp_module  # noqa: E402

_GIB = 1024**3


def _last(cmd, flag):
    values = [cmd[i + 1] for i, token in enumerate(cmd[:-1]) if token == flag]
    return values[-1] if values else None


@pytest.fixture
def windows_discrete(tmp_path, monkeypatch):
    backend, gguf = _backend_non_vulkan(tmp_path, memory = [(0, 30 * _GIB, 32 * _GIB)])
    caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
    caps.update(supports_cache_ram = True, ctx_checkpoints_flag = "--ctx-checkpoints")
    monkeypatch.setattr(LlamaCppBackend, "probe_server_capabilities", lambda *a, **k: caps)
    monkeypatch.setattr(llama_cpp_module.sys, "platform", "win32")
    backend._offload_target_shares_system_memory = lambda **_kw: False
    monkeypatch.delenv("LLAMA_ARG_CTX_CHECKPOINTS", raising = False)
    monkeypatch.delenv("LLAMA_ARG_DEVICE", raising = False)
    return backend, gguf


def test_the_host_ram_cap_reaches_a_hybrid_model(windows_discrete):
    """A hybrid model's checkpoint cap (#11073) is what the child gets, not a zero."""
    backend, gguf = windows_discrete
    backend._bounded_ctx_checkpoints = lambda *_a, **_kw: 12
    cmd = _launch(backend, gguf, gpu_ids = [0])["cmd"]
    assert _last(cmd, "--cache-ram") == "0", cmd
    assert _last(cmd, "--ctx-checkpoints") == "12", cmd


def test_no_cap_leaves_the_build_default(windows_discrete):
    backend, gguf = windows_discrete
    backend._bounded_ctx_checkpoints = lambda *_a, **_kw: None
    cmd = _launch(backend, gguf, gpu_ids = [0])["cmd"]
    assert _last(cmd, "--cache-ram") == "0", cmd
    assert "--ctx-checkpoints" not in cmd, cmd


def test_an_operator_zero_still_wins(windows_discrete):
    backend, gguf = windows_discrete
    cmd = _launch(backend, gguf, gpu_ids = [0], extra_args = ["--ctx-checkpoints", "0"])["cmd"]
    assert _last(cmd, "--ctx-checkpoints") == "0", cmd
