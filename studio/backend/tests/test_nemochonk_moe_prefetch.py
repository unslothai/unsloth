# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""_nemochonk_moe_prefetch: LLAMA_NEMOCHONK_MOE_PREFETCH=1 for NemoChonk MoE cache launches on builds that read it."""

from __future__ import annotations

from pathlib import Path

import pytest

import core.inference.llama_cpp as lc

try:
    from utils import binary_scan
except ImportError:
    binary_scan = None

_CMD_TAIL = ["-m", "nc.gguf", "--fit", "on", "--moe-cache-mib", "auto"]
_PIN = b"\0LLAMA_NEMOCHONK_MOE_PREFETCH\0nemochonk: MoE prefetch off (LLAMA_NEMOCHONK_MOE_PREFETCH=1 enables)\n\0"


def _clear():
    if binary_scan is not None:
        binary_scan.clear()
    getattr(lc._lib_matches, "cache_clear", lambda: None)()


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    monkeypatch.delenv("UNSLOTH_NEMOCHONK_MOE_PREFETCH", raising = False)
    monkeypatch.delenv("LLAMA_NEMOCHONK_MOE_PREFETCH", raising = False)
    _clear()
    yield
    _clear()


def _build(tmp_path: Path, data: bytes) -> list[str]:
    lib = tmp_path / "libllama.so.1.1.1"
    lib.write_bytes(b"\x7fELF" + b"\0" * 64 + data + b"\0" * 64)
    (tmp_path / "libllama.so.1").symlink_to(lib.name)
    return [str(tmp_path / "llama-server"), *_CMD_TAIL]


def test_sets_env_on_a_build_with_the_pin(tmp_path):
    cmd = _build(tmp_path, _PIN)
    env = {"PATH": "/bin"}
    assert lc._nemochonk_moe_prefetch(cmd, env, architecture = "nemochonk", backend = "cuda", n_gpus = 1)
    assert env == {"PATH": "/bin", "LLAMA_NEMOCHONK_MOE_PREFETCH": "1"}
    # The =value form of the cache flag counts too, and an unknown GPU count is not a refusal.
    env = {}
    cmd2 = [cmd[0], "--moe-cache-mib=18290"]
    assert lc._nemochonk_moe_prefetch(cmd2, env, architecture = "nemochonk", backend = "cuda")
    assert env == {"LLAMA_NEMOCHONK_MOE_PREFETCH": "1"}


def test_build_without_the_pin_is_left_alone(tmp_path):
    cmd = _build(tmp_path, b"\0LLAMA_FA_POS_MASK\0LLAMA_NEMOCHONK_MOE_PREFETCHX")
    env = {}
    assert not lc._nemochonk_moe_prefetch(
        cmd, env, architecture = "nemochonk", backend = "cuda", n_gpus = 1
    )
    assert env == {}


@pytest.mark.parametrize(
    "kw",
    [
        {"architecture": "qwen4exp", "backend": "cuda", "n_gpus": 1},
        {"architecture": None, "backend": "cuda", "n_gpus": 1},
        {"architecture": "nemochonk", "backend": "rocm", "n_gpus": 1},
        {"architecture": "nemochonk", "backend": "vulkan", "n_gpus": 1},
        {"architecture": "nemochonk", "backend": "unified", "n_gpus": 1},
        {"architecture": "nemochonk", "backend": "unknown", "n_gpus": 1},
        {"architecture": "nemochonk", "backend": "cuda", "n_gpus": 2},
    ],
)
def test_gates(tmp_path, kw):
    cmd = _build(tmp_path, _PIN)
    env = {}
    assert not lc._nemochonk_moe_prefetch(cmd, env, **kw)
    assert env == {}


def test_no_cache_flag_no_env(tmp_path):
    cmd = _build(tmp_path, _PIN)[:5]
    env = {}
    assert "--moe-cache-mib" not in cmd
    assert not lc._nemochonk_moe_prefetch(
        cmd, env, architecture = "nemochonk", backend = "cuda", n_gpus = 1
    )
    assert env == {}


@pytest.mark.parametrize("value", ["0", "", "1"])
def test_user_value_wins(tmp_path, value):
    cmd = _build(tmp_path, _PIN)
    env = {"LLAMA_NEMOCHONK_MOE_PREFETCH": value}
    assert not lc._nemochonk_moe_prefetch(
        cmd, env, architecture = "nemochonk", backend = "cuda", n_gpus = 1
    )
    assert env == {"LLAMA_NEMOCHONK_MOE_PREFETCH": value}


def test_kill_switch_and_force(tmp_path, monkeypatch):
    cmd = _build(tmp_path, _PIN)
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_MOE_PREFETCH", "0")
    env = {}
    assert not lc._nemochonk_moe_prefetch(
        cmd, env, architecture = "nemochonk", backend = "cuda", n_gpus = 1
    )
    assert env == {}
    # =on lifts the backend and GPU-count gates, never the build check or the architecture.
    monkeypatch.setenv("UNSLOTH_NEMOCHONK_MOE_PREFETCH", "on")
    env = {}
    assert lc._nemochonk_moe_prefetch(cmd, env, architecture = "nemochonk", backend = "rocm", n_gpus = 2)
    assert env == {"LLAMA_NEMOCHONK_MOE_PREFETCH": "1"}
    env = {}
    assert not lc._nemochonk_moe_prefetch(cmd, env, architecture = "gemma4", backend = "cuda", n_gpus = 1)
    assert env == {}


def test_start_llama_process_calls_it_for_nemochonk_only():
    import inspect

    src = inspect.getsource(lc.LlamaCppBackend._start_llama_process)
    assert "_nemochonk_moe_prefetch(" in src
    assert '== "nemochonk"' in src
