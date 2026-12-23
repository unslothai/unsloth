# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""_guard_cuda_keepalive: GGML_CUDA_KEEPALIVE=0 on Windows launches (#23585)."""

import inspect

import pytest

import core.inference.llama_cpp as lc
from core.inference.llama_cpp import LlamaCppBackend


@pytest.fixture(autouse = True)
def _no_inherited_guard(monkeypatch):
    monkeypatch.delenv("UNSLOTH_CUDA_KEEPALIVE_GUARD", raising = False)


def test_guard_sets_env_on_windows():
    env = {"PATH": "/bin"}
    assert lc._guard_cuda_keepalive(env, platform = "win32")
    assert env["GGML_CUDA_KEEPALIVE"] == "0"


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_guard_skips_non_windows(platform):
    env = {}
    assert not lc._guard_cuda_keepalive(env, platform = platform)
    assert env == {}


@pytest.mark.parametrize("value", ["1", "0"])
def test_guard_respects_user_value(value):
    env = {"GGML_CUDA_KEEPALIVE": value}
    assert not lc._guard_cuda_keepalive(env, platform = "win32")
    assert env == {"GGML_CUDA_KEEPALIVE": value}


def test_guard_overrides_empty_value():
    env = {"GGML_CUDA_KEEPALIVE": ""}
    assert lc._guard_cuda_keepalive(env, platform = "win32")
    assert env == {"GGML_CUDA_KEEPALIVE": "0"}


def test_guard_kill_switch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CUDA_KEEPALIVE_GUARD", "off")
    env = {}
    assert not lc._guard_cuda_keepalive(env, platform = "win32")
    assert env == {}


def test_guard_runs_before_each_spawn():
    for fn in (LlamaCppBackend.load_model, LlamaCppBackend._start_llama_process):
        src = inspect.getsource(fn)
        guard = src.index("_guard_cuda_keepalive(")
        assert guard < src.index("subprocess.Popen(")
