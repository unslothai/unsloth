# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#20432: heap corruption gets its own start-failure message, and Studio's AMD_SERIALIZE_COPY default stays out of llama-server."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from utils import rocm_pal_env
from utils.rocm_pal_env import (
    AMD_SERIALIZE_COPY_ENV,
    AMD_SERIALIZE_COPY_MARKER_ENV,
    strip_copy_serialize_default,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROCM = lambda: "2.11.0+rocm7.14"  # noqa: E731


@pytest.mark.parametrize("rc", [0xC0000374, 3221226356, -1073740940])
def test_heap_corruption_is_recognised(rc):
    assert LlamaCppBackend._is_heap_corruption(rc)


@pytest.mark.parametrize("rc", [None, 0, 1, -11, 0xC0000005, 0xC0000409])
def test_other_exits_are_not_heap_corruption(rc):
    assert not LlamaCppBackend._is_heap_corruption(rc)


def test_heap_corruption_keeps_the_flash_attn_off_retry():
    assert LlamaCppBackend._is_signal_crash(0xC0000374)


def test_heap_corruption_start_failure_is_specific():
    msg = LlamaCppBackend._classify_llama_start_failure(
        "common_init_: warming up the model with an empty run", "m.gguf", "m", 3221226356
    )
    assert "heap corruption" in msg
    assert "0xC0000374" in msg
    assert "valid GGUF" not in msg
    assert "studio update" not in msg  # reinstalls the same build


def test_studio_default_is_stripped_but_other_values_survive():
    env = {AMD_SERIALIZE_COPY_ENV: "3", AMD_SERIALIZE_COPY_MARKER_ENV: "1", "PAL_DISABLE_SDMA": "1"}
    assert strip_copy_serialize_default(env)
    assert env == {"PAL_DISABLE_SDMA": "1"}  # PAL_DISABLE_SDMA is safe for llama.cpp


@pytest.mark.parametrize(
    "env",
    [
        {AMD_SERIALIZE_COPY_ENV: "3"},  # the user's own 3
        {AMD_SERIALIZE_COPY_ENV: "0", AMD_SERIALIZE_COPY_MARKER_ENV: "1"},
    ],
)
def test_user_values_are_not_stripped(env):
    expected = env.get(AMD_SERIALIZE_COPY_ENV)
    assert not strip_copy_serialize_default(env)
    assert env == {AMD_SERIALIZE_COPY_ENV: expected}


def test_marker_is_set_only_in_the_process_env(monkeypatch):
    scratch: dict = {}
    rocm_pal_env.apply_windows_rocm_copy_serialize_default(
        scratch, platform = "win32", torch_version = ROCM
    )
    assert scratch == {AMD_SERIALIZE_COPY_ENV: "3"}
    monkeypatch.delenv(AMD_SERIALIZE_COPY_ENV, raising = False)
    monkeypatch.delenv(AMD_SERIALIZE_COPY_MARKER_ENV, raising = False)
    rocm_pal_env.apply_windows_rocm_copy_serialize_default(platform = "win32", torch_version = ROCM)
    assert os.environ[AMD_SERIALIZE_COPY_ENV] == "3"
    assert os.environ[AMD_SERIALIZE_COPY_MARKER_ENV] == "1"


def test_user_value_gets_no_marker(monkeypatch):
    monkeypatch.setenv(AMD_SERIALIZE_COPY_ENV, "3")
    monkeypatch.delenv(AMD_SERIALIZE_COPY_MARKER_ENV, raising = False)
    rocm_pal_env.apply_windows_rocm_copy_serialize_default(platform = "win32", torch_version = ROCM)
    assert AMD_SERIALIZE_COPY_MARKER_ENV not in os.environ


def test_llama_server_env_drops_studio_default(monkeypatch):
    monkeypatch.setenv("PAL_DISABLE_SDMA", "1")
    monkeypatch.setenv(AMD_SERIALIZE_COPY_ENV, "3")
    monkeypatch.setenv(AMD_SERIALIZE_COPY_MARKER_ENV, "1")
    env = LlamaCppBackend._llama_server_env_for_binary(sys.executable)
    assert AMD_SERIALIZE_COPY_ENV not in env and env["PAL_DISABLE_SDMA"] == "1"


def test_embed_llama_server_env_drops_studio_default(monkeypatch):
    from core.rag.embed_llama_server import LlamaServerBackend

    monkeypatch.setenv(AMD_SERIALIZE_COPY_ENV, "3")
    monkeypatch.setenv(AMD_SERIALIZE_COPY_MARKER_ENV, "1")
    env = LlamaServerBackend._build_env(
        object.__new__(LlamaServerBackend), sys.executable, use_gpu = False
    )
    assert AMD_SERIALIZE_COPY_ENV not in env


def test_spawned_worker_still_strips_the_inherited_default():
    # A spawned worker (training, llm_assist) inherits the value and re-runs the defaults on import.
    code = (
        "from utils import rocm_pal_env as r\n"
        "r.apply_windows_rocm_copy_serialize_default(platform='win32', torch_version=lambda: '2.11.0+rocm7.14')\n"
        "import os\n"
        "env = dict(os.environ)\n"
        "print(r.strip_copy_serialize_default(env), env.get('AMD_SERIALIZE_COPY'))\n"
    )
    child_env = {**os.environ, AMD_SERIALIZE_COPY_ENV: "3", AMD_SERIALIZE_COPY_MARKER_ENV: "1"}
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd = BACKEND_DIR,
        env = child_env,
        capture_output = True,
        text = True,
        timeout = 60,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == ["True", "None"]
