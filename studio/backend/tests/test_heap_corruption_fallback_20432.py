# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#20432: heap corruption skips the flash-attention-off retry, and Studio's AMD_SERIALIZE_COPY default stays out of llama-server."""

from __future__ import annotations

import sys

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from utils import rocm_pal_env


@pytest.mark.parametrize("rc", [0xC0000374, 3221226356, -1073740940])
def test_heap_corruption_is_recognised(rc):
    assert LlamaCppBackend._is_heap_corruption(rc)


@pytest.mark.parametrize("rc", [None, 0, 3, 0xC0000005, 0xC0000409, -11])
def test_other_exits_are_not_heap_corruption(rc):
    assert not LlamaCppBackend._is_heap_corruption(rc)


@pytest.mark.parametrize(
    "rc, expected",
    [(0xC0000374, False), (0xC0000005, True), (-11, True), (None, False), (1, False)],
)
def test_flash_attn_off_retry_skips_heap_corruption(rc, expected):
    assert LlamaCppBackend._flash_attn_off_may_help(rc, "at startup") is expected


def test_heap_corruption_start_failure_is_specific():
    msg = LlamaCppBackend._classify_llama_start_failure(
        "common_init_: warming up the model with an empty run", "m.gguf", "m", 3221226356
    )
    assert "heap corruption" in msg and "0xC0000374" in msg
    assert "Vulkan" in msg
    assert "valid GGUF" not in msg


def test_copy_serialize_default_is_stripped_but_user_values_survive(monkeypatch):
    monkeypatch.setattr(rocm_pal_env, "_copy_serialize_defaulted", True)
    env = {"AMD_SERIALIZE_COPY": "3", "PAL_DISABLE_SDMA": "1", "OTHER": "x"}
    assert rocm_pal_env.strip_copy_serialize_default(env)
    assert env == {"PAL_DISABLE_SDMA": "1", "OTHER": "x"}  # PAL_DISABLE_SDMA is safe for llama.cpp
    env = {"AMD_SERIALIZE_COPY": "0"}
    assert not rocm_pal_env.strip_copy_serialize_default(env)
    assert env == {"AMD_SERIALIZE_COPY": "0"}


def test_nothing_is_stripped_unless_studio_set_the_default(monkeypatch):
    monkeypatch.setattr(rocm_pal_env, "_copy_serialize_defaulted", False)
    env = {"AMD_SERIALIZE_COPY": "3"}  # the user's own 3
    assert not rocm_pal_env.strip_copy_serialize_default(env)
    assert env == {"AMD_SERIALIZE_COPY": "3"}


def test_default_is_recorded_only_for_the_process_env(monkeypatch):
    monkeypatch.setattr(rocm_pal_env, "_copy_serialize_defaulted", False)
    rocm_pal_env.apply_windows_rocm_copy_serialize_default(
        {}, platform = "win32", torch_version = lambda: "2.11.0+rocm7.14"
    )
    assert not rocm_pal_env._copy_serialize_defaulted  # a scratch dict is not the process env
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "unset-me")  # registers the restore
    monkeypatch.delenv("AMD_SERIALIZE_COPY")
    rocm_pal_env.apply_windows_rocm_copy_serialize_default(
        platform = "win32", torch_version = lambda: "2.11.0+rocm7.14"
    )
    assert rocm_pal_env._copy_serialize_defaulted


def test_llama_server_env_drops_copy_serialize_default(monkeypatch):
    monkeypatch.setattr(rocm_pal_env, "_copy_serialize_defaulted", True)
    monkeypatch.setenv("PAL_DISABLE_SDMA", "1")
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")
    env = LlamaCppBackend._llama_server_env_for_binary(sys.executable)
    assert "AMD_SERIALIZE_COPY" not in env and env["PAL_DISABLE_SDMA"] == "1"


def test_embed_llama_server_env_drops_copy_serialize_default(monkeypatch):
    from core.rag.embed_llama_server import LlamaServerBackend

    monkeypatch.setattr(rocm_pal_env, "_copy_serialize_defaulted", True)
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")
    env = LlamaServerBackend._build_env(
        object.__new__(LlamaServerBackend), sys.executable, use_gpu = False
    )
    assert "AMD_SERIALIZE_COPY" not in env
