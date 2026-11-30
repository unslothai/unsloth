# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#20432: heap corruption is not a flash-attention fault, and Studio's torch-only PAL defaults stay out of llama-server."""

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


def test_heap_corruption_start_failure_is_specific():
    msg = LlamaCppBackend._classify_llama_start_failure(
        "common_init_: warming up the model with an empty run", "m.gguf", "m", 3221226356
    )
    assert "heap corruption" in msg and "0xC0000374" in msg
    assert "Vulkan" in msg
    assert "valid GGUF" not in msg


def test_studio_defaults_are_stripped_but_user_values_survive(monkeypatch):
    monkeypatch.setattr(
        rocm_pal_env, "_STUDIO_DEFAULTED", {"PAL_DISABLE_SDMA": "1", "AMD_SERIALIZE_COPY": "3"}
    )
    env = {"PAL_DISABLE_SDMA": "1", "AMD_SERIALIZE_COPY": "0", "OTHER": "x"}
    assert rocm_pal_env.strip_studio_defaults(env) == ["PAL_DISABLE_SDMA"]
    assert env == {"AMD_SERIALIZE_COPY": "0", "OTHER": "x"}


def test_defaults_are_recorded_only_when_studio_sets_them(monkeypatch):
    monkeypatch.setattr(rocm_pal_env, "_STUDIO_DEFAULTED", {})
    rocm_pal_env.apply_windows_rocm_pal_defaults(
        {}, platform = "win32", torch_version = lambda: "2.11.0+rocm7.14"
    )
    assert rocm_pal_env._STUDIO_DEFAULTED == {}  # a scratch dict is not the process env
    monkeypatch.setattr(rocm_pal_env.os, "environ", {})
    rocm_pal_env.apply_windows_rocm_pal_defaults(
        platform = "win32", torch_version = lambda: "2.11.0+rocm7.14"
    )
    assert rocm_pal_env._STUDIO_DEFAULTED == {"PAL_DISABLE_SDMA": "1"}


@pytest.mark.skipif(sys.platform != "win32", reason = "Windows env path")
def test_llama_server_env_drops_studio_pal_defaults(monkeypatch):
    monkeypatch.setattr(
        rocm_pal_env, "_STUDIO_DEFAULTED", {"PAL_DISABLE_SDMA": "1", "AMD_SERIALIZE_COPY": "3"}
    )
    monkeypatch.setenv("PAL_DISABLE_SDMA", "1")
    monkeypatch.setenv("AMD_SERIALIZE_COPY", "3")
    env = LlamaCppBackend._llama_server_env_for_binary(sys.executable)
    assert "PAL_DISABLE_SDMA" not in env and "AMD_SERIALIZE_COPY" not in env
