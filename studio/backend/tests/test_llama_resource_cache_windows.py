# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Freed video memory of llama-server on Radeon cards under Windows goes back to Windows."""

from __future__ import annotations

import sys

import pytest

from utils import rocm_pal_env

LIMIT = rocm_pal_env.LLAMA_RESOURCE_CACHE_ENV
CACHE = rocm_pal_env.GPU_RESOURCE_CACHE_ENV
MARKER = rocm_pal_env.GPU_RESOURCE_CACHE_MARKER_ENV
SWITCH = rocm_pal_env.LLAMA_RESOURCE_CACHE_SWITCH_ENV


def _chat(binary):
    from core.inference.llama_cpp import LlamaCppBackend
    return LlamaCppBackend._llama_server_env_for_binary(binary)


def _embeddings(binary):
    from core.rag.embed_llama_server import LlamaServerBackend
    return LlamaServerBackend()._build_env(binary, use_gpu = True)


@pytest.fixture(params = [_chat, _embeddings])
def env_of(request, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    for name in (LIMIT, CACHE, MARKER, SWITCH):
        monkeypatch.delenv(name, raising = False)

    def build(*libs):
        folder = tmp_path / "-".join(("bin", *libs)).replace(".", "_")
        folder.mkdir(exist_ok = True)
        for name in ("llama-server.exe", *libs):
            (folder / name).write_text("")
        return request.param(str(folder / "llama-server.exe"))

    return build


def test_only_rocm_builds_get_the_limit(env_of):
    assert env_of("ggml-hip.dll")[LIMIT] == "1024"
    for other in ("ggml-vulkan.dll", "ggml-cuda.dll", "ggml-cpu.dll"):
        assert LIMIT not in env_of(other)


@pytest.mark.parametrize("name", [LIMIT, CACHE])
@pytest.mark.parametrize("own", ["0", "2048"])
def test_a_users_value_wins(env_of, monkeypatch, name, own):
    monkeypatch.setenv(name, own)
    env = env_of("ggml-hip.dll")
    assert {k: env[k] for k in (LIMIT, CACHE) if k in env} == {name: own}


@pytest.mark.parametrize("off", ["0", "off", "False"])
def test_the_switch_turns_it_off(env_of, monkeypatch, off):
    monkeypatch.setenv(SWITCH, off)
    assert LIMIT not in env_of("ggml-hip.dll")


def test_studios_own_default_for_images_is_not_taken_for_the_users(env_of, monkeypatch):
    monkeypatch.setenv(CACHE, "64")
    monkeypatch.setenv(MARKER, "1")
    env = env_of("ggml-hip.dll")
    assert env[LIMIT] == "1024" and CACHE not in env


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_other_systems_stay_as_they_were(tmp_path, platform):
    (tmp_path / "ggml-hip.dll").write_text("")
    env: dict = {}
    assert not rocm_pal_env.limit_llama_resource_cache(env, tmp_path, platform = platform)
    assert env == {}
