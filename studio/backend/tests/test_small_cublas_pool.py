# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""llama-server gets a small cuBLAS pool where llama.cpp hands cuBLAS its own workspace, nowhere else."""

import sys

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from core.rag.embed_llama_server import LlamaServerBackend

NAME = "CUBLAS_WORKSPACE_CONFIG"
OWN_WORKSPACE = b"\0cublasCreate_v2\0cublasSetWorkspace_v2\0"


@pytest.fixture(params = ["chat", "embeddings"])
def child_env(request, tmp_path, monkeypatch):
    monkeypatch.delenv(NAME, raising = False)
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"")
    monkeypatch.setattr(LlamaServerBackend, "_arch_gated_gpu_ids", lambda *_a: None)

    def env(library = "libggml-cuda.so", content = OWN_WORKSPACE):
        (tmp_path / library).write_bytes(content)
        if request.param == "chat":
            return LlamaCppBackend._llama_server_env_for_binary(str(binary))
        return LlamaServerBackend()._build_env(str(binary), use_gpu = True)

    return env


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux only")
def test_a_cuda_build_gets_the_small_pool(child_env, monkeypatch):
    assert child_env()[NAME] == ":16:8"
    monkeypatch.setenv(NAME, ":4096:8")
    assert child_env()[NAME] == ":4096:8"


@pytest.mark.parametrize(
    "library, content",
    [
        ("libggml-cuda.so", b"\0cublasCreate_v2\0"),  # an older llama.cpp, which uses the pool
        ("libggml-hip.so", OWN_WORKSPACE),
        ("libggml-vulkan.so", OWN_WORKSPACE),
    ],
)
def test_other_builds_do_not(child_env, library, content):
    assert NAME not in child_env(library, content)


@pytest.mark.parametrize(
    "platform, library", [("win32", "ggml-cuda.dll"), ("darwin", "libggml-metal.dylib")]
)
def test_windows_and_macs_do_not(child_env, monkeypatch, platform, library):
    monkeypatch.setattr(sys, "platform", platform)
    assert NAME not in child_env(library)
