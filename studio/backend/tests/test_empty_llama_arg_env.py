# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest


def _chat(binary):
    from core.inference.llama_cpp import LlamaCppBackend
    return LlamaCppBackend._llama_server_env_for_binary(binary)


def _embeddings(binary):
    from core.rag.embed_llama_server import LlamaServerBackend
    return LlamaServerBackend()._build_env(binary, use_gpu = False)


@pytest.mark.parametrize("child_env", [_chat, _embeddings])
def test_empty_llama_arg_is_unset_for_llama_server(child_env, tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("LLAMA_ARG_FIT_TARGET", "")
    monkeypatch.setenv("LLAMA_ARG_TOP_K", "")
    monkeypatch.setenv("LLAMA_ARG_TOP_P", "0.9")
    monkeypatch.setenv("LLAMA_ARG_NO_MMAP", "")
    binary = tmp_path / "llama-server"
    binary.write_text("")
    env = child_env(str(binary))
    assert "LLAMA_ARG_FIT_TARGET" not in env
    assert "LLAMA_ARG_TOP_K" not in env
    assert env["LLAMA_ARG_TOP_P"] == "0.9"
    # Of this one llama-server only reads whether it is there.
    assert env["LLAMA_ARG_NO_MMAP"] == ""
