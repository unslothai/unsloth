# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A hipBLASLt folder set for PyTorch must not reach the engines that bring their own hipBLASLt.

The DiffusionGemma launch is covered in test_gpu_memory_mode.py."""

import os

import pytest

HIPBLASLT = "HIPBLASLT_TENSILE_LIBPATH"


def _chat(binary):
    from core.inference.llama_cpp import LlamaCppBackend
    return LlamaCppBackend._llama_server_env_for_binary(binary)


def _embeddings(binary):
    from core.rag.embed_llama_server import LlamaServerBackend
    return LlamaServerBackend()._build_env(binary, use_gpu = False)


def _dictation(binary):
    from core.inference import stt_ggml_sidecar
    return stt_ggml_sidecar._whisper_server_child_env(binary)


def _images(binary):
    from core.inference import sd_cpp_engine
    return sd_cpp_engine.runtime_env(binary)


def _audio(binary):
    from core.inference import audio_cpp_server
    return audio_cpp_server.child_env(binary)


@pytest.fixture(autouse = True)
def torch_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    monkeypatch.setenv(HIPBLASLT, "/torch/hipblaslt/library")
    # The user's choice of GEMM backend and rocBLAS kernels is theirs in every engine.
    monkeypatch.setenv("ROCBLAS_USE_HIPBLASLT", "1")
    monkeypatch.setenv("ROCBLAS_TENSILE_LIBPATH", "/my/rocblas/library")


def _kept(env):
    return (
        env["ROCBLAS_USE_HIPBLASLT"] == "1"
        and env["ROCBLAS_TENSILE_LIBPATH"] == "/my/rocblas/library"
    )


@pytest.mark.parametrize("child_env", [_chat, _embeddings, _dictation, _images, _audio])
def test_engine_env_has_no_torch_hipblaslt_folder(child_env, tmp_path):
    binary = tmp_path / "engine"
    binary.write_text("")
    env = child_env(str(binary))
    assert HIPBLASLT not in env
    assert _kept(env)
    assert os.environ[HIPBLASLT] == "/torch/hipblaslt/library"


@pytest.mark.parametrize(("engine", "kept"), [("strata", False), ("tabbyapi", True)])
def test_server_engine_keeps_the_folder_only_when_it_runs_on_torch(
    engine, kept, tmp_path, monkeypatch
):
    from core.inference import engine_install, managed_engine
    from core.inference.engine_specs import SERVER_ENGINES, Command

    monkeypatch.setattr(engine_install, "engine_root", lambda: tmp_path)
    monkeypatch.setattr(managed_engine, "_card_numbers", lambda *_: [0])
    monkeypatch.setattr(SERVER_ENGINES[engine], "command", lambda _launch: Command(["engine"]))
    _argv, env, _cwd = managed_engine.ManagedEngine(engine)._server_command(
        {"path": str(tmp_path), "platform": "rocm"},
        dict(os.environ),
        [0],
        {},
        "org/model",
        str(tmp_path / "model.gguf"),
        1234,
        None,
    )
    assert (HIPBLASLT in env) is kept
    assert _kept(env)
