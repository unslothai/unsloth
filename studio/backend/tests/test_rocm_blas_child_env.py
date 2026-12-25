# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A hipBLASLt folder set for PyTorch must not reach the ggml engines, which bring their own hipBLASLt."""

import pytest

from utils.rocm_blas_env import HIPBLASLT_LIBPATH_ENV, strip_torch_blas_env


def _chat(binary):
    from core.inference.llama_cpp import LlamaCppBackend
    return LlamaCppBackend._llama_server_env_for_binary(binary)


def _dictation(binary):
    from core.inference import stt_ggml_sidecar
    return stt_ggml_sidecar._whisper_server_child_env(binary)


def _images(binary):
    from core.inference import sd_cpp_engine
    return sd_cpp_engine.runtime_env(binary)


@pytest.mark.parametrize("child_env", [_chat, _dictation, _images])
def test_engine_env_has_no_torch_hipblaslt_folder(child_env, tmp_path, monkeypatch):
    binary = tmp_path / "engine"
    binary.write_text("")
    monkeypatch.setenv(HIPBLASLT_LIBPATH_ENV, "/torch/hipblaslt/library")
    monkeypatch.setenv("ROCM_UNRELATED_SETTING", "kept")
    env = child_env(str(binary))
    assert HIPBLASLT_LIBPATH_ENV not in env
    assert env["ROCM_UNRELATED_SETTING"] == "kept"


def test_strip_reports_whether_it_removed_something():
    env = {HIPBLASLT_LIBPATH_ENV: "/x", "A": "1"}
    assert strip_torch_blas_env(env) and env == {"A": "1"}
    assert not strip_torch_blas_env(env)
