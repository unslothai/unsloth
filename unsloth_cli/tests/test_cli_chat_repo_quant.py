# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import types

import pytest
import typer

from unsloth_cli import _inference as inference


@pytest.fixture
def resolved(monkeypatch):
    calls: list[dict] = []

    class _ModelConfig:
        @classmethod
        def from_identifier(cls, **kwargs):
            calls.append(kwargs)
            return object()

    models = types.ModuleType("utils.models")
    models.ModelConfig = _ModelConfig
    monkeypatch.setitem(sys.modules, "utils", types.ModuleType("utils"))
    monkeypatch.setitem(sys.modules, "utils.models", models)
    monkeypatch.setattr(inference, "ensure_studio_backend_path", lambda: None)

    def resolve(model):
        inference.resolve_model_config(model, hf_token = None)
        return calls[-1]["model_id"], calls[-1].get("gguf_variant")

    return resolve


def test_repo_quant_loads_that_quant_without_a_server(resolved):
    assert resolved("unsloth/SmolLM2-135M-Instruct-GGUF:Q8_0") == (
        "unsloth/SmolLM2-135M-Instruct-GGUF",
        "Q8_0",
    )


@pytest.mark.parametrize(
    "model",
    [
        "unsloth/SmolLM2-135M-Instruct-GGUF",
        "/models/run:1",
        "C:\\models\\run",
        "ollama/llama3:latest",
        "ollama-manifest:/root/.ollama/models/manifests/registry.ollama.ai/library/llama3/latest",
    ],
)
def test_ids_that_are_not_repo_quant_pass_through(resolved, model):
    assert resolved(model) == (model, None)


def test_missing_quant_is_a_clean_error(resolved, monkeypatch, capsys):
    def missing(**kwargs):
        raise ValueError(
            f"GGUF variant '{kwargs['gguf_variant']}' not found in {kwargs['model_id']}."
        )

    monkeypatch.setattr(sys.modules["utils.models"].ModelConfig, "from_identifier", missing)

    with pytest.raises(typer.Exit) as exit_info:
        resolved("unsloth/SmolLM2-135M-Instruct-GGUF:Q9_X")

    assert exit_info.value.exit_code == 1
    assert "GGUF variant 'Q9_X' not found" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason = "':' is not allowed in Windows file names")
def test_local_folder_with_a_colon_is_not_split(resolved, tmp_path, monkeypatch):
    (tmp_path / "run:2").mkdir()
    monkeypatch.chdir(tmp_path)

    assert resolved("run:2") == ("run:2", None)
