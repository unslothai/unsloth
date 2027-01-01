# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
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
    model_config = types.ModuleType("utils.models.model_config")
    model_config.LocalModelMissingError = type("LocalModelMissingError", (Exception,), {})
    core_inference = types.ModuleType("core.inference")
    core_inference.hub_replay = types.SimpleNamespace(
        chat_load = lambda asked: contextlib.nullcontext()
    )
    parents = (types.ModuleType("utils"), types.ModuleType("core"))
    for module in (*parents, models, model_config, core_inference):
        monkeypatch.setitem(sys.modules, module.__name__, module)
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


def _hub_refuses(monkeypatch):
    def refused(**kwargs):
        raise ValueError(f"Could not read the GGUF repo '{kwargs['model_id']}' from Hugging Face.")

    monkeypatch.setattr(sys.modules["utils.models"].ModelConfig, "from_identifier", refused)


def _chat(monkeypatch, server):
    from typer.testing import CliRunner

    import unsloth_cli.commands.chat as chatmod

    class _Backend:
        def stream(self, *a, **k):
            return iter(["hi"])

        def close(self):
            pass

    attached = []

    def connect(model, **kwargs):
        attached.append(model)
        return _Backend() if server else None

    monkeypatch.delenv("HF_TOKEN", raising = False)
    monkeypatch.setattr(chatmod, "connect_studio_server", connect)
    monkeypatch.setattr(chatmod, "_compare_needs_second_model", lambda: False)
    monkeypatch.setattr(chatmod, "load_chat_backend", lambda *a, **k: _Backend())
    cli = typer.Typer()
    cli.command()(chatmod.chat)
    result = CliRunner().invoke(
        cli, ["org/Private-GGUF:Q8_0"], input = "hi\n/exit\n", catch_exceptions = False
    )
    return result, attached


def test_chat_attaches_to_a_warm_server_when_the_hub_refuses_here(resolved, monkeypatch):
    _hub_refuses(monkeypatch)

    result, attached = _chat(monkeypatch, server = True)

    assert result.exit_code == 0, result.output
    assert attached == ["org/Private-GGUF:Q8_0"]


def test_chat_without_a_server_still_reports_the_hub_refusal(resolved, monkeypatch):
    _hub_refuses(monkeypatch)

    result, attached = _chat(monkeypatch, server = False)

    assert result.exit_code == 1
    assert "Could not read the GGUF repo 'org/Private-GGUF'" in result.output
