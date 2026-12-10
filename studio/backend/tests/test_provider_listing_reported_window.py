# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A self-hosted server's model listing reports the window it serves, which sizes Max Tokens."""

import asyncio

from models.providers import ProviderModelsRequest
from routes import providers as providers_route


def _list(monkeypatch, provider_type: str, entries: list[dict]):
    class _FakeClient:
        def __init__(self, **_kwargs):
            pass

        async def list_models(self):
            return entries

        async def close(self):
            return None

    monkeypatch.setattr(providers_route, "ExternalProviderClient", _FakeClient)
    monkeypatch.setattr(providers_route, "resolve_provider_api_key_or_400", lambda *a, **k: "")
    monkeypatch.setattr(providers_route, "validate_provider_base_url", lambda url: url)
    payload = ProviderModelsRequest(
        provider_type = provider_type, base_url = "http://127.0.0.1:8000/v1"
    )
    result = asyncio.new_event_loop().run_until_complete(
        providers_route.list_provider_models(payload, "tester", False)
    )
    return {m.id: m.context_length for m in result}


def test_vllm_reports_max_model_len(monkeypatch):
    listed = _list(
        monkeypatch,
        "vllm",
        [
            {"id": "Qwen/Qwen3-32B", "object": "model", "max_model_len": 120000},
            # A LoRA adapter serves at its base model's window.
            {"id": "my-lora", "parent": "Qwen/Qwen3-32B", "max_model_len": None},
        ],
    )
    assert listed == {"Qwen/Qwen3-32B": 120000, "my-lora": 120000}


def test_llama_server_reports_n_ctx_not_n_ctx_train(monkeypatch):
    listed = _list(
        monkeypatch,
        "llama_cpp",
        [{"id": "model.gguf", "meta": {"n_ctx": 65536, "n_ctx_train": 262144}}],
    )
    assert listed == {"model.gguf": 65536}


def test_served_window_wins_over_a_listed_context_length(monkeypatch):
    listed = _list(
        monkeypatch,
        "custom",
        [
            {"id": "served", "max_model_len": 32000, "context_length": 128000},
            {"id": "gateway", "context_length": 128000},
            {"id": "unknown"},
        ],
    )
    assert listed == {"served": 32000, "gateway": 128000, "unknown": None}


def test_remote_unsloth_reports_its_loaded_context_length(monkeypatch):
    listed = _list(
        monkeypatch,
        "unsloth_studio",
        [
            {"id": "unsloth/Qwen3.5-9B-GGUF", "loaded": True, "context_length": 120000},
            {"id": "unsloth/gemma-4-E2B-it-GGUF", "loaded": False},
        ],
    )
    assert listed == {"unsloth/Qwen3.5-9B-GGUF": 120000, "unsloth/gemma-4-E2B-it-GGUF": None}
