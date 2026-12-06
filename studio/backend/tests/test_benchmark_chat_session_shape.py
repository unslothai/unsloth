# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Benchmarks page's chat session asks the backend for chat's own tool nudge and tools."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import tools as studio_tools
from routes import benchmarks as benchmarks_routes
from routes.inference import _build_tool_action_nudge


def _client():
    app = FastAPI()
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.include_router(benchmarks_routes.router, prefix = "/api/benchmarks")
    return TestClient(app)


def test_session_shape_is_chats_default_tools_and_their_nudge_for_the_model():
    expected = [
        studio_tools.WEB_SEARCH_TOOL,
        studio_tools.PYTHON_TOOL,
        studio_tools.TERMINAL_TOOL,
        studio_tools.EDIT_FILE_TOOL,
    ]
    for model in ("unsloth/Qwen4-35B-A3B-GGUF", "unsloth/Llama-3.3-70B-Instruct-GGUF"):
        body = _client().get("/api/benchmarks/session", params = {"model": model}).json()
        assert body["tools"] == expected
        assert body["nudge"] == _build_tool_action_nudge(tools = expected, model_name = model)
    # The nudge follows chat's size rule: a small (or small-active) name gets the short web tip.
    small = (
        _client().get("/api/benchmarks/session", params = {"model": "unsloth/Qwen3-4B-GGUF"}).json()
    )
    assert "do not repeat the same search query" in small["nudge"]
    assert "fetch its full content" not in small["nudge"]


def test_served_kv_reports_what_llama_server_runs_even_without_a_studio_flag():
    from types import SimpleNamespace

    from routes.inference import _served_cache_type_kv

    def backend(pair, loaded = True):
        return SimpleNamespace(is_loaded = loaded, is_diffusion = False, _effective_cache_types = pair)

    assert _served_cache_type_kv(backend(("f16", "f16"))) == "f16"
    assert _served_cache_type_kv(backend(("q8_0", "q8_0"))) == "q8_0"
    assert _served_cache_type_kv(backend(("q8_0", "f16"))) == "q8_0/f16"
    assert _served_cache_type_kv(backend(("f16", "f16"), loaded = False)) is None
