# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from core.inference import brief_tools, tools
from routes.inference import _build_tool_action_nudge
from utils.models.model_config import extract_model_size_b, extract_model_total_size_b


@pytest.mark.parametrize(
    "model_name,active,total",
    [
        # Mixture-of-experts names.
        ("26B-A4B", 4.0, 26.0),
        ("30B-A3B", 3.0, 30.0),
        ("235B-A22B", 22.0, 235.0),
        ("unsloth/gemma-4-26B-A4B-it", 4.0, 26.0),
        ("Qwen3-30B-A3B-Instruct", 3.0, 30.0),
        ("Qwen3-30B-A3B-GGUF/Q4_K_M", 3.0, 30.0),
        ("qwen3-235b-a22b", 22.0, 235.0),
        ("small-4B-A1B", 1.0, 4.0),
        ("small-800M-A100M", 0.1, 0.8),
        ("model-7.5B-A1.5B", 1.5, 7.5),
        ("model-9.5B-A2B", 2.0, 9.5),
        # Existing behavior for Mixtral-style names is unchanged: no size is parsed.
        ("Mixtral-8x7B-Instruct-v0.1", None, None),
        ("Mixtral-8x22B-Instruct-v0.1", None, None),
        # Dense, decimal, million-scale and effective-size names.
        ("Qwen3-4B-GGUF", 4.0, 4.0),
        ("Qwen2.5-1.5B", 1.5, 1.5),
        ("model-7.5B", 7.5, 7.5),
        ("model-500M", 0.5, 0.5),
        ("Gemma-E4B", 4.0, 4.0),
        # Unknown or incomplete sizes.
        ("unknown-A3B", 3.0, 3.0),
        ("unknown", None, None),
        ("", None, None),
    ],
)
def test_total_size_preserves_existing_active_size(model_name, active, total):
    assert extract_model_size_b(model_name) == active
    assert extract_model_total_size_b(model_name) == total


@pytest.mark.parametrize(
    "model_name,budget",
    [
        ("unsloth/gemma-4-26B-A4B-it-qat-GGUF", 6000),
        ("Qwen3-30B-A3B-Instruct", 6000),
        ("Qwen3-235B-A22B", 6000),
        ("model-9B-A2B", 6000),
        ("model-9.5B-A2B", 6000),
        ("model-8B-A2B", 1200),
        ("model-7.5B-A1.5B", 1200),
        ("small-4B-A1B", 1200),
        ("small-800M-A100M", 1200),
        ("Qwen3-4B-GGUF", 1200),
        ("Qwen2.5-1.5B", 1200),
        ("model-7.5B", 1200),
        ("model-500M", 1200),
        ("gemma-4-31B-it-GGUF", 6000),
        ("Mixtral-8x7B-Instruct-v0.1", 6000),
        ("unknown-A3B", 1200),
        ("Gemma-E4B", 1200),
        ("unknown", 6000),
        ("", 6000),
    ],
)
@pytest.mark.parametrize("note_length", [1200, 1201, 6000, 6001])
def test_mcp_notes_budget_uses_moe_total_size(monkeypatch, model_name, budget, note_length):
    # The budget includes the server-name prefix of each note.
    text = "x" * (note_length - len("- server: "))
    monkeypatch.setattr(tools, "current_account_id", lambda: "account")
    monkeypatch.setattr(tools, "_MCP_SERVER_NOTES", {("account", "test"): ("server", text)})
    specs = [{"function": {"name": "mcp__test__tool"}}]

    output = _build_tool_action_nudge(tools = specs, model_name = model_name)
    assert (text in output) == (note_length <= budget)


@pytest.mark.parametrize("model_name", ["Qwen3-30B-A3B-GGUF", "Qwen3-4B-GGUF", "unknown"])
@pytest.mark.parametrize("note_length,kept", [(1200, True), (1201, False)])
def test_brief_mode_keeps_compact_mcp_budget(monkeypatch, model_name, note_length, kept):
    text = "x" * (note_length - len("- server: "))
    monkeypatch.setattr(tools, "current_account_id", lambda: "account")
    monkeypatch.setattr(tools, "_MCP_SERVER_NOTES", {("account", "test"): ("server", text)})
    specs = [
        {"function": {"name": "mcp__test__tool"}},
        {"function": {"name": "web_search", "description": brief_tools.SHORT["web_search"]}},
    ]
    assert brief_tools.in_few_words(specs)

    output = _build_tool_action_nudge(tools = specs, model_name = model_name)
    assert (text in output) == kept


@pytest.mark.parametrize("model_name", ["Qwen3-4B-GGUF", "small-4B-A1B", "Qwen3-30B-A3B"])
def test_other_tool_prompts_keep_existing_compaction(monkeypatch, model_name):
    from routes import inference

    seen = []
    original = inference._skill_tool_tip

    def record(*args, **kwargs):
        seen.append(kwargs["compact"])
        return original(*args, **kwargs)

    monkeypatch.setattr(inference, "_skill_tool_tip", record)
    text = "x" * 1300
    monkeypatch.setattr(tools, "current_account_id", lambda: "account")
    monkeypatch.setattr(tools, "_MCP_SERVER_NOTES", {("account", "test"): ("server", text)})
    specs = [
        {"function": {"name": "mcp__test__tool"}},
        {"function": {"name": "read_skill"}},
    ]

    output = _build_tool_action_nudge(tools = specs, model_name = model_name)
    assert seen == [True]
    assert (text in output) == (model_name == "Qwen3-30B-A3B")
