# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

from core.inference import brief_tools, skills, tools
from routes import inference
from utils.models.model_config import extract_model_size_b, extract_model_total_size_b

MCP_TOOL = {"function": {"name": "mcp__test__tool"}}


@pytest.mark.parametrize(
    "model_name,active,total",
    [
        ("unsloth/gemma-4-26B-A4B-it", 4.0, 26.0),
        ("Qwen3-30B-A3B-GGUF/Q4_K_M", 3.0, 30.0),
        ("Qwen4_35B_A3B_Q4", 3.0, 35.0),
        ("qwen3-235b-a22b", 22.0, 235.0),
        ("small-800M-A100M", 0.1, 0.8),
        ("model-7.5B-A1.5B", 1.5, 7.5),
        ("unknown-A3B", 3.0, 3.0),
        ("Mixtral-8x7B-Instruct-v0.1", None, None),
        ("Qwen2.5-1.5B", 1.5, 1.5),
        ("model-500M", 0.5, 0.5),
        ("Gemma-E4B", 4.0, 4.0),
        ("unknown", None, None),
        ("", None, None),
        (None, None, None),
    ],
)
def test_total_size_preserves_existing_active_size(model_name, active, total):
    assert extract_model_size_b(model_name) == active
    assert extract_model_total_size_b(model_name) == total


SIZES = [
    ("unsloth/gemma-4-26B-A4B-it-qat-GGUF", False),
    ("Qwen3-235B-A22B", False),
    ("model-9B-A2B", False),
    ("model-8B-A2B", True),
    ("unknown-A3B", True),
    ("Qwen3-4B-GGUF", True),
    ("Gemma-E4B", True),
    ("gemma-4-31B-it-GGUF", False),
    ("unknown", False),
]


def _set_note(monkeypatch, length):
    text = "x" * (length - len("- server: "))
    monkeypatch.setattr(tools, "current_account_id", lambda: "account")
    monkeypatch.setattr(tools, "_MCP_SERVER_NOTES", {("account", "test"): ("server", text)})
    return text


@pytest.mark.parametrize("model_name,compact", SIZES)
def test_mcp_notes_budget_uses_moe_total_size(monkeypatch, model_name, compact):
    budget = tools.COMPACT_MCP_NOTES_CHARS if compact else tools.MAX_MCP_NOTES_CHARS
    for length, kept in ((budget, True), (budget + 1, False)):
        text = _set_note(monkeypatch, length)
        nudge = inference._build_tool_action_nudge(tools = [MCP_TOOL], model_name = model_name)
        assert (text in nudge) == kept


@pytest.mark.parametrize("model_name,compact", SIZES)
def test_skill_catalog_budget_uses_moe_total_size(monkeypatch, model_name, compact):
    enabled = [{"name": f"skill-{i}", "description": f"{i} " + "d" * 300} for i in range(10)]
    monkeypatch.setattr(inference, "_enabled_agent_skills", lambda: enabled)
    budget = skills.MAX_SKILL_CATALOG_BYTES if compact else skills.LARGE_SKILL_CATALOG_BYTES
    nudge = inference._build_tool_action_nudge(
        tools = [{"function": {"name": "read_skill"}}], model_name = model_name
    )
    assert skills.format_skill_catalog(enabled, budget = budget) in nudge
    assert all(skill["description"] in nudge for skill in enabled) != compact


@pytest.mark.parametrize("model_name", ["Qwen3-30B-A3B-GGUF", "unknown"])
def test_brief_mode_keeps_compact_mcp_budget(monkeypatch, model_name):
    specs = [
        MCP_TOOL,
        {"function": {"name": "web_search", "description": brief_tools.SHORT["web_search"]}},
    ]
    assert brief_tools.in_few_words(specs)
    for length, kept in ((1200, True), (1201, False)):
        text = _set_note(monkeypatch, length)
        nudge = inference._build_tool_action_nudge(tools = specs, model_name = model_name)
        assert (text in nudge) == kept
