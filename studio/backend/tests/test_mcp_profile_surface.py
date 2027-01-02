# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import re

import pytest

from mcp_server import create_studio_mcp, surface, withheld
from studio_mcp import surface as text_surface
from studio_mcp.profile import AGENT, CHAT, CallerProfile, OUTLIVES_CALL

# Chat model's per-message read budget; lower it as the surface shrinks, never raise it.
CHAT_BUDGET_CHARS = 48_000


def _texts(profile):
    tools = asyncio.run(create_studio_mcp(profile).list_tools())
    return {t.name: t.to_mcp_tool() for t in tools}


def test_chat_withholds_each_tool_by_its_facts_and_never_names_one():
    absent = set(withheld(CHAT))
    assert absent == {"plan_load", "chat", "run_recipe"} | {
        "start_training",
        "export_model",
        "cancel",
        "find_app_tools",
        "use_app_tool",
    }
    tools = _texts(CHAT)
    assert not absent & set(tools)
    # `cancel_id` and "cancel" as a verb are not the tool.
    names = "|".join(sorted(re.escape(n) for n in absent - {"chat", "cancel"}))
    named = re.compile(rf"\b({names})(\(|\b(?![_ ]?(id|ids)\b))|\b(chat|cancel)\(")
    for name, t in tools.items():
        text = json.dumps([t.description, t.inputSchema, t.outputSchema])
        assert not named.search(text) and "<<" not in text, name
        if "name one in ``model``" in (t.description or ""):
            assert "model" in t.inputSchema.get("properties", {}), name
    size = sum(
        len(json.dumps({"n": n, "d": t.description, "p": t.inputSchema})) for n, t in tools.items()
    )
    assert size <= CHAT_BUDGET_CHARS, size


def test_agent_text_still_points_at_load_model():
    tools = _texts(AGENT)
    assert 'load_model(kind="image")' in tools["generate_image"].description
    for name, t in tools.items():
        assert "<<" not in json.dumps([t.description, t.inputSchema, t.outputSchema]), name


def test_gpu_selection_is_optional_for_agents_and_hidden_from_chat():
    agent = _texts(AGENT)
    for name in ("load_model", "plan_load"):
        schema = agent[name].inputSchema
        ids = schema["properties"]["gpu_ids"]
        assert ids["type"] == "array" and ids["minItems"] == 1
        assert ids["items"] == {"type": "integer", "minimum": 0}
        assert "gpu_ids" not in schema.get("required", [])
    assert "gpu_ids" not in _texts(CHAT)["load_model"].inputSchema["properties"]


def test_a_profile_withholds_by_the_facts_tools_declare():
    narrow = CallerProfile("narrow", refused = frozenset({OUTLIVES_CALL}))
    assert surface(narrow) == surface(AGENT) - {"start_training", "export_model"}


@pytest.mark.parametrize(
    "text, tools, expected",
    [
        ("Load <<load_model: with it | on the Image page>>.", {"load_model"}, "Load with it."),
        ("Load <<load_model: with it | on the Image page>>.", set(), "Load on the Image page."),
        ("Done.<<cancel: Stop it with cancel(kind='video').>>", set(), "Done."),
        (
            "Save a .csv, .json or .parquet file<<datasets: here>>.",
            set(),
            "Save a .csv, .json or .parquet file.",
        ),
        (
            "Not known yet<<load_model: , so pass the kind>>.",
            {"load_model"},
            "Not known yet, so pass the kind.",
        ),
        ("Not known yet<<load_model: , so pass the kind>>.", set(), "Not known yet."),
    ],
)
def test_render(text, tools, expected):
    assert text_surface.render(text, tools) == expected
