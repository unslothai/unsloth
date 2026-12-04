# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""get_context_usage lets the model read how full its own context window is (#21421).

The model had no way to see its window filling up, so it could not decide on its own to wrap up
or summarise before compaction removed older turns. The tool is opt-in by name, never asks for
approval, and reports the prompt count the tool loop itself measured.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)
_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from core.inference import tools as tools_module  # noqa: E402
from core.inference.context_usage_tool import (  # noqa: E402
    CONTEXT_USAGE_TOOL,
    CONTEXT_USAGE_TOOL_NAME,
    context_status,
    context_usage_report,
)
from test_no_progress_tool_results import (  # noqa: E402
    _WEB_SEARCH_TOOL,
    _done,
    _make_backend,
    _sse,
)


def _usage(
    used,
    window = 10_000,
    **extra,
):
    return {"context_window": window, "tokens_used": used, **extra}


# ── the report ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "used, status",
    [
        (0, "healthy"),
        (5_999, "healthy"),
        (6_000, "warning"),
        (7_999, "warning"),
        (8_000, "critical"),
        (9_999, "critical"),
        (10_000, "overflow"),
        (12_500, "overflow"),
    ],
)
def test_the_status_follows_the_issue_thresholds(used, status):
    report = json.loads(context_usage_report(_usage(used)))

    assert report["status"] == status
    assert report["tokens_used"] == used
    assert report["tokens_remaining"] == max(0, 10_000 - used)
    assert report["percent_used"] == round(used / 100, 1)
    assert report["recommendation"]


def test_the_figures_the_loop_passed_are_reported():
    report = json.loads(
        context_usage_report(
            _usage(
                3_000,
                exact = True,
                messages = 7,
                auto_compaction = True,
                compaction = "checkpoint",
            ),
            archived = True,
        )
    )

    assert report == {
        "context_window_tokens": 10_000,
        "tokens_used": 3_000,
        "tokens_remaining": 7_000,
        "percent_used": 30.0,
        "status": "healthy",
        "warning_at_percent": 60.0,
        "critical_at_percent": 80.0,
        "recommendation": report["recommendation"],
        "message_count": 7,
        "auto_compaction": True,
        "compaction": "checkpoint",
        "earlier_turns_archived": True,
    }


def test_an_estimate_says_so_and_compaction_off_names_no_policy():
    report = json.loads(
        context_usage_report(_usage(100, exact = False, auto_compaction = False, compaction = "rolling"))
    )

    assert report["estimated"] is True
    assert report["auto_compaction"] is False
    assert "compaction" not in report


@pytest.mark.parametrize(
    "threshold, critical",
    [
        (0.9, 90.0),
        (90, 90.0),  # a model that writes a percentage
        (0.1, 25.0),  # clamped, or warning would start below zero
        (1.5, 25.0),  # read as 1.5%, then clamped
        (150, 80.0),  # neither a share nor a percentage
        (True, 80.0),  # bool is an int
        ("0.5", 80.0),
        (None, 80.0),
    ],
)
def test_the_threshold_argument_moves_the_bands(threshold, critical):
    report = json.loads(context_usage_report(_usage(5_000), {"threshold": threshold}))

    assert report["critical_at_percent"] == critical
    assert report["warning_at_percent"] == round(critical - 20.0, 1)
    assert report["status"] == context_status(0.5, critical / 100)


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {},
        {"context_window": 0, "tokens_used": 10},
        {"context_window": 4096},
        {"context_window": 4096, "tokens_used": -1},
        {"context_window": True, "tokens_used": 1},
        {"context_window": "4096", "tokens_used": 1},
    ],
)
def test_an_unmeasured_request_is_an_error_not_made_up_figures(usage):
    result = context_usage_report(usage)

    assert result.startswith("Error:")
    assert "not measured" in result


# ── dispatch and policy ──────────────────────────────────────


def test_execute_tool_answers_from_the_usage_it_was_handed(monkeypatch):
    monkeypatch.setattr(tools_module, "_thread_has_archive", lambda thread_id: False)

    report = json.loads(
        tools_module.execute_tool(
            CONTEXT_USAGE_TOOL_NAME,
            {},
            thread_id = "thread-1",
            context_usage = _usage(8_500),
        )
    )

    assert report["status"] == "critical"
    assert report["earlier_turns_archived"] is False


def test_execute_tool_without_usage_does_not_read_the_archive(monkeypatch):
    def _boom(_thread_id):
        raise AssertionError("no figures to report, so nothing to add")

    monkeypatch.setattr(tools_module, "_thread_has_archive", _boom)

    assert tools_module.execute_tool(CONTEXT_USAGE_TOOL_NAME, {}, thread_id = "t").startswith(
        "Error:"
    )


def test_the_tool_never_asks_for_approval():
    assert tools_module.never_needs_approval(CONTEXT_USAGE_TOOL_NAME)
    assert tools_module.is_always_safe_tool(CONTEXT_USAGE_TOOL_NAME)


def test_the_schema_takes_no_required_arguments():
    function = CONTEXT_USAGE_TOOL["function"]

    assert function["name"] == CONTEXT_USAGE_TOOL_NAME
    assert "required" not in function["parameters"]
    assert CONTEXT_USAGE_TOOL not in tools_module.ALL_TOOLS


# ── the catalog ──────────────────────────────────────────────


def _payload(enabled_tools):
    return SimpleNamespace(
        enabled_tools = enabled_tools,
        rag_scope = None,
        thread_id = None,
        bypass_permissions = True,
        deep_research_armed = None,
    )


def _catalog_names(
    monkeypatch,
    enabled_tools,
    tools_on = True,
):
    import asyncio

    from routes import inference as routes_inference

    monkeypatch.setattr(routes_inference, "_enabled_agent_skills", lambda: [])
    monkeypatch.setattr(routes_inference, "_thread_has_conversation_archive", lambda _t: False)
    tools = asyncio.run(
        routes_inference._select_request_tools(
            _payload(enabled_tools),
            tools_on = tools_on,
            mcp_allowed = False,
            ui_events = False,
        )
    )
    return [tool["function"]["name"] for tool in tools]


def test_the_catalog_offers_it_only_when_asked_for_by_name(monkeypatch):
    assert CONTEXT_USAGE_TOOL_NAME in _catalog_names(
        monkeypatch, ["web_search", CONTEXT_USAGE_TOOL_NAME]
    )
    assert CONTEXT_USAGE_TOOL_NAME not in _catalog_names(monkeypatch, ["web_search"])
    # The default catalog (no allow-list) is unchanged.
    assert CONTEXT_USAGE_TOOL_NAME not in _catalog_names(monkeypatch, None)
    assert CONTEXT_USAGE_TOOL_NAME not in _catalog_names(
        monkeypatch, [CONTEXT_USAGE_TOOL_NAME], tools_on = False
    )


# ── the GGUF tool loop ───────────────────────────────────────


def _usage_call():
    return _sse(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_0",
                    "function": {"name": CONTEXT_USAGE_TOOL_NAME, "arguments": "{}"},
                }
            ]
        }
    )


@pytest.mark.parametrize(
    "context_overflow, auto", [("truncate_oldest", True), (None, False), ("error", False)]
)
def test_the_gguf_loop_hands_over_its_own_prompt_count(monkeypatch, context_overflow, auto):
    received: list[dict] = []

    def _execute(name, arguments, **kwargs):
        received.append(kwargs.get("context_usage"))
        return context_usage_report(kwargs.get("context_usage"), arguments)

    payloads: list[dict] = []
    backend = _make_backend(
        monkeypatch,
        [[_usage_call(), _done()], [_sse({"content": "Plenty left."}), _done()]],
        payloads,
    )
    backend._effective_context_length = 32_768
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *_a, **_k: 21_000)
    monkeypatch.setattr("core.inference.tools.execute_tool", _execute)

    events = list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "How full is your context?"}],
            tools = [_WEB_SEARCH_TOOL, CONTEXT_USAGE_TOOL],
            max_tool_iterations = 4,
            context_overflow = context_overflow,
        )
    )

    usage = received[0]
    assert usage["context_window"] == 32_768
    assert usage["tokens_used"] == 21_000
    assert usage["exact"] is True
    assert usage["auto_compaction"] is auto
    assert usage["messages"] >= 2
    result = next(e["result"] for e in events if e.get("type") == "tool_end")
    assert json.loads(result)["status"] == "warning"
    # The model reads the report on its next pass.
    replayed = [m for m in payloads[-1]["messages"] if m.get("role") == "tool"]
    assert replayed and '"status": "warning"' in replayed[-1]["content"]


def test_other_tools_are_not_handed_the_usage(monkeypatch):
    received: list[object] = []

    def _execute(name, arguments, **kwargs):
        received.append(kwargs.get("context_usage", "absent"))
        return "ok"

    backend = _make_backend(
        monkeypatch,
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_0",
                                "function": {
                                    "name": "web_search",
                                    "arguments": json.dumps({"query": "x"}),
                                },
                            }
                        ]
                    }
                ),
                _done(),
            ],
            [_sse({"content": "Done."}), _done()],
        ],
        [],
    )
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *_a, **_k: 100)
    monkeypatch.setattr("core.inference.tools.execute_tool", _execute)

    list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "search"}],
            tools = [_WEB_SEARCH_TOOL, CONTEXT_USAGE_TOOL],
            max_tool_iterations = 4,
        )
    )

    assert received == ["absent"]
