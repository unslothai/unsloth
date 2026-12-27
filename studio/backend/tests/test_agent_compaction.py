# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.inference import checkpoint
from core.inference.context_window import estimate_messages_tokens_conservative


def history(cycles):
    requests = [
        "Rebuild the index without changing public APIs.",
        "Keep the tests offline.",
        "Use port 8080.",
        "Correction: use port 9001.",
        "Pending: fix src/index.py after the ValueError.",
    ]
    messages = [{"role": "system", "content": "Be concise."}]
    for request in requests:
        messages.extend(
            [{"role": "user", "content": request}, {"role": "assistant", "content": "OK"}]
        )
    tasks = "review test build inspect format debug package validate deploy explain".split()
    for cycle in range(cycles):
        for task in tasks:
            messages.extend(
                [
                    {"role": "user", "content": f"{task} module {chr(65 + cycle)}"},
                    {"role": "assistant", "content": "intermediate output " * 100},
                ]
            )
        messages.extend(
            [
                {"role": "user", "content": "Check the error"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": f"c{cycle}",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": f"c{cycle}", "content": "src/index.py ValueError"},
                {"role": "assistant", "content": "Confirmed."},
                {"role": "user", "content": "What remains?"},
            ]
        )
        messages.append({"role": "assistant", "content": "One fix remains."})
    return messages[:-1]


@pytest.mark.parametrize("cycles", [1, 2, 5, 10, 20])
def test_repeated_checkpoints_keep_correction_and_pending_work(cycles):
    boundary = 0
    for cycle in range(1, cycles + 1):
        messages = history(cycle)
        fitted, report = checkpoint.fit_checkpoint_context(
            messages,
            context_length = 4096,
            max_tokens = 512,
            count_tokens = estimate_messages_tokens_conservative,
            can_reset = True,
            sticky_dropped = boundary,
        )
        assert report["checkpoint_started"] and report["fits"]
        boundary = report["dropped_messages"]
        items = checkpoint._block_items(fitted[0]["content"])
        required = [messages[i]["content"] for i in (1, 3, 7, 9)]
        assert required == [item for item in items if item in required]
        assert "search_conversation" in fitted[0]["content"]
        assert fitted[-5:] == messages[-5:]


def test_compact_route_is_explicit_bounded_and_references_client_history(monkeypatch):
    from routes import inference

    app = FastAPI()
    app.include_router(inference.router, prefix = "/v1")
    app.dependency_overrides[inference.get_current_subject] = lambda: "tester"
    monkeypatch.setattr(inference, "_monitor_context_length", lambda: 4096)
    messages = history(2)
    with TestClient(app) as client:

        def compact(rows, preserve = ()):
            return client.post(
                "/v1/chat/compact",
                json = {
                    "messages": rows,
                    "context_length": 32768,
                    "max_tokens": 512,
                    "preserve_indices": preserve,
                },
            )

        result = compact(messages)
        assert result.status_code == 200, result.text
        data = result.json()
        assert data["context_length"] == 4096
        assert data["estimated_tokens_after"] <= 3584 < data["estimated_tokens_before"]
        assert "search_conversation" not in data["messages"][0]["content"]
        assert data["messages"][-5:] == messages[-5:]
        assert data["source_indices"][-5:] == list(range(len(messages) - 5, len(messages)))
        assert set(data["omitted_indices"]) == set(range(len(messages))) - set(
            data["source_indices"]
        )
        assert compact(data["messages"]).json()["messages"] == data["messages"]
        assert compact([{"role": "user", "content": "large " * 10000}]).status_code == 422
        calls = [
            {"id": key, "type": "function", "function": {"name": "search", "arguments": "{}"}}
            for key in ("a", "b")
        ]
        exchange = [
            {
                "role": "assistant",
                "tool_calls": calls,
                "reasoning_content": "Check the final announcement.",
            },
            {"role": "tool", "tool_call_id": "a", "content": "Preliminary winner North Street."},
            {
                "role": "tool",
                "tool_call_id": "b",
                "content": "Best Duo correction: Mira and Sol. Source ID 9.",
            },
        ]
        rows = messages[:2] + exchange + messages[2:]
        pinned = compact(rows, [4]).json()
        first = pinned["source_indices"].index(2)
        assert pinned["messages"][first : first + 3] == exchange
        assert "Mira and Sol" not in pinned["messages"][0]["content"]
        assert compact(rows, [-1]).status_code == 422
        rows[4]["content"] *= 2000
        assert compact(rows, [4]).status_code == 422


def test_later_override_outranks_an_older_correction():
    requests = [
        "Design the app",
        "Make the UI polished",
        "Correction: use port 9000",
        "Use port 9001 instead",
        "Build the scheduler",
        "Write unit tests",
        "Generate a report",
        "Prepare release notes",
        "Draft a changelog",
    ]
    items = checkpoint.carried_forward_items(
        [{"role": "user", "content": text} for text in requests]
    )
    assert requests[3] in items


@pytest.mark.parametrize("role", ["system", "developer"])
def test_pinned_instruction_survives_compaction_verbatim(role):
    messages = [
        {"role": role, "content": "Always reply in English.  "},
        {"role": "user", "content": "Summarize this."},
        {"role": "assistant", "content": "example " * 5000},
        {"role": "user", "content": "Continue."},
    ]
    result = checkpoint.compact_client_history(messages, 4096, 512, [0])
    assert result["messages"] == [messages[0], messages[-1]]
    assert result["source_indices"] == [0, 3]


def test_shortened_tool_result_keeps_error_in_tool_role_and_points_to_original():
    messages = history(1)
    error = "src/index.py:9 ValueError: missing key"
    messages[-3]["content"] = "log " * 5000 + error
    result = checkpoint.compact_client_history(messages, 4096, 512)
    fitted = result["messages"]
    assert fitted[-3]["role"] == "tool" and fitted[-3]["content"].endswith(error)
    assert fitted[-3]["tool_call_id"] == fitted[-4]["tool_calls"][0]["id"]
    assert error not in fitted[0]["content"]
    assert len(messages[result["source_indices"][-3]]["content"]) > 20000


def test_client_recompaction_keeps_latest_correction_and_original_constraints():
    messages = history(1)
    constraints = [messages[i]["content"] for i in (1, 3, 9)]
    change = "Correction: use port 9010."
    for cycle in range(20):
        fitted = checkpoint.compact_client_history(messages, 4096, 512)["messages"]
        items = checkpoint._block_items(fitted[0]["content"])
        assert all(item in items for item in constraints)
        if cycle:
            assert [item for item in items if item.startswith("Correction:")][-1] == change
        messages = fitted + [{"role": "assistant", "content": "OK"}]
        if not cycle:
            messages.extend(
                [{"role": "user", "content": change}, {"role": "assistant", "content": "OK"}]
            )
        messages.extend(history(cycle + 2)[-25:])
