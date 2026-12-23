# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""With auto-compaction on, a tool result may cross the compaction threshold (#25533).

Reported at a 256K window, auto-compact at 75% (192K) and Max output tokens: just under the
threshold, earlier tool calls came back as `<N chars of arguments you sent, elided to save
room; ...>` while 64K tokens of the window were still free. The result budget kept the prompt
under `prompt_budget`'s quarter-window reply reserve, so the rescue elided completed calls
instead of letting the result land and the next fit compact the history. The threshold is
where compaction starts, so a result may now use the window up to the reply floor, the same
room the pre-execution gate admits and compaction-off already prices to (#13784).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)
_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from core.inference import tools as tools_module  # noqa: E402
from core.inference.context_window import _reply_floor  # noqa: E402
from test_no_progress_tool_results import (  # noqa: E402
    _WEB_SEARCH_TOOL,
    _done,
    _make_backend,
    _sse,
)

_CTX = 160_000
# Prompt budget with Max output tokens: the quarter reserve leaves 120K, the 75% threshold.
_THRESHOLD = _CTX - _CTX // 4
_PYTHON_TOOL = "python"
# The size from the report: 1668 chars of arguments elided.
_CODE = "import json\n" + "rows.append({'k': 1})\n" * 75


def _tool(name):
    return {**_WEB_SEARCH_TOOL, "function": {**_WEB_SEARCH_TOOL["function"], "name": name}}


def _call(
    name,
    arguments,
    call_id = "call_0",
):
    return _sse(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": call_id,
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ]
        }
    )


def _run(
    monkeypatch,
    *,
    spent,
    output,
    messages = None,
    max_tokens = _CTX,
):
    received: list[object] = []
    payloads: list[dict] = []

    def _execute(_name, _args, **kwargs):
        budget = kwargs.get("result_budget_tokens")
        received.append(budget)
        token = tools_module._REQUEST_RESULT_BUDGET.set(budget)
        try:
            return tools_module._fit_result_to_room(output, _PYTHON_TOOL)
        finally:
            tools_module._REQUEST_RESULT_BUDGET.reset(token)

    backend = _make_backend(
        monkeypatch,
        [
            [_call(_PYTHON_TOOL, {"code": "print(len(rows))"}, "call_new"), _done()],
            [_sse({"content": "Done."}), _done()],
        ],
        payloads,
    )
    backend._effective_context_length = _CTX
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *_a, **_k: spent)
    monkeypatch.setattr("core.inference.tools.execute_tool", _execute)

    events = list(
        backend.generate_chat_completion_with_tools(
            messages = messages or [{"role": "user", "content": "Run the script"}],
            tools = [_WEB_SEARCH_TOOL, _tool(_PYTHON_TOOL)],
            max_tool_iterations = 4,
            max_tokens = max_tokens,
            context_overflow = "truncate_oldest",
        )
    )
    results = [e.get("result", "") for e in events if e.get("type") == "tool_end"]
    assert received, "the tool never ran"
    return received[0], results, payloads


def _floor_budget(spent):
    return int((_CTX - _reply_floor(_CTX)) * 0.99) - spent


def test_a_result_below_the_threshold_may_cross_it(monkeypatch):
    # 2K tokens under the threshold, a ~3K-token result: main cut it to 800 tokens.
    spent = _THRESHOLD - 2_000
    output = "x = 1  # value\n" * 800
    budget, results, _ = _run(monkeypatch, spent = spent, output = output)

    assert budget == _floor_budget(spent)
    assert results and output in results[0]
    assert "no context room left" not in results[0]


def test_a_prompt_at_the_threshold_keeps_earlier_tool_arguments(monkeypatch):
    # The reported symptom: one step short of compaction, a finished call's code is elided.
    history = [
        {"role": "user", "content": "Build the table"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_old",
                    "type": "function",
                    "function": {"name": _PYTHON_TOOL, "arguments": json.dumps({"code": _CODE})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_old", "content": "table built"},
        {"role": "user", "content": "Now count the rows"},
    ]
    spent = _THRESHOLD - 500
    budget, results, payloads = _run(monkeypatch, spent = spent, output = "75", messages = history)

    assert budget == _floor_budget(spent)
    assert results == ["75"]
    sent = payloads[-1]["messages"]
    old = next(
        call["function"]["arguments"]
        for message in sent
        for call in message.get("tool_calls") or ()
        if call["id"] == "call_old"
    )
    assert json.loads(old) == {"code": _CODE}


def test_a_smaller_output_cap_still_bounds_the_result(monkeypatch):
    # min() keeps the caller's cap when it is below the reply floor, as with compaction off.
    spent = _THRESHOLD - 5_000
    budget, _, _ = _run(monkeypatch, spent = spent, output = "ok", max_tokens = 4096)

    assert budget == int((_CTX - 4096) * 0.99) - spent


def test_a_checkpoint_reset_compacts_instead_of_eliding_arguments(monkeypatch):
    # Where the next fit can reset, the reset prices the room; main elided the finished call first.
    from core.inference import llama_cpp

    payloads: list[dict] = []
    backend = _make_backend(
        monkeypatch,
        [
            [_call(_PYTHON_TOOL, {"code": "print(len(rows))"}, "call_new"), _done()],
            [_sse({"content": "Done."}), _done()],
        ],
        payloads,
    )
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: True)
    monkeypatch.setattr(llama_cpp, "_archive_is_degraded", lambda: False)
    monkeypatch.setattr(
        llama_cpp,
        "_archive_and_recall",
        lambda messages, *_a, **_k: dict(conversation = messages, counts = {}, recalled = False),
    )

    def count(messages, *_a, **_k):
        return sum(
            len(str(message.get("content") or ""))
            + sum(len(call["function"]["arguments"]) for call in message.get("tool_calls") or ())
            for message in messages
        )

    monkeypatch.setattr(backend, "count_chat_tokens", count)
    monkeypatch.setattr("core.inference.tools.execute_tool", lambda *_a, **_k: "75")
    old_call = {"name": _PYTHON_TOOL, "arguments": json.dumps({"code": _CODE})}
    history = [
        {"role": "user", "content": "Build the table"},
        {"role": "assistant", "content": "x" * 1240},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_old", "type": "function", "function": old_call}],
        },
        {"role": "tool", "tool_call_id": "call_old", "content": "table built"},
        {"role": "user", "content": "Now count the rows"},
    ]
    # Just under the 3072-token threshold of the default 4096 window.
    assert 2950 < count(history) < 3072

    list(
        backend.generate_chat_completion_with_tools(
            messages = history,
            tools = [_WEB_SEARCH_TOOL, _tool(_PYTHON_TOOL)],
            thread_id = "threshold",
            max_tool_iterations = 3,
            context_overflow = "truncate_oldest",
            context_policy = "checkpoint",
        )
    )

    sent = payloads[-1]["messages"]
    assert "elided to save room" not in json.dumps(sent)
    assert any(
        call["function"]["arguments"] == old_call["arguments"]
        for message in sent
        for call in message.get("tool_calls") or ()
    )
