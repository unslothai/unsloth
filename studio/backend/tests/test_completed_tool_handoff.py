# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import copy
import json

import pytest

from .test_no_progress_tool_results import _call, _done, _make_backend, _sse, _WEB_SEARCH_TOOL
from core.inference import checkpoint, tools


@pytest.mark.parametrize("mode", ["checkpoint", "rolling_fallback", "threadless", "page"])
def test_result_fits_after_the_old_window_has_zero_room(monkeypatch, mode):
    from core.inference import llama_cpp

    payloads = []
    backend = _make_backend(
        monkeypatch,
        [[_call("credits"), _done()], [_sse({"content": "Done."}), _done()]],
        payloads,
    )
    monkeypatch.setattr(
        llama_cpp, "_can_reset_epoch", lambda *a, **kw: mode in ("checkpoint", "page")
    )
    monkeypatch.setattr(llama_cpp, "_archive_is_degraded", lambda: False)
    monkeypatch.setattr(
        llama_cpp,
        "_archive_and_recall",
        lambda messages, *a, **kw: dict(conversation = messages, counts = {}, recalled = False),
    )
    seen = []
    output = "Evidence 9987. " * (1000 if mode == "page" else 15)

    def execute(name, args, **kwargs):
        seen.append((kwargs["conversation_budget_tokens"], kwargs["result_budget_tokens"]))
        token = tools._REQUEST_RESULT_BUDGET.set(seen[-1][1])
        try:
            body = tools._truncate_page_text(output, 800) if mode == "page" else output
            return tools._fit_result_to_room(body, name)
        finally:
            tools._REQUEST_RESULT_BUDGET.reset(token)

    def count(messages, *args, **kwargs):
        return sum(
            len(m.get("content") or "") + (62 if m.get("tool_calls") else 0) for m in messages
        )

    monkeypatch.setattr(tools, "execute_tool", execute)
    monkeypatch.setattr(backend, "count_chat_tokens", count)
    history = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "x" * 3008},
        {"role": "user", "content": "b"},
    ]
    list(
        backend.generate_chat_completion_with_tools(
            messages = history,
            tools = [_WEB_SEARCH_TOOL],
            thread_id = "receipt-test" if mode != "threadless" else None,
            max_tool_iterations = 3,
            context_overflow = "truncate_oldest",
            context_policy = "checkpoint",
        )
    )
    assert len(seen) == 1
    assert min(seen[0]) >= min(800, len(output))
    assert len(payloads) == 2
    messages = payloads[-1]["messages"]
    assert count(messages) <= 3072
    assert messages[-1]["tool_call_id"] == messages[-2]["tool_calls"][0]["id"] == "call_0"
    body = messages[-1]["content"]
    if mode == "page":
        notice = tools._PAGE_READ_ON_RE.search(body)
        assert notice and 0 < int(notice.group(2)) < len(output)
        assert body[: notice.start()] + output[int(notice.group(2)) :] == output
    else:
        assert body == output


def _pair(name, cid, result):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": name, "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": cid, "name": name, "content": result},
    ]


@pytest.mark.parametrize("prefix", ["", "It had already ended.\n"])
def test_long_command_does_not_crowd_exit_code_out_of_checkpoint(prefix):
    from core.inference import tool_tasks
    from core.inference.completed_tools import with_tool_receipts

    command = "pytest " + " ".join(f"tests/test_report_{i}.py" for i in range(20))
    task = tool_tasks.ToolTask("uid", "bg-12345678", "terminal", command, "a", "t", "t")
    task.tee("collected test item\n" * 60 + "report complete\n")
    task.state, task.exit_code = "finished", 3
    task.done.set()
    status = prefix + tool_tasks.status_text(task, 40)
    user = {"role": "user", "content": "Which errors remain?"}
    history = [
        {"role": "user", "content": "Run the report tests."},
        *_pair("background_task", "check", status),
        user,
    ]

    def count(rows):
        return len(json.dumps(rows)) // 4

    kept, _ = with_tool_receipts(history, [user], count([user]), 2048, count)
    receipt = kept[-2]["content"]
    assert task.label in receipt and "exit code 3" in receipt and "report complete" in receipt


def test_the_end_of_a_failure_is_its_error_and_not_the_note_under_it():
    from core.inference.completed_tools import with_tool_receipts
    from core.inference.tool_call_parser import TOOL_ERROR_NUDGE

    failed = "Exit code 1:\n" + "running a test\n" * 60 + "KeyError: 'total'"
    user = {"role": "user", "content": "Which errors remain?"}
    first = {"role": "user", "content": "Run the report tests."}
    history = [first, *_pair("terminal", "run", failed + TOOL_ERROR_NUDGE), user]
    kept, _ = with_tool_receipts(history, [user], 20, 2048, lambda rows: len(json.dumps(rows)) // 4)
    assert kept[-2]["content"].endswith("KeyError: 'total'")


@pytest.mark.parametrize("tool", ["terminal", "background_task"])
def test_older_receipts_stay_paired_bounded_and_idempotent(tool):
    from core.inference import llama_cpp
    from core.inference.completed_tools import with_tool_receipts

    history = [
        {"role": "user", "content": "Correct the credits."},
        *_pair("edit_file", "e1", "Changed song.md. R17."),
        *_pair(tool, "t1", "FAIL: one artist missing"),
        {"role": "assistant", "content": "note " * 4000},
        {"role": "user", "content": "Correct the credits."},
        {"role": "assistant", "content": "Checking."},
        {"role": "user", "content": "Which edit?"},
    ]
    original = copy.deepcopy(history)

    def count(messages):
        return len(json.dumps(messages)) // 4

    def fit(receipts):
        return checkpoint.fit_checkpoint_context(
            history,
            context_length = 4096,
            max_tokens = None,
            count_tokens = count,
            can_reset = True,
            retain_tool_receipts = receipts,
        )[0]

    fitted = fit(True)
    assert 0 < count(fitted) - count(fit(False)) <= 256
    assert [m["content"] for m in fitted if m.get("role") == "tool"] == [
        "Changed song.md. R17.",
        "FAIL: one artist missing",
    ]
    assert fitted == with_tool_receipts(history, fitted, count(fitted), 3072, count)[0]
    assert history == original
    assert fitted[-1] == history[-1]
    for replay in (False, True):
        resumed, _ = llama_cpp._fit_context(
            history,
            context_length = 4096,
            max_tokens = None,
            count_tokens = count,
            can_reset = False,
            sticky_dropped = 4,
            context_policy = "checkpoint",
            retain_tool_receipts = True,
            replay_only = replay,
        )
        assert [m["tool_call_id"] for m in resumed if m["role"] == "tool"] == ["e1", "t1"]
    history.extend(
        [
            {"role": "assistant", "content": "audit " * 3000},
            {"role": "user", "content": "Verify the earlier edit."},
        ]
    )
    assert [m["tool_call_id"] for m in fit(True) if m.get("role") == "tool"] == ["e1", "t1"]
    history[2]["tool_call_id"] = "another"
    assert "R17" not in json.dumps(fit(True))


@pytest.mark.parametrize("newer_id", ["c2", "c1"])
@pytest.mark.parametrize("tool", ["web_search", "search_conversation"])
def test_a_newer_call_leaves_the_front_of_the_prompt_as_it_was(tool, newer_id):
    from core.inference import llama_cpp

    history = [
        {"role": "user", "content": "First question"},
        *_pair(tool, "c1", "The first result."),
        {"role": "assistant", "content": "note " * 4000},
        {"role": "user", "content": "Second question"},
        {"role": "assistant", "content": "Second answer."},
        {"role": "user", "content": "Third question"},
    ]

    def fit():
        return llama_cpp._fit_context(
            history,
            context_length = 4096,
            max_tokens = None,
            count_tokens = lambda messages: len(json.dumps(messages)) // 4,
            can_reset = False,
            sticky_dropped = 4,
            context_policy = "checkpoint",
            retain_tool_receipts = True,
        )[0]

    before = fit()
    assert [m["tool_call_id"] for m in before if m["role"] == "tool"] == ["c1"]
    history.extend(
        [
            *_pair(tool, newer_id, "The second result."),
            {"role": "assistant", "content": "Third answer."},
            {"role": "user", "content": "Last question"},
        ]
    )
    assert fit()[: len(before)] == before
