# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import sys
from pathlib import Path

import pytest

from core.inference import tools

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_length_truncated_reasoning_continuation import _done, _finish, _make_backend, _sse, _usage


def _stream(name, arguments, stop):
    call = dict(
        index = 0, id = "call_" + name, type = "function", function = dict(name = name, arguments = arguments)
    )
    return [_sse(dict(tool_calls = [call])), _finish(stop), _usage(1948), _done()]


def _cut(
    prefix,
    old = "",
    extra = (),
):
    edit = dict(old_string = old, new_string = prefix)
    return json.dumps(dict(path = "demo.txt", edits = [*extra, edit]))[:-4]


def _run(
    monkeypatch,
    tmp_path,
    streams,
    payloads,
    window = 2048,
    **kwargs,
):
    monkeypatch.setattr(tools, "_get_workdir", lambda *_: str(tmp_path))
    backend = _make_backend(monkeypatch, streams, payloads)
    backend._effective_context_length = window
    monkeypatch.setattr(
        backend,
        "count_chat_tokens",
        kwargs.pop(
            "counter",
            lambda messages, system = None, tools = None, **_: len(json.dumps([messages, tools])) // 4,
        ),
    )
    return backend.generate_chat_completion_with_tools(
        messages = [dict(role = "user", content = "Write the numbered rows in demo.txt.")],
        tools = [tools.EDIT_FILE_TOOL],
        context_overflow = "truncate_oldest",
        max_tool_iterations = 2,
        **kwargs,
    )


_ANSWER = [_sse(dict(content = "Finished.")), _finish("stop"), _done()]


def test_retry_keeps_cursor_after_an_earlier_tool(monkeypatch, tmp_path):
    streams = [
        _stream(
            "edit_file",
            json.dumps(dict(path = "first.txt", edits = [dict(old_string = "", new_string = "first")])),
            "tool_calls",
        ),
        _stream("edit_file", _cut("saved\npar"), "length"),
        _ANSWER,
    ]
    payloads = []

    def count(messages, *args, **kwargs):
        return (
            900
            + 300 * any(m.get("role") == "tool" for m in messages)
            + 400 * any("replacement line" in (m.get("content") or "") for m in messages)
        )

    list(_run(monkeypatch, tmp_path, streams, payloads, window = 2048, counter = count))
    assert "replacement line 2" in str(payloads[2]["messages"])


def test_resumed_create_requires_absent_target(monkeypatch, tmp_path):
    create = tools._edit_file_create
    path = tmp_path / "demo.txt"

    def race(*args, **kwargs):
        path.touch()
        return create(*args, **kwargs)

    monkeypatch.setattr(tools, "_edit_file_create", race)
    streams = [
        _stream("edit_file", _cut("saved\npar"), "length"),
        _stream("submit_lines", '{"lines":["last"]}', "tool_calls"),
        _ANSWER,
    ]
    list(_run(monkeypatch, tmp_path, streams, []))
    assert path.read_bytes() == b""


def test_interrupted_batch_is_only_a_reminder(monkeypatch, tmp_path):
    from test_length_truncated_reasoning_continuation import _WEB_SEARCH_TOOL

    calls = [
        dict(
            index = i,
            id = f"call_{i}",
            type = "function",
            function = dict(name = "web_search", arguments = raw),
        )
        for i, raw in enumerate(['{"query":"Grammy 2026"}', '{"query":"Album win'])
    ]
    cut = [_sse(dict(tool_calls = calls)), _finish("length"), _usage(1948), _done()]
    payloads = []
    backend = _make_backend(monkeypatch, [cut, cut, _ANSWER], payloads)
    backend._effective_context_length = 2048
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *a, **kw: 100)
    events = list(
        backend.generate_chat_completion_with_tools(
            messages = [dict(role = "user", content = "Compare the two Grammy winners.")],
            tools = [_WEB_SEARCH_TOOL],
            thread_id = "awards",
            context_overflow = "truncate_oldest",
            max_tool_iterations = 2,
        )
    )
    assert len(payloads) == 3 and events[-1]["finish_reason"] == "stop"
    call, *results = payloads[1]["messages"][-3:]
    assert "Grammy 2026" in str(call["tool_calls"]) and "Album win" in results[1]["content"]
    assert [r["tool_call_id"] for r in results] == ["call_0", "call_1"]
    assert all("did not run" in r["content"] for r in results)


@pytest.mark.parametrize("window", [2048, 4096, 8192])
def test_edit_resumes_at_complete_lines_without_replaying_prefix(monkeypatch, tmp_path, window):
    prefix = "".join(f'Row {n} "blue" \\ ☀\n' for n in range(150))
    streams = [
        _stream("edit_file", _cut(prefix) + r"Row 150 \u26", "length"),
        _stream("submit_lines", '{"lines":["Row 150","Row 151","Ro', "length"),
        _stream("submit_lines", '{"lines":["Row 152"],"final_newline":false}', "tool_calls"),
        _ANSWER,
    ]
    payloads = []
    target = tmp_path / "demo.txt"
    events = []
    for event in _run(monkeypatch, tmp_path, streams, payloads, window):
        if len(payloads) <= 2:
            assert not target.exists()
        events.append(event)
    assert target.read_bytes() == (prefix + "Row 150\nRow 151\nRow 152").encode()
    assert "Row 149" in str(payloads[1]["messages"]) and "Row 0 " not in str(
        payloads[1]["messages"]
    )
    assert "line 153" in str(payloads[2]["messages"])
    assert ["submit_lines" in str(p["tools"]) for p in payloads] == [False, True, True, False]
    assert sum(e.get("result", "").startswith("Created ") for e in events) == 1


@pytest.mark.parametrize("cuts", [4, 5])
def test_progressing_edit_uses_remaining_request_credits(monkeypatch, tmp_path, cuts):
    streams = [_stream("edit_file", _cut("row 0\npar"), "length")]
    for i in range(1, cuts):
        streams.append(_stream("submit_lines", '{"lines":["row %d","par' % i, "length"))
    streams += [_stream("submit_lines", '{"lines":["end"]}', "tool_calls"), _ANSWER]
    sent = []
    target = tmp_path / "demo.txt"
    for _ in _run(monkeypatch, tmp_path, streams, sent):
        if len(sent) <= cuts:
            assert not target.exists()
    if cuts == 4:
        assert target.read_text() == "row 0\nrow 1\nrow 2\nrow 3\nend\n"
    else:
        assert len(sent) == 5 and not target.exists()


@pytest.mark.parametrize("stale", [True, False])
def test_recheck_all_edits_after_interruption(monkeypatch, tmp_path, stale):
    target = tmp_path / "demo.txt"
    target.write_bytes(b"first\r\nlast\r\n")
    raw = _cut("middle\npar", "last", [dict(old_string = "first", new_string = "start")])
    streams = [
        _stream("edit_file", raw, "length"),
        _stream("submit_lines", '{"lines":["end"],"final_newline":false}', "tool_calls"),
        _ANSWER,
    ]
    events = []
    for event in _run(monkeypatch, tmp_path, streams, []):
        if stale and event.get("type") == "tool_start":
            target.write_bytes(b"external\r\nfirst\r\nlast\r\n")
        events.append(event)
    if stale:
        assert any("draft target changed" in e.get("result", "").lower() for e in events)
        assert target.read_bytes() == b"external\r\nfirst\r\nlast\r\n"
    else:
        assert target.read_bytes() == b"start\r\nmiddle\r\nend\r\n"


@pytest.mark.parametrize(("reason", "cap"), [("content_filter", None), ("length", 1948)])
def test_no_recovery_of_filtered_or_capped_edit(monkeypatch, tmp_path, reason, cap):
    payloads = []
    streams = [_stream("edit_file", _cut("first\npar"), reason)]
    list(_run(monkeypatch, tmp_path, streams, payloads, max_tokens = cap))
    assert len(payloads) == 1 and not (tmp_path / "demo.txt").exists()


def test_only_complete_lines_survive_every_json_escape_cut(monkeypatch, tmp_path):
    from core.inference.edit_draft import EditDraft

    monkeypatch.setattr(tools, "_get_workdir", lambda *_: str(tmp_path))
    saved = 'Literal \\n and "quotes" 🎵\n'
    raw = _cut(saved + 'Next \\" 🎵')
    for end in range(len(_cut(saved)), len(raw) + 1):
        draft = EditDraft.capture(dict(name = "edit_file", arguments = raw[:end]), None, False)
        assert draft and draft.prefix == saved
    for invalid in (
        '{"lines":[0]}',
        '{"lines":["bad\\n"]}',
        '{"lines":["\\ud800"]}',
        '{"lines":["one"],"lines":["two"]}',
        '{"lines":["row"],"path":"other"}',
    ):
        assert draft.complete(dict(name = "submit_lines", arguments = invalid)) is None
    assert not (tmp_path / "demo.txt").exists()


def test_oversized_draft_falls_back_without_saving(monkeypatch, tmp_path):
    from core.inference import edit_draft

    monkeypatch.setattr(tools, "_get_workdir", lambda *_: str(tmp_path))
    raw = _cut("a" * (1 << 20) + "\ncut")
    assert edit_draft.EditDraft.capture(dict(name = "edit_file", arguments = raw), None, False) is None
    assert not (tmp_path / "demo.txt").exists()


def test_private_work_does_not_echo_studio_keys(monkeypatch, tmp_path):
    from core.inference.edit_draft import EditDraft

    monkeypatch.setattr(tools, "_get_workdir", lambda *_: str(tmp_path))
    key = "sk-unsloth-" + "b" * 32
    draft = EditDraft.capture(dict(name = "edit_file", arguments = _cut(key + "\ncut")), None, False)
    assert key not in draft.note


_METHODS = "".join(
    f"    def _check_{name}(self, index):\n        # {name} in the last frame has its own bonus\n"
    f"        return len(self.rolls) == index + 1 and self.rolls[index] == '{name}'\n\n"
    for name in ("strike", "spare", "open_frame", "fill_ball", "bonus_roll")
)


@pytest.mark.parametrize("goes_on", [False, True])
def test_an_edit_that_goes_round_leaves_no_draft(monkeypatch, tmp_path, goes_on):
    from core.inference.llama_cpp import LlamaCppBackend

    monkeypatch.setattr(LlamaCppBackend, "_resumes_thoughts", goes_on, raising = False)
    target = tmp_path / "demo.txt"
    target.write_text("class Game:\n")
    payloads = []
    raw = _cut("class Game:\n" + _METHODS * 60 + _METHODS[:200], "class Game:")
    streams = [_stream("edit_file", raw, "length"), _ANSWER]
    list(_run(monkeypatch, tmp_path, streams, payloads, window = 32768))
    noted = payloads[1]["messages"][-1]["content"]
    assert "the same part over and over" in noted and "submit_lines" not in str(payloads[1])
    assert str(payloads[1]["messages"]).count("_check_fill_ball") <= 1
    assert target.read_text() == "class Game:\n"


@pytest.mark.parametrize(
    "row",
    [
        '    ("{n}", {n}, "blue", "a row like the one before it"),\n',
        "    def test_score_{n}(self):\n        self.assertEqual(score([{n}] * 20), {n} * 20)\n\n",
        "| {n} | blue | in stock | the same words in every row |\n",
    ],
)
def test_many_similar_lines_keep_their_draft(monkeypatch, tmp_path, row):
    payloads = []
    text = "".join(row.format(n = n) for n in range(700))
    streams = [_stream("edit_file", _cut(text + "    par"), "length"), _ANSWER]
    list(_run(monkeypatch, tmp_path, streams, payloads, window = 32768))
    line = text.count("\n") + 1
    assert f"resumes at replacement line {line}." in payloads[1]["messages"][-2]["content"]


def test_a_short_example_shown_twice_keeps_its_draft(monkeypatch, tmp_path):
    functions = "".join(f"def {n}(x):\n    return %s\n\n" for n in ("load", "store", "parse"))
    text = "".join(
        f"## {when}\n\n```python\n{functions.replace('%s', how)}```\n\n"
        for when, how in (("Before", "x + 1"), ("After", "1 + x"))
    )
    payloads = []
    streams = [_stream("edit_file", _cut(text + "The sec"), "length"), _ANSWER]
    list(_run(monkeypatch, tmp_path, streams, payloads))
    note = payloads[1]["messages"][-2]["content"]
    assert f"resumes at replacement line {text.count(chr(10)) + 1}." in note


def test_remaining_lines_that_go_round_leave_the_draft_as_it_was(monkeypatch, tmp_path):
    lines = json.dumps(dict(lines = (_METHODS * 60).split("\n")))[:-9]
    streams = [
        _stream("edit_file", _cut("first\npar"), "length"),
        _stream("submit_lines", lines, "length"),
        _stream("submit_lines", '{"lines":["last"]}', "tool_calls"),
        _ANSWER,
    ]
    list(_run(monkeypatch, tmp_path, streams, []))
    assert (tmp_path / "demo.txt").read_text() == "first\nlast\n"


def test_draft_never_survives_into_another_request(monkeypatch, tmp_path):
    streams = [_stream("edit_file", _cut("first\npar"), "length"), _ANSWER]
    list(_run(monkeypatch, tmp_path, streams, []))
    payloads = []
    streams = [_stream("submit_lines", '{"lines":["second"]}', "tool_calls"), _ANSWER]
    list(_run(monkeypatch, tmp_path, streams, payloads))
    assert "submit_lines" not in str(payloads[0]["tools"])
    assert not (tmp_path / "demo.txt").exists()
