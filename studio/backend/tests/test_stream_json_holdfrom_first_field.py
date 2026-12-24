# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A first-field JSON container with a mismatched closer must not show a pending call key.

Drives the real tool loop final pass (tool_choice=none) at the production cap (16,384). The cursor
path (UNSLOTH_STUDIO_STREAM_JSON_DATA on) must emit the same visible texts as the full classifier
(switch off). Before this fix, the first-field cursor returns before
_StreamingJsonTail.hold_from runs."""

import pytest

from .test_llama_cpp_tool_loop import (
    _done,
    _finish,
    _make_backend,
    _record_tool_calls,
    _run_tool_loop,
    _sse,
    _tool_call_sse,
    _web_search_tool,
)

FILL = 9000  # '1,' * FILL keeps the probe past the 16,384-character hold


def _answers():
    body = '{"rows":[' + "1," * FILL + "2}"
    yield "mismatch_call", body + ',"name":"web_search","parameters":{"query":"x"}}'
    yield "mismatch_partial", body + ',"name":"web_'
    yield "mismatch_prose_key", body + ',"title":"ok"}'
    yield (
        "obj_mismatch",
        '{"cases":{'
        + '"a":1,' * 3000
        + '"b":[2]]'
        + ',"function":"web_search","arguments":{"q":1}}',
    )
    yield (
        "wellformed",
        '{"rows":[' + "1," * FILL + '2],"name":"web_search","parameters":{"query":"x"}}',
    )


def _visible(
    monkeypatch,
    text,
    step = 57,
    tail = 64,
):
    # Chunks of `step`, then one character at a time over the last `tail` characters, so an
    # update can end inside a pending key.
    cut = len(text) - tail
    parts = [text[i : min(i + step, cut)] for i in range(0, cut, step)] + list(text[cut:])
    payloads = []
    streams = [
        [_tool_call_sse("web_search", {"query": "a"}, "c1"), _finish("tool_calls"), _done()],
        [_sse({"content": p}) for p in parts] + [_finish("stop"), _done()],
        [_sse({"content": c}) for c in ("The search ", "found RESULT_OK.")]
        + [_finish("stop"), _done()],
        [_sse({"content": "x"}), _finish("stop"), _done()],
    ]
    backend = _make_backend(monkeypatch, streams, payloads)
    _record_tool_calls(monkeypatch, "RESULT_OK")
    events = _run_tool_loop(
        backend,
        [{"role": "user", "content": "Search."}],
        [_web_search_tool()],
        max_tool_iterations = 1,
    )
    return [e.get("text") for e in events if e.get("type") == "content"], len(payloads)


def _pending_key(t):
    tail = t[-48:]
    return any(k in tail for k in (',"name":"web', ',"function":"web', ',"name"', ',"function"'))


@pytest.mark.parametrize("name,text", list(_answers()))
def test_first_field_cursor_keeps_pending_key_hold(monkeypatch, name, text):
    from core.inference import llama_cpp

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(llama_cpp, "_STREAM_JSON_DATA", False)
        off, n_off = _visible(mp, text)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(llama_cpp, "_STREAM_JSON_DATA", True)
        on, n_on = _visible(mp, text)
    # Streaming updates (all but the last content event) must never end inside a pending call key
    # unless the full classifier shows the same text.
    leaked = [t for t in on[:-1] if _pending_key(t) and t not in off]
    assert (
        not leaked
    ), f"{name}: {len(leaked)} updates show a pending call key, e.g. ...{leaked[0][-40:]!r}"
    assert n_on == n_off
    # Same visible texts as the full classifier (order-free multiset), and the same final text.
    assert sorted(on) == sorted(
        off
    ), f"{name}: cursor emitted {len(on)} vs reference {len(off)} updates"
    assert on[-1:] == off[-1:]
