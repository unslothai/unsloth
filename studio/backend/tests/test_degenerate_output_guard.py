# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A one-character loop poisons the slot state, so the slot is erased."""

import contextlib
import functools
import json

import pytest

import core.inference.llama_cpp as llama_cpp
from core.inference.llama_cpp import LlamaCppBackend
from core.inference.stream_errors import (
    DEGENERATE_OUTPUT_MESSAGE,
    DEGENERATE_OUTPUT_MESSAGE_NO_RESET,
    DegenerateRunDetector,
    LlamaStreamError,
    describe_stream_error,
    is_nonfinite_output,
)


def _sse(delta = None, finish = None) -> str:
    choice = {"index": 0, "delta": delta or {}}
    if finish:
        choice["finish_reason"] = finish
    return "data: " + json.dumps({"choices": [choice]}) + "\n"


_DONE = "data: [DONE]\n"


class TestDetector:
    def test_a_run_of_slash_tokens_trips_at_the_limit(self):
        det = DegenerateRunDetector()
        assert not any(det.feed("/") for _ in range(63))
        assert det.feed("/")

    def test_a_comment_banner_is_not_a_run(self):
        det = DegenerateRunDetector()
        # 80 slashes in a few multi-slash tokens, then code
        assert not any(det.feed(piece) for piece in ["////////"] * 10 + ["\n", "int", " x", ";"])

    def test_other_text_resets_the_run(self):
        det = DegenerateRunDetector()
        for _ in range(10):
            assert not any(det.feed("/") for _ in range(60))
            assert not det.feed(" a")

    def test_whitespace_breaks_a_run(self):
        det = DegenerateRunDetector()
        assert not any(det.feed(piece) for _ in range(40) for piece in ("/", " "))

    def test_any_character_repeated_long_enough_trips(self):
        det = DegenerateRunDetector()
        assert not any(det.feed("=") for _ in range(255))
        assert det.feed("=")
        det = DegenerateRunDetector()
        assert not det.feed("#" * 128)
        assert det.feed("#" * 128)

    def test_ordinary_text_never_trips(self):
        det = DegenerateRunDetector()
        text = "Shibuya has good ramen, try the shop near the station. " * 50
        assert not any(det.feed(ch) for ch in text)


def test_llama_server_nonfinite_error_gets_the_reset_message():
    message = "the model produced non-finite logits; the slot state was reset"
    assert is_nonfinite_output(message)
    assert describe_stream_error(message) == DEGENERATE_OUTPUT_MESSAGE
    assert not is_nonfinite_output("tokenizer failed")


def _backend(
    monkeypatch,
    streams,
    busy_slots,
    own_slot = None,
    own_response = None,
):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._process = object()
    backend._healthy = True
    backend._port = 48848
    backend._api_key = None
    backend._effective_context_length = 4096
    backend._supports_reasoning = True
    backend._reasoning_always_on = False
    backend._reasoning_style = "enable_thinking"
    backend._supports_preserve_thinking = False
    backend._slot_save_dir = "/nonexistent-slot-dir"
    closed = []
    opened = []

    @contextlib.contextmanager
    def fake_stream(
        _client,
        _url,
        payload,
        _cancel,
        headers = None,
        first_token_deadline = None,
    ):
        resp = type(
            "R",
            (),
            {
                "status_code": 200,
                "chunks": streams.pop(0),
                "close": lambda self: closed.append(self),
            },
        )()
        opened.append(resp)
        yield resp

    monkeypatch.setattr(backend, "_stream_with_retry", fake_stream)
    monkeypatch.setattr(
        backend, "_iter_text_cancellable", lambda r, _c, first_token_deadline = None: iter(r.chunks)
    )
    monkeypatch.setattr(backend, "_maybe_recover_from_mtp_crash", lambda *_a, **_k: False)

    erased = []

    class _Resp:
        def __init__(self, status, body):
            self.status_code = status
            self._body = body

        def json(self):
            return self._body

        def raise_for_status(self):
            pass

    def fake_get(url, **_kw):
        assert url.endswith("/slots")
        # closing the stream frees only the slot still decoding it
        owner_closed = closed and (own_response is None or opened[own_response] in closed)
        busy = busy_slots - {own_slot} if owner_closed else busy_slots
        return _Resp(200, [{"id": i, "is_processing": i in busy} for i in range(4)])

    def fake_post(
        url,
        params = None,
        **_kw,
    ):
        slot = int(url.rsplit("/", 1)[1])
        assert params == {"action": "erase"}
        erased.append(slot)
        return _Resp(200, {"id_slot": slot, "n_erased": 100})

    monkeypatch.setattr(llama_cpp.httpx, "get", fake_get)
    monkeypatch.setattr(llama_cpp.httpx, "post", fake_post)
    return backend, closed, erased


def _plain(backend):
    return backend.generate_chat_completion(
        messages = [{"role": "user", "content": "hi"}], max_tokens = 4096
    )


def _tools(backend):
    return backend.generate_chat_completion_with_tools(
        messages = [{"role": "user", "content": "hi"}],
        tools = [],
        max_tool_iterations = 1,
        max_tokens = 4096,
    )


def _slashes(field, n = 500):
    return [_sse({field: "/"}) for _ in range(n)] + [_sse(finish = "length"), _DONE]


@pytest.mark.parametrize("run", [_plain, _tools])
@pytest.mark.parametrize("field", ["reasoning_content", "content"])
def test_a_slash_run_is_cut_and_its_slot_erased(monkeypatch, run, field):
    backend, closed, erased = _backend(
        monkeypatch, [_slashes(field)], busy_slots = {1, 2, 3}, own_slot = 2
    )
    seen = []
    with pytest.raises(LlamaStreamError) as info:
        for event in run(backend):
            seen.append(event)
    assert info.value.friendly == DEGENERATE_OUTPUT_MESSAGE
    assert erased == [2] and closed
    # cut at the limit, not after the 500 tokens llama-server would have sent
    longest = max((e.count("/") for e in seen if isinstance(e, str)), default = 0)
    longest = max(
        [longest]
        + [e["text"].count("/") for e in seen if isinstance(e, dict) and e.get("type") == "content"]
    )
    assert longest <= 64


@pytest.mark.parametrize("run", [_plain, _tools])
def test_the_slot_is_left_alone_when_it_cannot_be_told(monkeypatch, run):
    # this task already finished server-side; slot 2 is another request still decoding
    backend, _closed, erased = _backend(monkeypatch, [_slashes("content")], busy_slots = {2})
    monkeypatch.setattr(
        backend,
        "_slot_freed_by_close",
        functools.partial(backend._slot_freed_by_close, timeout = 0.2),
    )
    with pytest.raises(LlamaStreamError) as info:
        list(run(backend))
    assert info.value.friendly == DEGENERATE_OUTPUT_MESSAGE_NO_RESET
    assert erased == []


@pytest.mark.parametrize("run", [_plain, _tools])
def test_a_reply_with_a_comment_banner_streams_through(monkeypatch, run):
    stream = [_sse({"content": "////////"}) for _ in range(10)] + [
        _sse({"content": "\nint x;"}),
        _sse(finish = "stop"),
        _DONE,
    ]
    backend, _closed, erased = _backend(monkeypatch, [stream], busy_slots = {0})
    events = list(run(backend))
    assert erased == []
    texts = [e for e in events if isinstance(e, str)] + [
        e["text"] for e in events if isinstance(e, dict) and e.get("type") == "content"
    ]
    assert any(t.endswith("////////\nint x;") for t in texts)


def test_a_slash_run_after_a_tool_parse_retry_erases_the_retry_slot(monkeypatch):
    rejection = 'data: {"error": {"message": "Failed to parse input at pos 0"}}\n'
    backend, _closed, erased = _backend(
        monkeypatch,
        [[rejection, _DONE], _slashes("content")],
        busy_slots = {3},
        own_slot = 3,
        own_response = 1,
    )
    monkeypatch.setattr(
        backend,
        "_slot_freed_by_close",
        functools.partial(backend._slot_freed_by_close, timeout = 0.2),
    )
    tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
    with pytest.raises(LlamaStreamError) as info:
        list(
            backend.generate_chat_completion_with_tools(
                messages = [{"role": "user", "content": "hi"}],
                tools = [tool],
                max_tool_iterations = 1,
                max_tokens = 4096,
            )
        )
    assert info.value.friendly == DEGENERATE_OUTPUT_MESSAGE
    assert erased == [3]


# ── An endless cycle of ordinary text (#26859) ──


_CYCLE = "(??) (??) (16,? ) "


def _looping(field, n):
    lead = [_sse({"reasoning_content": "Let me see. "})]
    if field == "content":
        lead.append(_sse({"content": "Here it is: "}))
    return lead + [_sse({field: _CYCLE}) for _ in range(n)] + [_sse(finish = "length"), _DONE]


def _final(backend):
    # Tools are spent after one round, so the answer comes from the closing pass.
    tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
    return backend.generate_chat_completion_with_tools(
        messages = [{"role": "user", "content": "hi"}],
        tools = [tool],
        max_tool_iterations = 0,
        max_tokens = 400_000,
    )


def _texts(events):
    return [e for e in events if isinstance(e, str)] + [
        e["text"] for e in events if isinstance(e, dict) and e.get("type") == "content"
    ]


@pytest.mark.parametrize("run", [_plain, _tools, _final])
@pytest.mark.parametrize("field, limit", [("reasoning_content", 32_768), ("content", 262_144)])
def test_an_endless_cycle_ends_the_reply_and_keeps_it(monkeypatch, run, field, limit):
    sent = _looping(field, 3 * limit // len(_CYCLE))
    backend, _closed, erased = _backend(monkeypatch, [sent], busy_slots = set())
    monkeypatch.setattr(backend, "_llama_post_json", lambda *_a, **_k: None)
    events = list(run(backend))
    shown = max(_texts(events), key = len)
    assert limit <= len(shown) <= limit + 3_000
    assert "Let me see." in shown and "</think>" in shown
    kinds = [e.get("type") for e in events if isinstance(e, dict)]
    assert kinds.count("repeating") == 1
    meta = [e for e in events if isinstance(e, dict) and e.get("type") == "metadata"]
    # one reply, not gone on with; a client sees an ordinary cut
    assert len(meta) == 1 and meta[0]["finish_reason"] == "length"
    assert "reasoning_checkpoint" not in meta[0]
    assert erased == []


@pytest.mark.parametrize("run", [_plain, _tools, _final])
def test_a_line_asked_for_4000_times_arrives_whole(monkeypatch, run):
    line = "The quick brown fox jumps over the lazy dog.\n"
    stream = [_sse({"content": line}) for _ in range(4_000)] + [_sse(finish = "stop"), _DONE]
    backend, _closed, _erased = _backend(monkeypatch, [stream], busy_slots = set())
    events = list(run(backend))
    assert max(_texts(events), key = len).strip() == (line * 4_000).strip()
    assert not any(isinstance(e, dict) and e.get("type") == "repeating" for e in events)
