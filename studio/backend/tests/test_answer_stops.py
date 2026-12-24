# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stop strings end a reply's answer, never its reasoning: a character chat stops on other speakers'
"\\nName:" labels, and a thought that drafts such a line used to end the reply inside the thought."""

import contextlib
import copy
import json
import random

import pytest

from core.inference.llama_cpp import LlamaCppBackend
from core.inference import mlx_inference as mlx

STOPS = ["\nAlex:", "\nLeo:"]
THOUGHT = "Leo might add:\nLeo: Itadakimasu!\nBut I am Rin."


def _sse(
    delta = None,
    finish = None,
    **extra,
) -> str:
    choice = {"index": 0, "delta": delta or {}}
    if finish:
        choice["finish_reason"] = finish
    return "data: " + json.dumps({"choices": [choice], **extra}) + "\n"


_DONE = "data: [DONE]\n"
_TIMINGS = {"prompt_n": 10, "cache_n": 30, "predicted_n": 25}


def _backend(
    monkeypatch,
    streams,
    *,
    reasoning = True,
):
    payloads: list[dict] = []
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._process = object()
    backend._healthy = True
    backend._port = 48848
    backend._api_key = None
    backend._effective_context_length = 4096
    backend._supports_reasoning = reasoning
    backend._reasoning_always_on = False
    backend._reasoning_style = "enable_thinking"
    backend._supports_preserve_thinking = False

    @contextlib.contextmanager
    def fake_stream(
        _client,
        _url,
        payload,
        _cancel,
        headers = None,
        first_token_deadline = None,
    ):
        payloads.append(copy.deepcopy(payload))
        yield type(
            "R", (), {"status_code": 200, "chunks": streams.pop(0), "close": lambda self: None}
        )()

    monkeypatch.setattr(backend, "_stream_with_retry", fake_stream)
    monkeypatch.setattr(
        backend, "_iter_text_cancellable", lambda r, _c, first_token_deadline = None: iter(r.chunks)
    )
    monkeypatch.setattr(backend, "_maybe_recover_from_mtp_crash", lambda *_a, **_k: False)
    return backend, payloads


def _final(events):
    text = meta = None
    for event in events:
        if isinstance(event, str):
            text = event
        elif isinstance(event, dict) and event.get("type") == "content":
            text = event["text"]
        elif isinstance(event, dict) and event.get("type") == "metadata":
            meta = event
    return text, meta


def _reply_stream(answer_pieces, tail = ()):
    return [
        _sse({"reasoning_content": THOUGHT[:12]}),
        _sse({"reasoning_content": THOUGHT[12:]}, timings = _TIMINGS),
        *(_sse({"content": piece}, timings = _TIMINGS) for piece in answer_pieces),
        *tail,
        _DONE,
    ]


def _plain(backend, **kwargs):
    return list(
        backend.generate_chat_completion(
            messages = [{"role": "user", "content": "ramen?"}], max_tokens = 64, **kwargs
        )
    )


def _tools(backend, **kwargs):
    return list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "ramen?"}],
            tools = [],
            max_tool_iterations = 1,
            max_tokens = 64,
            **kwargs,
        )
    )


@pytest.mark.parametrize("run", [_plain, _tools])
def test_a_stop_quoted_in_reasoning_does_not_end_the_reply(monkeypatch, run):
    # What llama-server streams without stops: the stop is applied here, to the answer only.
    stream = _reply_stream(
        ["Shibuya has", " good ramen.\nAl", "ex: thanks"], tail = [_sse({"content": " more"})]
    )
    backend, payloads = _backend(monkeypatch, [stream])

    text, meta = _final(run(backend, stop = STOPS))

    assert text == f"<think>{THOUGHT}</think>Shibuya has good ramen."
    assert "stop" not in payloads[0] and payloads[0]["timings_per_token"] is True
    assert meta["finish_reason"] == "stop" and meta["stop_sequence"] == "\nAlex:"
    # The stream closes before llama-server's usage chunk, so usage comes from the live timings.
    assert meta["usage"]["prompt_tokens"] == 40 and meta["usage"]["completion_tokens"] == 25


@pytest.mark.parametrize("run", [_plain, _tools])
def test_text_held_as_a_possible_stop_is_answer_when_the_reply_ends(monkeypatch, run):
    stream = _reply_stream(["Bye.", "\nAl"], tail = [_sse(finish = "stop")])
    backend, _ = _backend(monkeypatch, [stream])

    text, meta = _final(run(backend, stop = STOPS))

    assert text == f"<think>{THOUGHT}</think>Bye.\nAl"
    assert meta["stop_sequence"] is None


@pytest.mark.parametrize("run", [_plain, _tools])
@pytest.mark.parametrize("reasoning,thinking", [(False, None), (True, False)])
def test_replies_that_cannot_reason_still_send_their_stops_to_llama_server(
    monkeypatch, run, reasoning, thinking
):
    stream = [_sse({"content": "Hi."}), _DONE]
    backend, payloads = _backend(monkeypatch, [stream], reasoning = reasoning)

    run(backend, stop = STOPS, enable_thinking = thinking)

    assert payloads[0]["stop"] == STOPS
    assert payloads[0].get("timings_per_token") is None


def _effort_template(*levels):
    return (
        f"{{%- if reasoning_effort not in {list(levels)} %}}"
        "{{- raise_exception('unsupported reasoning_effort') }}{%- endif %}"
    )


@pytest.mark.parametrize("run", [_plain, _tools])
def test_thinking_off_still_spares_the_reasoning_of_a_model_with_no_off_level(monkeypatch, run):
    stream = _reply_stream(["Good ramen.\nAlex: thanks"])
    backend, payloads = _backend(monkeypatch, [stream])
    backend._reasoning_style = "reasoning_effort"
    backend._chat_template = _effort_template("low", "high")

    text, meta = _final(run(backend, stop = STOPS, enable_thinking = False))

    assert text == f"<think>{THOUGHT}</think>Good ramen."
    assert "stop" not in payloads[0]
    assert payloads[0]["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert meta["stop_sequence"] == "\nAlex:"


@pytest.mark.parametrize("run", [_plain, _tools])
def test_an_effort_dial_with_an_off_level_sends_its_stops_to_llama_server(monkeypatch, run):
    backend, payloads = _backend(monkeypatch, [[_sse({"content": "Hi."}), _DONE]])
    backend._reasoning_style = "reasoning_effort"
    backend._chat_template = _effort_template("none", "low", "high")

    run(backend, stop = STOPS, enable_thinking = False)

    assert payloads[0]["stop"] == STOPS


@pytest.mark.parametrize("run", [_plain, _tools])
@pytest.mark.parametrize(
    "template,effort,sent",
    [
        (_effort_template("none", "low", "high"), "high", {"reasoning_effort": "high"}),
        ("Reasoning: {{ reasoning_effort }}", "none", {"reasoning_effort": "none"}),
        # A guard whose levels cannot be read: no effort is sent and the template keeps its default.
        (
            "{%- if reasoning_effort not in levels %}{{- raise_exception('bad') }}{%- endif %}",
            None,
            None,
        ),
    ],
)
def test_thinking_off_follows_the_effort_the_request_really_sends(
    monkeypatch, run, template, effort, sent
):
    backend, payloads = _backend(monkeypatch, [_reply_stream(["Good ramen.\nAlex: thanks"])])
    backend._reasoning_style = "reasoning_effort"
    backend._chat_template = template

    text, _ = _final(run(backend, stop = STOPS, enable_thinking = False, reasoning_effort = effort))

    assert payloads[0].get("chat_template_kwargs") == sent
    assert text == f"<think>{THOUGHT}</think>Good ramen."
    assert "stop" not in payloads[0]


def test_held_text_goes_out_before_a_structured_tool_call(monkeypatch):
    call = {
        "index": 0,
        "id": "c1",
        "type": "function",
        "function": {"name": "web_search", "arguments": "{}"},
    }
    stream = [
        _sse({"content": "Let me look.\nLe"}),
        _sse({"tool_calls": [call]}),
        _sse(finish = "tool_calls"),
        _DONE,
    ]
    backend, _ = _backend(monkeypatch, [stream, [_sse({"content": "Found it."}), _DONE]])
    monkeypatch.setattr("core.inference.tools.execute_tool", lambda *_a, **_k: "ok")
    tools = [
        {"type": "function", "function": {"name": "web_search", "parameters": {"type": "object"}}}
    ]

    events = list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "ramen?"}],
            tools = tools,
            max_tool_iterations = 2,
            stop = STOPS,
        )
    )

    texts = [e["text"] for e in events if isinstance(e, dict) and e.get("type") == "content"]
    first_tool = next(
        i for i, e in enumerate(events) if isinstance(e, dict) and e.get("type") == "tool_start"
    )
    shown_before_tool = [
        e["text"] for e in events[:first_tool] if isinstance(e, dict) and e.get("type") == "content"
    ]
    assert shown_before_tool and shown_before_tool[-1].endswith("Let me look.\nLe")
    assert texts[-1].endswith("Found it.")


def test_answer_stops_hold_only_a_real_prefix():
    from core.inference.answer_stops import AnswerStops, usage_at_answer_stop

    stops = AnswerStops(STOPS)
    assert stops.feed("a\n") == "a" and stops.held == "\n"
    assert stops.feed("b") == "\nb" and stops.held == ""
    assert stops.feed("c\nLe") == "c" and stops.feed("o: x") == "" and stops.hit == "\nLeo:"
    assert usage_at_answer_stop({"prompt_tokens": 1}, _TIMINGS) == {"prompt_tokens": 1}
    assert usage_at_answer_stop(None, {"prompt_n": 2}) is None


def _old_mlx_stop_cut(
    text,
    stops,
    start = 0,
):
    resolved = text.rstrip("\ufffd")
    cut = len(resolved)
    for sequence in stops:
        found = resolved.find(sequence, start)
        if found != -1:
            cut = min(cut, found)
    if cut < len(resolved):
        return cut, True
    return mlx._mlx_partial_stop_cut(resolved, stops), False


def test_mlx_cut_is_unchanged_for_a_reply_without_reasoning():
    rng = random.Random(3407)
    alphabet = ["a", "\n", "Le", "o", ":", "Al", "ex", " ", "<think>", "</think>", "\ufffd"]
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 14)))
        if text.lstrip().startswith("<"):
            continue
        start = rng.randint(0, len(text))
        plain = mlx._mlx_stop_sequences(STOPS)
        thinking = mlx._mlx_stop_sequences(STOPS, mlx._mlx_reply_thought())
        expected = _old_mlx_stop_cut(text, STOPS, start)
        assert mlx._mlx_stop_cut(text, plain, start = start) == expected
        assert mlx._mlx_stop_cut(text, thinking, start = start) == expected


@pytest.mark.parametrize(
    "thought,text",
    [
        (("<think>\n",), f"{THOUGHT}\n</think>\n\nShibuya.\nAlex: thanks"),
        ((), f"<think>\n{THOUGHT}\n</think>\n\nShibuya.\nAlex: thanks"),
        (
            ("", ("<|channel>thought", "<channel|>"), "<turn>model\n"),
            f"<|channel>thought\n{THOUGHT}<channel|>Shibuya.\nAlex: thanks",
        ),
    ],
)
def test_mlx_stops_skip_the_reasoning_block(thought, text):
    sequences = mlx._mlx_stop_sequences(STOPS, mlx._mlx_reply_thought(*thought))
    cut, stopped = mlx._mlx_stop_cut(text, sequences)
    assert stopped and text[:cut].endswith("Shibuya.")
    # Mid-thought nothing is held back or matched.
    inside = text[: text.index("Itadakimasu")]
    assert mlx._mlx_stop_cut(inside, sequences) == (len(inside), False)
    assert mlx._mlx_stable_stop_cut(inside, sequences, False) == len(inside)
    # The old cut stopped inside the thought.
    assert _old_mlx_stop_cut(text, STOPS)[0] < text.index("Shibuya")


def test_a_literal_tag_inside_an_answer_does_not_suspend_its_stops():
    sequences = mlx._mlx_stop_sequences(STOPS, mlx._mlx_reply_thought())
    text = "Use <think> tags.\nAlex: hi"
    assert mlx._mlx_stop_cut(text, sequences) == (len("Use <think> tags."), True)


def test_mlx_row_stream_shows_the_whole_thought_and_cuts_the_answer():
    row = mlx._RowStream(
        prefix = "<think>\n",
        sequences = mlx._mlx_stop_sequences(STOPS, mlx._mlx_reply_thought("<think>\n")),
    )
    snapshots = []
    for piece in ["Leo might add:\nLe", "o: hi\n</think>\n\nSure", ".\nAl", "ex: thanks"]:
        snapshots += row.feed(text = piece)
        if row.stopped:
            break
    assert row.stopped
    assert snapshots[-1] == "<think>\nLeo might add:\nLeo: hi\n</think>\n\nSure."


def test_a_long_answer_after_the_thought_still_stops():
    row = mlx._RowStream(sequences = mlx._mlx_stop_sequences(STOPS, mlx._mlx_reply_thought()))
    for piece in ["<think>plan</think>", *["word "] * 40, "\nAlex:", " hi"]:
        row.feed(text = piece)
    assert row.stopped


@pytest.mark.parametrize("prefill", ["", "<think>\n"])
def test_the_cached_reasoning_scan_matches_a_fresh_one(prefill):
    # One request's sequences see growing text, a shorter stable prefix of it, and rebuilt text.
    rng = random.Random(3407)
    pieces = ["w ", "\n", "Le", "o:", "\nAl", "ex:", "</think>", "<think>", "  ", "x" * 70]
    for _ in range(300):
        thought = mlx._mlx_reply_thought(prefill)
        cached = mlx._mlx_stop_sequences(STOPS, thought)
        text = "" if prefill else rng.choice(["<think>", " <think>", "", "<th"])
        for _ in range(rng.randint(1, 40)):
            if rng.random() < 0.1 and text:
                cut = rng.randrange(len(text))
                text = text[:cut] + text[cut + 1 :]
            text += rng.choice(pieces)
            stable = text[: rng.randint(0, len(text))]
            for probe in (text, stable):
                fresh = mlx._mlx_stop_sequences(STOPS, thought)
                assert mlx._mlx_stop_cut(probe, cached) == mlx._mlx_stop_cut(probe, fresh)
                assert mlx._mlx_stable_stop_cut(probe, cached, False) == mlx._mlx_stable_stop_cut(
                    probe, mlx._mlx_stop_sequences(STOPS, thought), False
                )
