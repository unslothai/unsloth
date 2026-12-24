# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A reasoning-only reply is shown with its thought copied in as the answer. The next turn must
replay what the model generated, not the thought twice."""

from __future__ import annotations

import contextlib
import os
import sys
import threading

import jinja2
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.inference import llama_cpp
from core.inference.llama_cpp import (
    LlamaCppBackend,
    _LlamaStreamCancelled,
    _finalize_reasoning_only_cumulative,
)

# The Qwen4 GGUF template's turn rendering, reduced to the parts this test reaches.
_QWEN4_TEMPLATE = (
    "{%- set preserve_thinking = preserve_thinking | default(true) -%}"
    "{{- '<|im_start|>system\\nReasoning effort is set to high.<|im_end|>\\n' -}}"
    "{%- set ns = namespace(last_user=-1) -%}"
    "{%- if not preserve_thinking -%}{%- for m in messages -%}"
    "{%- if m.role == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}"
    "{%- endfor -%}{%- endif -%}"
    "{%- for m in messages -%}"
    "{%- if m.role in ('system', 'user') -%}"
    "{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}"
    "{%- else -%}"
    "{%- if not preserve_thinking and loop.index0 < ns.last_user -%}{%- set r = '' -%}"
    "{%- else -%}{%- set r = (m.get('reasoning_content') or '') | trim -%}{%- endif -%}"
    "{{- '<|im_start|>assistant\\n<think>' + r + '</think>' + (m.content or '') | trim"
    " + '<|im_end|>\\n' -}}"
    "{%- endif -%}{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>' -}}{%- endif -%}"
)

_THOUGHT = (
    "The user wants a racing game in one HTML file.\n\nLet me design it:\n\n"
    '- Title: "VELOCITY \'87" — 320x224 canvas, 16 colours.'
)


def _render(
    messages,
    add_generation_prompt = False,
    preserve_thinking = True,
):
    return (
        jinja2.Environment()
        .from_string(_QWEN4_TEMPLATE)
        .render(
            messages = messages,
            add_generation_prompt = add_generation_prompt,
            preserve_thinking = preserve_thinking,
        )
    )


def _replayed_stopped_turn():
    # What the frontend stores and replays from `<think>R</think>R`: the thought and its copy.
    shown = _finalize_reasoning_only_cumulative("<think>" + _THOUGHT, _THOUGHT, "stop", True)
    reasoning, answer = shown[len("<think>") :].split("</think>", 1)
    return {"role": "assistant", "content": answer, "reasoning_content": reasoning}


def _backend(
    preserve_default = True,
    supports_preserve = True,
    template = _QWEN4_TEMPLATE,
) -> LlamaCppBackend:
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._process = object()
    backend._healthy = True
    backend._port = 48848
    backend._effective_context_length = 65536
    backend._supports_reasoning = True
    backend._reasoning_always_on = False
    backend._reasoning_style = "enable_thinking"
    backend._supports_preserve_thinking = supports_preserve
    backend._preserve_thinking_default = preserve_default
    backend._chat_template = template
    backend._chat_template_override = None
    return backend


def _sent_messages(backend, messages, **kwargs):
    sent = []

    @contextlib.contextmanager
    def capture(_url, payload, _cancel_event):
        sent.append(payload["messages"])
        raise _LlamaStreamCancelled

    backend._open_stream = capture
    list(backend.generate_chat_completion(messages, cancel_event = threading.Event(), **kwargs))
    assert sent, "the request never reached llama-server"
    return sent[0]


def test_next_turn_extends_exactly_what_the_model_generated():
    first = [{"role": "user", "content": "Build a retro racing game."}]
    generated = _render(first, add_generation_prompt = True) + _THOUGHT
    second = first + [_replayed_stopped_turn(), {"role": "user", "content": "finish it"}]

    prompt = _render(_sent_messages(_backend(), second), add_generation_prompt = True)

    assert prompt.startswith(generated)
    # Only the template's closing markup and the new turn follow; the thought is not sent again.
    assert prompt[len(generated) :] == (
        "</think><|im_end|>\n<|im_start|>user\nfinish it<|im_end|>\n<|im_start|>assistant\n<think>"
    )


def test_a_template_that_drops_past_thinking_keeps_the_copy():
    second = [
        {"role": "user", "content": "q"},
        _replayed_stopped_turn(),
        {"role": "user", "content": "go on"},
    ]
    sent = _sent_messages(_backend(preserve_default = False), second)
    assert sent[1]["content"] == _THOUGHT
    sent = _sent_messages(_backend(supports_preserve = False), second)
    assert sent[1]["content"] == _THOUGHT


@pytest.mark.parametrize(
    "turn",
    [
        {"role": "assistant", "content": "The answer is 4.", "reasoning_content": "2+2"},
        {"role": "assistant", "content": "", "reasoning_content": "2+2"},
        {
            "role": "assistant",
            "content": "2+2",
            "reasoning_content": "2+2",
            "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f"}}],
        },
        {"role": "assistant", "content": "2+2"},
        {"role": "assistant", "content": "Yes.", "reasoning_content": "Yes."},
    ],
    ids = ["real-answer", "no-answer", "tool-call", "no-reasoning", "short-coincidence"],
)
def test_other_turns_are_sent_unchanged(turn):
    messages = [{"role": "user", "content": "q"}, turn, {"role": "user", "content": "r"}]
    assert llama_cpp._drop_promoted_thought_echo(messages) is messages


def test_a_text_part_copy_is_emptied_and_the_trailing_turn_is_left_to_resume():
    copy = {
        "role": "assistant",
        "content": [{"type": "text", "text": _THOUGHT + "\n"}],
        "reasoning_content": _THOUGHT,
    }
    messages = [{"role": "user", "content": "q"}, copy, {"role": "user", "content": "r"}, copy]
    out = llama_cpp._drop_promoted_thought_echo(messages)
    assert out[1]["content"] == "" and out[1]["reasoning_content"] == _THOUGHT
    assert out[3] is copy
    assert messages[1] is copy


def test_the_tool_loop_sends_the_thought_once(monkeypatch):
    backend = _backend()
    backend._api_key = None
    sent = []

    @contextlib.contextmanager
    def capture(
        _client,
        _url,
        payload,
        _cancel_event,
        headers = None,
        first_token_deadline = None,
    ):
        sent.append(payload["messages"])
        chunks = [
            'data: {"choices": [{"index": 0, "delta": {"content": "OK"}}]}\n',
            'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}\n',
            "data: [DONE]\n",
        ]
        yield type(
            "FakeResponse", (), {"status_code": 200, "chunks": chunks, "close": lambda self: None}
        )()

    monkeypatch.setattr(backend, "_stream_with_retry", capture)
    monkeypatch.setattr(
        backend, "_iter_text_cancellable", lambda response, *_a, **_k: iter(response.chunks)
    )
    monkeypatch.setattr(backend, "_maybe_recover_from_mtp_crash", lambda *_a, **_k: False)
    tool = {
        "type": "function",
        "function": {"name": "terminal", "parameters": {"type": "object", "properties": {}}},
    }
    messages = [
        {"role": "user", "content": "Build a retro racing game."},
        _replayed_stopped_turn(),
        {"role": "user", "content": "finish it"},
    ]
    list(
        backend.generate_chat_completion_with_tools(
            messages = messages, tools = [tool], max_tool_iterations = 1
        )
    )
    assert sent, "the request never reached llama-server"
    assistant = [m for m in sent[0] if m.get("role") == "assistant"]
    assert assistant[0]["reasoning_content"] == _THOUGHT
    assert not assistant[0]["content"]


def _request():
    from models.inference import ChatCompletionRequest
    return ChatCompletionRequest(
        messages = [
            {"role": "user", "content": "Build a retro racing game."},
            {"role": "assistant", "content": _THOUGHT, "reasoning_content": _THOUGHT},
            {"role": "user", "content": "finish it"},
        ],
        tools = [
            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}
        ],
    )


def _assistant(messages):
    return next(m for m in messages if m.get("role") == "assistant")


def test_the_client_tool_passthrough_forwards_the_thought_once():
    from routes.inference import _build_openai_passthrough_body

    body = _build_openai_passthrough_body(_request(), backend_ctx = 65536, llama_backend = _backend())
    assert _assistant(body["messages"])["reasoning_content"] == _THOUGHT
    assert not _assistant(body["messages"])["content"]


def test_the_route_cleans_the_history_admission_reserves_for():
    from routes.inference import _openai_messages_for_gguf_chat, _without_promoted_thought_echo

    payload = _request()
    messages, _ = _openai_messages_for_gguf_chat(payload, is_vision = False)
    assert _assistant(messages)["content"] == _THOUGHT
    cleaned = _without_promoted_thought_echo(_backend(), payload, messages)
    assert _assistant(cleaned)["reasoning_content"] == _THOUGHT
    assert not _assistant(cleaned)["content"]
    kept = _without_promoted_thought_echo(_backend(preserve_default = False), payload, messages)
    assert _assistant(kept)["content"] == _THOUGHT


def test_the_route_resolves_preserve_thinking_only_when_there_is_a_copy_to_drop():
    # Resolving can run the template probe over HTTP, and the route calls this on the event loop.
    from routes.inference import _without_promoted_thought_echo

    backend = _backend()
    calls = []
    backend._replay_preserve_thinking = lambda *a, **k: calls.append(a) or True
    payload = _request()
    clean = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "4"},
        {"role": "user", "content": "r"},
    ]
    assert _without_promoted_thought_echo(backend, payload, clean) is clean
    assert not calls
    copied = [
        {"role": "user", "content": "q"},
        _replayed_stopped_turn(),
        {"role": "user", "content": "r"},
    ]
    assert not _assistant(_without_promoted_thought_echo(backend, payload, copied))["content"]
    assert calls


def test_a_resumed_thought_promotes_the_whole_thought_and_is_dropped():
    # The frontend seeds `<think>` + resumed and appends the continuation into the same reasoning part.
    resumed, rest = _THOUGHT[:40], _THOUGHT[40:]
    shown = _finalize_reasoning_only_cumulative("<think>" + _THOUGHT, rest, "stop", True, resumed)
    reasoning, answer = shown[len("<think>") :].split("</think>", 1)
    assert reasoning == answer == _THOUGHT
    turn = {"role": "assistant", "content": answer, "reasoning_content": reasoning}
    out = llama_cpp._drop_promoted_thought_echo([turn, {"role": "user", "content": "go on"}])
    assert out[0]["content"] == "" and out[0]["reasoning_content"] == _THOUGHT


def test_gemma4_keeps_the_copy_since_its_template_drops_past_non_tool_thinking():
    # Gemma 4 takes preserve_thinking but replays past reasoning only on tool-call turns.
    path = os.path.join(
        os.path.dirname(__file__), "..", "assets", "chat_templates", "gemma-4.jinja"
    )
    with open(path, encoding = "utf-8") as f:
        backend = _backend(template = f.read())
    second = [
        {"role": "user", "content": "q"},
        _replayed_stopped_turn(),
        {"role": "user", "content": "go on"},
    ]
    assert _sent_messages(backend, second)[1]["content"] == _THOUGHT


def test_the_archive_indexes_the_thought_of_a_dropped_copy():
    from core.rag.conversation_archive import _render_turn

    turn = {"role": "assistant", "content": "", "reasoning_content": _THOUGHT}
    text, _ = _render_turn([{"role": "user", "content": "q"}, turn])
    assert _THOUGHT.strip() in text


def test_the_archived_thought_stays_on_the_live_branch():
    from core.rag.conversation_archive import (
        _document_matches_one_run,
        branch_message_texts,
        render_turn,
    )

    group = [
        {"role": "user", "content": "Build a retro racing game."},
        {"role": "assistant", "content": "", "reasoning_content": _THOUGHT},
    ]
    document = [{"text": render_turn(group)}]
    assert _document_matches_one_run(document, branch_message_texts(group), len(group))


def test_a_dropped_copy_keeps_its_rows_compaction_boundary():
    # Stored rows keep the copy; the request's emptied answer must still find its row.
    checkpoint = {"fits": True, "checkpoint": True, "boundary_messages": 2}
    stored = [
        {"id": "u1", "parentId": None, "role": "user", "content": "q1"},
        {"id": "a1", "parentId": "u1", "role": "assistant", "content": "Done."},
        {"id": "u2", "parentId": "a1", "role": "user", "content": "q2"},
        {
            "id": "a2",
            "parentId": "u2",
            "role": "assistant",
            "content": [
                {"type": "reasoning", "text": _THOUGHT},
                {"type": "text", "text": _THOUGHT},
            ],
            "metadata": {"custom": {"contextTruncation": checkpoint}},
        },
    ]
    branch = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": _THOUGHT, "reasoning_content": _THOUGHT},
        {"role": "user", "content": "q3"},
    ]
    assert [s.recorded for s in llama_cpp._compaction_branch_states(stored, branch)] == [2]
    cleaned = llama_cpp._drop_promoted_thought_echo(branch)
    assert cleaned[3]["content"] == ""
    assert [s.recorded for s in llama_cpp._compaction_branch_states(stored, cleaned)] == [2]


def test_a_dropped_copy_anchors_where_the_copy_did():
    turn = {"role": "assistant", "content": _THOUGHT, "reasoning_content": _THOUGHT}
    cleaned = llama_cpp._drop_promoted_thought_echo([turn, {"role": "user", "content": "r"}])[0]
    assert llama_cpp._anchor_text(cleaned) == llama_cpp._anchor_text(turn) != ""


def test_the_token_count_prices_the_thought_once(monkeypatch):
    import asyncio

    sys.path.insert(0, os.path.dirname(__file__))
    from test_openai_auto_switch import _count_request, _count_tokens_backend
    from routes import inference as inference_routes

    _, counted = _count_tokens_backend(monkeypatch)
    backend = inference_routes.get_llama_cpp_backend()
    backend._preserve_thinking_default = True
    backend._chat_template = _QWEN4_TEMPLATE
    backend._chat_template_override = None
    backend._without_promoted_thought_echo = LlamaCppBackend._without_promoted_thought_echo.__get__(
        backend
    )
    payload = _count_request(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": _THOUGHT, "reasoning_content": _THOUGHT},
            {"role": "user", "content": "go on"},
        ]
    )
    asyncio.run(inference_routes.chat_count_tokens(payload, "tester"))
    assistant = _assistant(counted["messages"])
    assert assistant["reasoning_content"] == _THOUGHT and not assistant["content"]

    # A nested preserve_thinking=false keeps the copy, as generation does.
    payload = _count_request(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": _THOUGHT, "reasoning_content": _THOUGHT},
            {"role": "user", "content": "go on"},
        ],
        chat_template_kwargs = {"preserve_thinking": False},
    )
    asyncio.run(inference_routes.chat_count_tokens(payload, "tester"))
    assert _assistant(counted["messages"])["content"] == _THOUGHT
