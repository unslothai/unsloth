# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A thought the context window cut before any answer (no EOS) is not resumed: the reply ends with
the thought closed, and the thread's next request compacts, archives the thought for
search_conversation and starts with a note saying so."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_length_truncated_reasoning_continuation import (  # noqa: E402
    _LONG_THOUGHT,
    _WEB_SEARCH_TOOL,
    _done,
    _finish,
    _make_backend,
    _sse,
    _usage,
)

from core.inference import cut_thought  # noqa: E402
from core.inference.llama_cpp import _MAX_LENGTH_CONTINUATIONS  # noqa: E402

THREAD = "thread-cut"


@pytest.fixture(autouse = True)
def _fresh_markers():
    cut_thought._reset_for_tests()
    yield
    cut_thought._reset_for_tests()


@pytest.fixture
def persisted(monkeypatch):
    monkeypatch.setattr(cut_thought, "_persisted", lambda thread_id: True)


def _thought_cut(completion_tokens: int = 3_000) -> list[str]:
    return [
        _sse({"reasoning_content": _LONG_THOUGHT}),
        _finish("length"),
        _usage(completion_tokens),
        _done(),
    ]


_TEMPLATE_CLOSE = "\n</think>\n\n"


def _with_server_helpers(backend, monkeypatch):
    """Words stand in for tokens; the template closes a thought with Qwen3's marker."""

    def fake_post(path, body):
        if path == "/tokenize":
            return {"tokens": body["content"].split()}
        if path == "/detokenize":
            return {"content": " ".join(body["tokens"])}
        if path == "/apply-template":
            turn = body["messages"][-1]
            return {
                "prompt": f"<think>\n{turn['reasoning_content']}{_TEMPLATE_CLOSE}{turn['content']}"
            }
        return None

    monkeypatch.setattr(backend, "_llama_post_json", fake_post)
    return backend


def _plain(backend, **kwargs) -> list:
    return list(
        backend.generate_chat_completion(
            messages = [{"role": "user", "content": "Plan the migration"}],
            enable_thinking = True,
            thread_id = THREAD,
            **kwargs,
        )
    )


def test_the_cut_reply_ends_with_the_thought_closed_and_nothing_more(monkeypatch, persisted):
    payloads: list[dict] = []
    backend = _make_backend(monkeypatch, [_thought_cut()], payloads)

    events = _plain(backend)

    # llama-server is not asked to finish the thought or to answer.
    assert len(payloads) == 1
    texts = [e for e in events if isinstance(e, str)]
    assert texts[-1].endswith("</think>")
    assert [
        e["finish_reason"] for e in events if isinstance(e, dict) and e.get("type") == "metadata"
    ] == ["length"]


def test_the_cut_thought_is_cut_back_and_held_for_the_threads_next_request(monkeypatch, persisted):
    backend = _with_server_helpers(_make_backend(monkeypatch, [_thought_cut()], []), monkeypatch)

    _plain(backend)

    cut = cut_thought.take(THREAD)
    assert cut.thought == " ".join(_LONG_THOUGHT.split()[: -cut_thought.BACKTRACK_TOKENS])
    assert cut.close_marker == _TEMPLATE_CLOSE
    assert cut_thought.take(THREAD) is None


@pytest.mark.parametrize("tool_loop", [False, True])
def test_explicit_context_error_during_a_thought(monkeypatch, persisted, tool_loop):
    streams = [
        [
            _sse({"reasoning_content": _LONG_THOUGHT}),
            'data: {"error":{"code":"context_length_exceeded","message":"context window exceeded"}}\n',
        ]
    ]
    if tool_loop:
        streams.append([_sse({"content": "Migration staged."}), _finish("stop"), _done()])
    backend = _with_server_helpers(_make_backend(monkeypatch, streams, []), monkeypatch)
    if tool_loop:
        assert "Migration staged." in _content(_with_tools(backend))
    else:
        assert _plain(backend)[-1]["finish_reason"] == "length"
        assert cut_thought.take(THREAD).close_marker == _TEMPLATE_CLOSE


@pytest.mark.parametrize("run", [_plain, lambda backend: _with_tools(backend)])
def test_kv_starvation_during_reasoning_stays_an_error(monkeypatch, persisted, run):
    from core.inference.stream_errors import LlamaStreamError

    streams = [
        [
            _sse({"reasoning_content": _LONG_THOUGHT}),
            'data: {"error":{"message":"Context size has been exceeded."}}\n',
        ]
    ]
    with pytest.raises(LlamaStreamError, match = "Context size"):
        run(_make_backend(monkeypatch, streams, []))
    assert cut_thought.take(THREAD) is None


@pytest.mark.parametrize(
    "stream, kwargs",
    [
        ([_sse({"reasoning_content": "Short."}), _finish("stop"), _done()], {}),
        # An answer the window cut: there is something to continue.
        (
            [
                _sse({"reasoning_content": "Plan."}),
                _sse({"content": "Step 1"}),
                _finish("length"),
                _done(),
            ],
            {},
        ),
        # The caller's own Max Tokens ran out, not the window: resuming the thought is right.
        (_thought_cut(completion_tokens = 512), {"max_tokens": 512}),
        # The recovery request itself: once per thread.
        (_thought_cut(), {"record_cut_thought": False}),
    ],
)
def test_only_a_thought_the_window_cut_is_held(monkeypatch, persisted, stream, kwargs):
    backend = _make_backend(monkeypatch, [stream], [])

    _plain(backend, **kwargs)

    assert cut_thought.take(THREAD) is None


def _with_tools(backend, **kwargs) -> list:
    kwargs.setdefault("max_tool_iterations", 3)
    return list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "Plan the migration"}],
            tools = [_WEB_SEARCH_TOOL],
            enable_thinking = True,
            thread_id = THREAD,
            **kwargs,
        )
    )


def _content(events) -> str:
    return "".join(e["text"] for e in events if e.get("type") == "content")


def test_a_tool_turn_the_window_cut_is_held_for_the_threads_next_request(monkeypatch, persisted):
    streams = [_thought_cut() for _ in range(_MAX_LENGTH_CONTINUATIONS + 1)]
    backend = _with_server_helpers(_make_backend(monkeypatch, streams, []), monkeypatch)

    events = _with_tools(backend)

    cut = cut_thought.take(THREAD)
    assert cut is not None and cut.close_marker == _TEMPLATE_CLOSE
    assert "Lower the reasoning effort" not in _content(events)
    assert [e["finish_reason"] for e in events if e.get("type") == "metadata"] == ["length"]


@pytest.mark.parametrize(
    "policy,degraded", [("checkpoint", False), ("rolling", False), ("checkpoint", True)]
)
def test_archivable_tool_chat_defers_to_reset_immediately(monkeypatch, persisted, policy, degraded):
    payloads = []
    backend = _with_server_helpers(
        _make_backend(
            monkeypatch,
            [_thought_cut(3996), [_sse({"content": "Resumed."}), _finish("stop"), _done()]],
            payloads,
        ),
        monkeypatch,
    )
    monkeypatch.setattr("core.inference.llama_cpp._can_reset_epoch", lambda *a, **kw: True)
    monkeypatch.setattr("core.inference.llama_cpp._archive_is_degraded", lambda: degraded)
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *a, **kw: 100)
    events = _with_tools(backend, context_overflow = "truncate_oldest", context_policy = policy)
    if degraded or policy == "rolling":
        assert len(payloads) == 2 and "Resumed." in _content(events)
        return
    assert len(payloads) == 1
    assert events[-1]["finish_reason"] == "length"
    assert cut_thought.take(THREAD).close_marker == _TEMPLATE_CLOSE


def test_a_tool_turn_cut_across_retries_keeps_every_attempts_thought(monkeypatch, persisted):
    attempts = [f"attempt{i} " * 200 for i in range(_MAX_LENGTH_CONTINUATIONS + 1)]
    streams = [
        [_sse({"reasoning_content": thought}), _finish("length"), _usage(3_000), _done()]
        for thought in attempts
    ]
    backend = _with_server_helpers(_make_backend(monkeypatch, streams, []), monkeypatch)

    _with_tools(backend)

    cut = cut_thought.take(THREAD)
    assert cut is not None
    for i in range(len(attempts)):
        assert f"attempt{i}" in cut.thought


def test_a_tool_chat_with_recovery_disabled_ends_as_before(monkeypatch, persisted):
    streams = [_thought_cut() for _ in range(_MAX_LENGTH_CONTINUATIONS + 1)]
    backend = _make_backend(monkeypatch, streams, [])

    events = _with_tools(backend, record_cut_thought = False)

    assert cut_thought.take(THREAD) is None
    assert "Lower the reasoning effort" in _content(events)


def _record_cut_thought_args(route) -> list:
    import ast
    import inspect
    return [
        ast.unparse(kw.value)
        for node in ast.walk(ast.parse(inspect.getsource(route)))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func).endswith("generate_chat_completion_with_tools")
        for kw in node.keywords
        if kw.arg == "record_cut_thought"
    ]


def test_a_tool_chat_that_cannot_recover_keeps_the_exhaustion_message():
    from routes import inference as inference_route

    records = _record_cut_thought_args(inference_route.produce_openai_chat_completions)
    assert records == ["_cut_thought_recoverable(payload)"]
    assert _record_cut_thought_args(inference_route.anthropic_messages) == ["False"]
    for policy, recoverable in (("error", False), ("truncate_middle", False), (None, True)):
        payload = _continuation()
        payload.context_overflow = policy
        assert inference_route._cut_thought_recoverable(payload) is recoverable


def test_a_thread_studio_does_not_keep_is_left_alone(monkeypatch):
    monkeypatch.setattr(cut_thought, "_persisted", lambda thread_id: False)
    backend = _make_backend(monkeypatch, [_thought_cut()], [])

    _plain(backend)

    assert cut_thought.take(THREAD) is None


def test_a_stale_cut_is_dropped(monkeypatch, persisted):
    cut_thought.mark(THREAD, "old thought")
    real = cut_thought.time.monotonic
    monkeypatch.setattr(cut_thought.time, "monotonic", lambda: real() + cut_thought._TTL_S + 1)

    assert cut_thought.take(THREAD) is None


def _request(**kwargs):
    from models.inference import ChatCompletionRequest
    return ChatCompletionRequest(model = "local", thread_id = THREAD, stream = True, **kwargs)


def _continuation():
    """What the chat's automatic continuation sends after the cut: the thought to resume."""
    return _request(
        messages = [
            {"role": "user", "content": "Plan the migration"},
            {"role": "assistant", "content": "", "reasoning_content": _LONG_THOUGHT},
        ],
        continue_final_message = True,
        context_policy = "checkpoint",
    )


@pytest.fixture
def archived(monkeypatch, tmp_path):
    from core.inference import tools
    from state import tool_policy

    stored: list = []
    monkeypatch.setattr(
        cut_thought,
        "archive",
        lambda thread_id, thought: stored.append((thread_id, thought)) or True,
    )
    monkeypatch.setattr(tool_policy, "conversation_recall_allowed", lambda: True)
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(tmp_path))
    return stored


def _marked(thought = "Step 12 needs the ledger moved first", close = _TEMPLATE_CLOSE):
    cut_thought.mark(THREAD, thought, close)
    return thought


def test_the_next_request_finishes_the_thought_instead_of_resuming_it(persisted, archived):
    from routes import inference as inference_route

    thought = _marked()
    payload = _continuation()

    note, searchable, note_is_a_user_turn = inference_route._recover_cut_thought(payload)

    roles = [m.role for m in payload.messages]
    assert roles == ["user", "assistant", "user"]
    # Kept in the conversation as a finished thought: no answer, nothing left to resume.
    finished = payload.messages[1]
    assert finished.reasoning_content == thought and not finished.content
    assert payload.continue_final_message is False
    assert note_is_a_user_turn and payload.messages[-1].content == note
    assert payload.compact_context is True
    assert payload.context_overflow == "truncate_oldest"
    assert archived == [(THREAD, thought)]
    assert searchable is True


def test_the_note_names_the_search_and_the_transcript(persisted, archived, tmp_path):
    from routes import inference as inference_route

    thought = _marked()
    note, _, _ = inference_route._recover_cut_thought(_continuation())

    path = tmp_path / f"transcript-{THREAD}.md"
    assert f"{path} (lines " in note and "search_conversation" in note
    assert "reason further if needed" in note
    assert note.endswith("Original request: Plan the migration")
    transcript = path.read_text()
    assert "Plan the migration" in transcript
    assert (thought + _TEMPLATE_CLOSE) in transcript
    assert transcript.count(thought) == 1


def test_a_typed_next_message_keeps_it_and_gets_the_note_in_the_system_prompt(persisted, archived):
    from routes import inference as inference_route

    thought = _marked()
    payload = _request(
        messages = [
            {"role": "user", "content": "Plan the migration"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "go on"},
        ],
        context_policy = "checkpoint",
    )

    note, _, note_is_a_user_turn = inference_route._recover_cut_thought(payload)

    assert not note_is_a_user_turn
    assert [m.content for m in payload.messages if m.role == "user"] == [
        "Plan the migration",
        "go on",
    ]
    assert payload.messages[1].reasoning_content == thought
    assert payload.compact_context is True


def test_without_search_or_a_transcript_the_note_names_neither(persisted, monkeypatch):
    from routes import inference as inference_route

    monkeypatch.setattr(cut_thought, "archive", lambda thread_id, thought: False)
    from core.inference import compaction_transcript

    monkeypatch.setattr(compaction_transcript, "write", lambda *args, **kwargs: None)
    _marked()

    note, searchable, _ = inference_route._recover_cut_thought(_continuation())

    assert searchable is False
    assert "search_conversation" not in note and "transcript" not in note


def test_a_request_with_no_cut_is_untouched(archived):
    from routes import inference as inference_route

    payload = _continuation()

    assert inference_route._recover_cut_thought(payload) is None
    assert payload.continue_final_message is True and len(payload.messages) == 2
    assert archived == []


def test_a_caller_that_asked_for_errors_keeps_them(persisted, archived):
    from routes import inference as inference_route

    _marked()
    payload = _continuation()
    payload.context_overflow = "error"

    assert inference_route._recover_cut_thought(payload) is None
    assert payload.compact_context is None


@pytest.mark.parametrize(
    "template, close",
    [
        # Qwen3 / Qwen3.8
        (
            "{% for m in messages %}{% if m.role == 'assistant' %}<|im_start|>assistant\n<think>\n"
            "{{ m.reasoning_content }}\n</think>\n\n{{ m.content }}<|im_end|>{% endif %}{% endfor %}",
            "\n</think>\n\n",
        ),
        # Gemma 4
        (
            "{% for m in messages %}{% if m.role == 'assistant' %}<|turn>model\n<|channel>thought\n"
            "{{ m.reasoning_content }}\n<channel|>{{ m.content }}<turn|>{% endif %}{% endfor %}",
            "\n<channel|>",
        ),
        # Inkling 2
        (
            "{% for m in messages %}{% if m.role == 'assistant' %}<|message_model|><|content_thinking|>"
            "{{ m.reasoning_content }}<|end_message|><|message_model|><|content_text|>{{ m.content }}"
            "<|end_message|>{% endif %}{% endfor %}",
            "<|end_message|><|message_model|><|content_text|>",
        ),
    ],
)
def test_the_closing_marker_is_read_from_the_template(template, close):
    import jinja2
    compiled = jinja2.Environment().from_string(template)

    assert (
        cut_thought.close_marker_from_template(lambda messages: compiled.render(messages = messages))
        == close
    )


def test_a_template_that_drops_the_thought_gives_no_marker():
    assert (
        cut_thought.close_marker_from_template(lambda messages: "<|im_start|>assistant\nanswer")
        == ""
    )


@pytest.fixture
def conn(rag_home, rag_conn, stub_embeddings):
    return rag_conn


def _save_thread(thread_id, messages):
    from storage import studio_db
    studio_db.upsert_chat_thread(
        {
            "id": thread_id,
            "title": "t",
            "modelType": "base",
            "modelId": "local-model",
            "createdAt": 1,
        }
    )
    for index, message in enumerate(messages):
        studio_db.upsert_chat_message(
            {
                "id": f"{thread_id}-{index}",
                "threadId": thread_id,
                "role": message["role"],
                "content": [{"type": "text", "text": message["content"]}],
                "createdAt": index + 2,
            }
        )


def test_search_conversation_finds_the_cut_thought(conn):
    from core.rag import conversation_archive

    branch = [{"role": "user", "content": "Plan the migration"}]
    _save_thread(THREAD, branch)

    assert cut_thought.archive(THREAD, "Step 12 needs the ledger moved first, code ZEPHYR-4411.")

    # The live branch never carries reasoning, yet the thought is this thread's own.
    hit = conversation_archive.recall(THREAD, "ZEPHYR-4411", branch_messages = branch)
    assert hit is not None and "ZEPHYR-4411" in hit[0]


def test_an_answer_off_the_branch_is_still_filtered(conn):
    from core.rag import conversation_archive

    branch = [{"role": "user", "content": "Plan the migration"}]
    _save_thread(THREAD, branch)
    conversation_archive.archive_turns(
        THREAD,
        [
            {"role": "user", "content": "Plan the migration"},
            {"role": "assistant", "content": "A retried reply, code SIBLING-9090."},
        ],
    )

    hit = conversation_archive.recall(THREAD, "SIBLING-9090", branch_messages = branch)
    assert hit is None or "SIBLING-9090" not in hit[0]


def test_the_archive_and_the_marker_agree_on_the_thought_document():
    from core.rag import conversation_archive

    # core.rag cannot import core.inference, so the label is written in both; they must match.
    assert conversation_archive._CUT_THOUGHT_DOCUMENT == cut_thought.THOUGHT_DOCUMENT


@pytest.mark.parametrize(
    "context_length, prompt_tokens, max_tokens, requested, expected",
    [
        # Small window: half the room thinks, half answers.
        (1024, 0, None, None, 512),
        # Large window: a quarter of the room is kept for the answer.
        (32768, 768, None, None, 24000),
        # The caller's own budget still wins when it is smaller.
        (32768, 768, None, 2000, 2000),
        # A max_tokens below the room stops the reply first: nothing to add.
        (32768, 768, 4000, None, None),
        # No window or a prompt already over it: leave the request as it was.
        (0, 100, None, None, None),
        (1024, 2000, None, 300, 300),
    ],
)
def test_the_window_budget(context_length, prompt_tokens, max_tokens, requested, expected):
    assert (
        cut_thought.window_budget(context_length, prompt_tokens, max_tokens, requested) == expected
    )


@pytest.mark.parametrize("run", [_plain, _with_tools])
@pytest.mark.parametrize("width", [2048, 4096, 8192])
def test_saved_checkpoint_leaves_reasoning_to_the_model(monkeypatch, persisted, run, width):
    from core.inference import llama_cpp

    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *a, **kw: True)
    monkeypatch.setattr(llama_cpp, "_archive_write_failed", lambda: False)
    monkeypatch.setattr(llama_cpp, "_archive_is_degraded", lambda: False)
    automatic = {2048: 974, 4096: 2972, 8192: 6069}[width]
    monkeypatch.delenv("UNSLOTH_CHECKPOINT_REASONING", raising = False)
    for policy, mode, limit, expected in [
        ("checkpoint", None, None, None),
        ("checkpoint", None, 125, 125),
        ("checkpoint", "auto", None, automatic),
        ("checkpoint", "unlimited", None, None),
        ("checkpoint", "unlimited", 125, 125),
        ("rolling", "unlimited", None, automatic),
    ]:
        if mode:
            monkeypatch.setenv("UNSLOTH_CHECKPOINT_REASONING", mode)
        payloads = []
        backend = _make_backend(
            monkeypatch, [[_sse({"content": "Done"}), _finish("stop"), _done()]], payloads
        )
        backend._effective_context_length = width
        monkeypatch.setattr(backend, "count_chat_tokens", lambda *a, **kw: 100)
        run(
            backend,
            context_overflow = "truncate_oldest",
            context_policy = policy,
            thinking_budget_tokens = limit,
        )
        assert payloads[0].get("thinking_budget_tokens") == expected


@pytest.mark.parametrize("iterations,cuts", [(3, 1), (3, 2), (1, 2)])
def test_cut_after_search_resumes_in_place(monkeypatch, persisted, iterations, cuts):
    import test_llama_cpp_tool_loop as loop
    from core.inference import llama_cpp

    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *a, **kw: True)
    monkeypatch.setattr(llama_cpp, "_archive_write_failed", lambda: False)
    monkeypatch.setattr(llama_cpp, "_archive_is_degraded", lambda: False)
    monkeypatch.delenv("UNSLOTH_CHECKPOINT_REASONING", raising = False)
    calls = loop._record_tool_calls(monkeypatch, "The migration is due tomorrow.")
    sent = []
    backend = _make_backend(
        monkeypatch,
        [
            [loop._tool_call_sse("web_search", {"query": "migration"}, "first"), _done()],
            *[
                [
                    _sse({"reasoning_content": f"Checking the deadline, step {i}."}),
                    _finish("length"),
                    _usage(3900),
                    _done(),
                ]
                for i in range(cuts)
            ],
            [_sse({"content": "Done"}), _finish("stop"), _done()],
        ],
        sent,
    )
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *a, **kw: 100)
    events = _with_tools(
        backend,
        context_overflow = "truncate_oldest",
        context_policy = "checkpoint",
        max_tool_iterations = iterations,
    )
    reply = [e["text"] for e in events if e["type"] == "content"][-1]
    assert reply.rpartition("</think>")[2] == "Done"
    assert len(calls) == 1
    if iterations == 3:
        assert "thinking_budget_tokens" not in sent[1]
    assert "due tomorrow" in str(sent[-1]["messages"])
    assert str(sent[-1]["messages"]).count("Checking the deadline") == 1
    assert "Plan the migration" in str(sent[-1]["messages"])
    assert cut_thought.take(THREAD) is None


@pytest.mark.parametrize("multipart", [False, True])
def test_reset_restores_long_request_without_the_cut_reasoning(
    monkeypatch, persisted, archived, multipart
):
    from core.inference import llama_cpp
    from routes import inference

    payload = _continuation()
    task = "Retain the existing CLI.\n" + "\n".join(f"Check invoice {i}." for i in range(60))
    payload.messages[0].content = task
    _marked(_LONG_THOUGHT)
    note, _, resuming = inference._recover_cut_thought(payload)
    assert resuming
    _, messages, _ = inference._extract_content_parts(payload.messages)
    if multipart:
        messages[0]["content"] = [{"type": "text", "text": task}]
        messages.insert(0, {"role": "system", "content": "Report costs in euros."})
    monkeypatch.setattr(llama_cpp, "_archive_is_degraded", lambda: False)
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *a, **kw: True)
    monkeypatch.setattr(
        llama_cpp, "_archive_and_recall", lambda rows, *a, **kw: dict(conversation = rows, counts = {})
    )
    sent = []
    backend = _make_backend(
        monkeypatch, [[_sse({"content": "Done"}), _finish("stop"), _done()]], sent
    )
    backend._effective_context_length = 2048
    monkeypatch.setattr(backend, "count_chat_tokens", lambda rows, *a, **kw: len(str(rows)) // 4)
    events = list(
        backend.generate_chat_completion(
            messages = messages,
            thread_id = THREAD,
            context_overflow = payload.context_overflow,
            compact_context = payload.compact_context,
            recovering_thought = note,
            context_policy = "checkpoint",
        )
    )
    assert any(event.get("checkpoint_started") for event in events)
    fitted = sent[0]["messages"]
    assert [m["role"] for m in fitted] == ["system", "user"]
    assert fitted[0]["content"].count(note) == 1 and "invoice" not in fitted[0]["content"]
    if multipart:
        assert fitted[0]["content"].startswith("Report costs in euros.")
    assert fitted[-1] == messages[-3]


def test_a_resumed_thought_keeps_its_request_after_a_respawn(monkeypatch, persisted, archived):
    import httpx

    from core.inference import llama_cpp
    from routes import inference
    from test_llama_cpp_tool_loop import _make_backend  # Its streams can raise.

    monkeypatch.setattr(llama_cpp, "_archive_is_degraded", lambda: False)
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *a, **kw: True)
    monkeypatch.setattr(
        llama_cpp, "_archive_and_recall", lambda rows, *a, **kw: dict(conversation = rows, counts = {})
    )
    task = "Retain the existing CLI.\n" + "\n".join(f"Check invoice {i}." for i in range(60))

    def run(server_died):
        payload = _continuation()
        payload.messages[0].content = task
        _marked(_LONG_THOUGHT)
        note, _, _ = inference._recover_cut_thought(payload)
        dead = [httpx.ConnectError("server is down")] if server_died else []
        sent, respawned = [], []
        backend = _make_backend(
            monkeypatch, [*dead, [_sse({"content": "Done"}), _finish("stop"), _done()]], sent
        )
        backend._effective_context_length = 2048
        monkeypatch.setattr(backend, "_respawn_if_dead", lambda: respawned.append(1) or True)

        def count(rows, *a, **kw):
            if server_died and not respawned:
                raise httpx.ConnectError("server is down")
            return len(str(rows)) // 4

        monkeypatch.setattr(backend, "count_chat_tokens", count)
        list(
            backend.generate_chat_completion_with_tools(
                messages = inference._extract_content_parts(payload.messages)[1],
                tools = [_WEB_SEARCH_TOOL],
                thread_id = THREAD,
                context_overflow = payload.context_overflow,
                compact_context = payload.compact_context,
                recovering_thought = note,
                context_policy = "checkpoint",
            )
        )
        assert bool(respawned) == server_died
        return sent[-1]["messages"]

    fitted = run(server_died = True)
    assert fitted == run(server_died = False)
    assert fitted[-1]["content"] == task


@pytest.mark.parametrize("run", [_plain, _with_tools])
def test_two_cuts_resume_without_repeating_the_same_work(
    monkeypatch, persisted, archived, tmp_path, run
):
    from core.inference import llama_cpp
    from routes import inference as route

    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *a, **kw: True)
    monkeypatch.setattr(llama_cpp, "_archive_is_degraded", lambda: False)
    first = "Check invoice 7 against the settled receipts. " * 12
    second = "The receipts total 85. Reconcile the credit of 5 before writing. " * 12
    for index, text in enumerate((first, second, first)):
        streams = [[_sse({"reasoning_content": text}), _finish("length"), _usage(3996), _done()]]
        backend = _with_server_helpers(_make_backend(monkeypatch, streams, []), monkeypatch)
        monkeypatch.setattr(backend, "count_chat_tokens", lambda *a, **kw: 100)
        events = run(
            backend,
            context_overflow = "truncate_oldest",
            context_policy = "checkpoint",
            recovering_thought = index > 0,
        )
        assert events[-1]["reasoning_checkpoint"] is (index < 2)
        payload = _continuation()
        recovery = route._recover_cut_thought(payload)
        if index == 2:
            assert recovery is None
        else:
            assert recovery and payload.compact_context and not payload.continue_final_message
            transcript = (tmp_path / f"transcript-{THREAD}.md").read_text()
            assert text.strip() in transcript
            assert archived[-1][1] != text.strip()


@pytest.mark.parametrize("run", [_plain, _with_tools])
def test_failed_checkpoint_keeps_answer_room(monkeypatch, persisted, run):
    from core.inference import llama_cpp

    monkeypatch.setenv("UNSLOTH_CHECKPOINT_REASONING", "unlimited")

    sent = []
    backend = _make_backend(
        monkeypatch, [[_sse({"content": "Done"}), _finish("stop"), _done()]], sent
    )
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *a, **kw: 100)
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *a, **kw: True)
    monkeypatch.setattr(llama_cpp, "_archive_write_failed", lambda: False)
    monkeypatch.setattr(llama_cpp, "_archive_is_degraded", lambda: True)

    run(
        backend,
        context_overflow = "truncate_oldest",
        context_policy = "checkpoint",
        compact_context = True,
    )
    assert sent[0]["thinking_budget_tokens"] == 2972


@pytest.mark.parametrize("limit", [None, 125])
def test_same_size_respawn_preserves_checkpoint_budget(monkeypatch, persisted, limit):
    import httpx
    from core.inference import llama_cpp

    sent = []
    backend = _make_backend(
        monkeypatch, [[], [_sse({"content": "Done"}), _finish("stop"), _done()]], sent
    )
    stream = backend._stream_with_retry

    def disconnect(*args, **kwargs):
        if not sent:
            with stream(*args, **kwargs):
                raise httpx.ConnectError("server restarted")
        return stream(*args, **kwargs)

    monkeypatch.setenv("UNSLOTH_CHECKPOINT_REASONING", "unlimited")
    monkeypatch.setattr(backend, "_stream_with_retry", disconnect)
    monkeypatch.setattr(backend, "_maybe_recover_from_mtp_crash", lambda _: False)
    monkeypatch.setattr(backend, "_respawn_if_dead", lambda: True)
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *a, **kw: 100)
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *a, **kw: True)
    monkeypatch.setattr(llama_cpp, "_archive_is_degraded", lambda: False)
    _plain(
        backend,
        context_overflow = "truncate_oldest",
        context_policy = "checkpoint",
        thinking_budget_tokens = limit,
    )
    assert [p.get("thinking_budget_tokens") for p in sent] == [limit, limit]


def test_a_thinking_request_asks_llama_server_to_close_the_thought_in_time(monkeypatch):
    payloads: list[dict] = []
    backend = _make_backend(monkeypatch, [_thought_cut()], payloads)
    backend._effective_context_length = 1024

    _plain(backend)

    budget = payloads[0]["thinking_budget_tokens"]
    assert 0 < budget <= 512


def test_a_request_with_thinking_off_gets_no_budget(monkeypatch):
    payloads: list[dict] = []
    backend = _make_backend(monkeypatch, [_thought_cut()], payloads)

    list(
        backend.generate_chat_completion(
            messages = [{"role": "user", "content": "Plan the migration"}],
            enable_thinking = False,
            thread_id = THREAD,
        )
    )

    assert "thinking_budget_tokens" not in payloads[0]


def test_the_route_reparses_and_archives_off_the_event_loop():
    """The recovery rewrites messages an auto-switch may already have parsed, and its archive embeds a
    window-sized thought: the route drops that parse and runs the recovery in a thread."""
    import ast
    import inspect

    from routes import inference as inference_route

    tree = ast.parse(inspect.getsource(inference_route.produce_openai_chat_completions))
    source = ast.unparse(tree)
    assert "await asyncio.to_thread(_recover_cut_thought, payload)" in source
    guards = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "_cut_recovery is not None"
    ]
    assert any(
        isinstance(stmt, ast.Assign) and ast.unparse(stmt) == "_pre_parsed = None"
        for guard in guards
        for stmt in guard.body
    )


def test_recent_cuts_share_a_memory_bound(persisted, monkeypatch):
    monkeypatch.setattr(cut_thought, "_pending", {})
    monkeypatch.setattr(cut_thought, "_taken", {})
    monkeypatch.setattr(cut_thought, "_CACHE_BYTES", 4096, raising = False)
    cut_thought.mark("done", "x" * 1600)
    cut_thought.take("done")
    cut_thought.mark("previous", "x" * 1600)
    assert cut_thought.mark("newest", "x" * 1600)
    assert cut_thought.recent("done") is None
    assert cut_thought.take("previous") and cut_thought.take("newest")
    assert not cut_thought.mark("huge", "x" * 4097)


def test_expired_cuts_do_not_pile_up(persisted, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(cut_thought.time, "monotonic", lambda: clock[0])
    cut_thought.mark("thread-a", "a thought")
    cut_thought.take("thread-a")
    cut_thought.mark("thread-b", "an abandoned thought")

    clock[0] += cut_thought._TTL_S + 1
    cut_thought.mark("thread-c", "a new thought")

    assert [thread for _, thread in cut_thought._pending] == ["thread-c"]
    assert not cut_thought._taken


def test_another_account_cannot_take_a_threads_cut_thought(persisted):
    from utils.account_context import AccountContext, OWNER, bind_account, reset_account

    alice = AccountContext("acct-alice", "alice")
    mallory = AccountContext("acct-mallory", "mallory")

    token = bind_account(alice)
    try:
        assert cut_thought.mark("thread-shared", "alice's private reasoning")
    finally:
        reset_account(token)

    token = bind_account(mallory)
    try:
        assert cut_thought.take("thread-shared") is None
        assert cut_thought.recent("thread-shared") is None
    finally:
        reset_account(token)

    token = bind_account(alice)
    try:
        assert cut_thought.take("thread-shared").thought == "alice's private reasoning"
        assert cut_thought.recent("thread-shared").thought == "alice's private reasoning"
    finally:
        reset_account(token)

    token = bind_account(OWNER)
    try:
        assert cut_thought.take("thread-shared") is None
    finally:
        reset_account(token)


from test_sf_client_tools_passthrough import _collect_sse, _install, _LoopBackend, _Request  # noqa: E402


class _MlxBackend(_LoopBackend):
    def __init__(self, responder, **kwargs):
        super().__init__(responder, **kwargs)
        self.models["sf-model"]["is_mlx"] = True
        self.fits: list = []

    def compact_chat_context(self, messages, **kwargs):
        self.fits.append(kwargs)
        return {
            "messages": list(messages),
            "system_prompt": kwargs.get("system_prompt"),
            "events": [],
        }


def _mlx_chat(
    monkeypatch,
    backend,
    payload,
    studio_tools = None,
    tools_on = None,
):
    import asyncio

    import routes.inference as inf

    _install(monkeypatch, backend, supports_reasoning = True)
    if studio_tools is not None:
        on = bool(studio_tools) if tools_on is None else tools_on
        monkeypatch.setattr(inf, "_effective_enable_tools", lambda payload: on)

        async def select(*_a, **_k):
            return studio_tools

        monkeypatch.setattr(inf, "_select_request_tools", select)
    response = asyncio.run(
        inf.openai_chat_completions(payload, request = _Request(), current_subject = "u")
    )
    if payload.stream:
        _collect_sse(response)


_SEARCH = [{"type": "function", "function": {"name": "search_conversation", "parameters": {}}}]


@pytest.mark.parametrize("tools", [None, _SEARCH], ids = ["plain", "tool-loop"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "max_tokens, finish, spent, answer, held",
    [
        (None, "length", 2_039, "", True),
        (3_000, "length", 3_000, "", False),
        (None, "stop", 3_000, "", False),
        (None, "length", 1_500, "", False),
        (None, "length", 3_000, "</think>An answer", False),
    ],
)
def test_an_mlx_thought_only_the_window_cut_is_held(
    monkeypatch, persisted, stream, max_tokens, finish, spent, answer, held, tools
):
    stats = {"usage": {"prompt_tokens": 9, "completion_tokens": spent}, "finish_reason": finish}
    backend = _MlxBackend(lambda m, t: ["<think>" + _LONG_THOUGHT + answer], stats = stats)
    payload = _request(
        messages = [{"role": "user", "content": "Plan the migration"}], max_tokens = max_tokens
    )
    payload.stream = stream
    _mlx_chat(monkeypatch, backend, payload, tools)
    cut = cut_thought.take(THREAD)
    assert (cut.thought if cut else None) == (_LONG_THOUGHT.strip() if held else None)


_RUN_SEARCH = '<think>Checking docs</think><tool_call>{"name": "search_conversation", "arguments": {}}</tool_call>'


@pytest.mark.parametrize(
    "last, held",
    [
        ([], None),
        (["<think>" + _LONG_THOUGHT], _LONG_THOUGHT.strip()),
        (
            [
                '<think>plan</think><tool_call>{"name": "search_conversation", "arguments": {"q": "<think>'
            ],
            None,
        ),
        (["<think>first</think>\n<think>" + _LONG_THOUGHT], "first" + _LONG_THOUGHT.strip()),
    ],
    ids = ["empty", "cut", "cut-call", "cut-second-block"],
)
@pytest.mark.parametrize(
    "first",
    [_RUN_SEARCH, "<think>Let me search for that right now.</think>"],
    ids = ["tool", "re-prompt"],
)
@pytest.mark.parametrize("stream", [False, True])
def test_after_a_turn_ended_only_the_last_turns_cut_thought_is_held(
    monkeypatch, persisted, stream, first, last, held
):
    turns = iter([[first], last])
    stats = [
        {"usage": {"prompt_tokens": 600, "completion_tokens": n}, "finish_reason": f}
        for n, f in ((2_000, "stop"), (1_500, "length"))
    ]
    backend = _MlxBackend(lambda m, t: next(turns), stats = stats)
    monkeypatch.setattr("core.inference.tools.execute_tool", lambda *a, **k: "found")
    payload = _request(
        messages = [{"role": "user", "content": "Plan"}],
        max_tokens = 3_000,
        permission_mode = "full",
        nudge_tool_calls = True,
    )
    payload.stream = stream
    _mlx_chat(monkeypatch, backend, payload, _SEARCH)
    assert len(backend.calls) == 2
    cut = cut_thought.take(THREAD)
    assert (cut.thought if cut else None) == held


@pytest.mark.parametrize(
    "tail, spans, held",
    [
        ("", (), False),
        ("", ((3, 4),), True),
        (" ok", ((3, 4),), False),
        (" ok <think>b</think>", ((3, 4), (26, 1)), True),
    ],
)
def test_a_normalized_turn_holds_a_thought_only_where_its_spans_say(tail, spans, held):
    from core.inference.chat_template_helpers import ThoughtSpans
    from core.inference.orchestrator import _thought_left_open

    text = ThoughtSpans("Hi <think>plan</think>" + tail)
    text.thought_spans = spans
    assert _thought_left_open(text) is held


def test_the_next_mlx_request_compacts_with_the_note_and_can_search(
    monkeypatch, persisted, archived
):
    thought = _marked()
    backend = _MlxBackend(lambda m, t: ["Done."], stats = {"finish_reason": "stop"})
    # Tools off: only the archived thought reopens the loop for search_conversation.
    _mlx_chat(monkeypatch, backend, _continuation(), studio_tools = _SEARCH, tools_on = False)

    sent = backend.calls[-1]["messages"]
    assert sent[-2]["role"] == "assistant" and sent[-2].get("reasoning_content") == thought
    assert "reason further if needed" in sent[-1]["content"]
    assert backend.fits[0]["tool_loop"] is True and backend.fits[0]["force_reset"] is True
    assert cut_thought.take(THREAD) is None
