# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.inference import tools  # noqa: E402
from core.inference.safetensors_agentic import run_safetensors_tool_loop  # noqa: E402
from core.inference.tool_loop_controller import RagSearchProgress  # noqa: E402
from test_llama_cpp_tool_loop import (  # noqa: E402
    _backend_and_payloads,
    _done,
    _finish,
    _sse,
    _structured_tool_call,
)

SEARCH = "search_knowledge_base"
CATALOG = [{"type": "function", "function": {"name": SEARCH}}]
MESSAGES = [{"role": "user", "content": "dig through my files"}]
NUDGE = "found no new passages"
WANTED = 8


def _size(messages, *_args, **_kwargs):
    return len(json.dumps(messages, default = str)) // 4


def _gguf(monkeypatch, budget, context):
    streams = [
        _structured_tool_call(SEARCH, {"query": f"q {i}"}, f"call_{i}") for i in range(WANTED)
    ]
    streams.append([_sse({"content": "The answer."}), _finish("stop"), _done()])
    backend, payloads = _backend_and_payloads(monkeypatch, streams)
    backend._effective_context_length = context
    monkeypatch.setattr(backend, "count_chat_tokens", _size)
    events = list(
        backend.generate_chat_completion_with_tools(
            messages = list(MESSAGES),
            tools = CATALOG,
            max_tool_iterations = budget,
            max_tokens = 512,
            context_overflow = "truncate_oldest",
            permission_mode = "off",
        )
    )
    return events, [_size(payload["messages"]) for payload in payloads]


def _safetensors(monkeypatch, budget, context):
    sizes = []

    def single_turn(messages, active_tools = None):
        sizes.append(_size(messages))
        if len(sizes) > WANTED or not active_tools:
            yield "The answer."
            return
        call = {"name": SEARCH, "arguments": {"query": f"q {len(sizes)}"}}
        yield f"<tool_call>{json.dumps(call)}</tool_call>"

    events = list(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = list(MESSAGES),
            tools = CATALOG,
            execute_tool = tools.execute_tool,
            cancel_event = threading.Event(),
            max_tool_iterations = budget,
            context_length = context,
            max_tokens = 512,
            permission_mode = "off",
        )
    )
    return events, sizes


def _search(
    monkeypatch,
    run,
    first_chunk,
    *,
    budget = 9999,
    context = 131072,
    words = 20,
):
    ran = []

    def fake(arguments, _scope):
        first = first_chunk(len(ran))
        ran.append(arguments["query"])
        if first is None:
            return "No matching chunks were found in the knowledge base."
        found = [
            {"chunkId": f"c{i}", "text": f"passage {i}. " + "word " * words}
            for i in range(first, first + 5)
        ]
        body = "\n\n".join(f"<chunk>\n{chunk['text']}\n</chunk>" for chunk in found)
        return body + tools.RAG_SOURCES_SENTINEL + json.dumps(found)

    monkeypatch.setattr(tools, "_search_knowledge_base", fake)
    events, sizes = run(monkeypatch, budget, context)
    results = [event["result"] for event in events if event.get("type") == "tool_end"]
    return ran, results, sizes


both_loops = pytest.mark.parametrize("run", [_gguf, _safetensors])


@both_loops
@pytest.mark.parametrize("budget, expected", [(9999, WANTED), (5, 5), (1, 1)])
def test_searches_run_until_the_tool_budget_is_spent(monkeypatch, run, budget, expected):
    ran, results, _ = _search(monkeypatch, run, lambda n: n * 5, budget = budget)
    assert len(ran) == expected
    assert not any(NUDGE in result for result in results)


@both_loops
@pytest.mark.parametrize("context", [4096, 16384])
def test_unlimited_searches_stay_inside_the_window(monkeypatch, run, context):
    ran, _, sizes = _search(monkeypatch, run, lambda n: n * 5, context = context, words = 300)
    assert len(ran) > 3
    assert max(sizes) <= context


@both_loops
@pytest.mark.parametrize(
    "first_chunk, first_nudge", [(lambda n: 0, 3), (lambda n: None, 2)], ids = ["repeats", "misses"]
)
def test_searches_that_find_nothing_new_are_nudged_not_refused(
    monkeypatch, run, first_chunk, first_nudge
):
    ran, results, _ = _search(monkeypatch, run, first_chunk)
    assert len(ran) == WANTED
    assert [NUDGE in result for result in results] == [i >= first_nudge for i in range(WANTED)]
    for result in results:
        _, marker, sources = result.partition(tools.RAG_SOURCES_SENTINEL)
        assert not marker or len(json.loads(sources)) == 5


@both_loops
def test_a_new_passage_clears_the_nudge(monkeypatch, run):
    _, results, _ = _search(monkeypatch, run, lambda n: 0 if n < 4 else 1)
    assert [i for i, result in enumerate(results) if NUDGE in result] == [3, 7]


@pytest.mark.parametrize(
    "tail",
    [
        "[1]",
        '["a.pdf"]',
        '[{"text": 5}]',
        '[{"chunkId": [1]}]',
        '[]\n__MCP_IMAGES__:[{"data": "aGk=", "mimeType": "image/png"}]',
    ],
)
def test_a_quoted_message_that_looks_like_a_source_map_is_left_alone(tail):
    result = f"[1.1.0 user] What does this log mean?{tools.RAG_SOURCES_SENTINEL}{tail}"
    assert RagSearchProgress().annotate("search_conversation", result) == result


def test_a_search_of_short_turns_is_not_cut_by_the_size_of_a_full_chunk(monkeypatch):
    from core.inference import tools
    from core.rag import config, conversation_archive

    asked = []

    def recall(
        _thread_id,
        _query,
        *,
        top_k,
        branch_messages = None,
    ):
        asked.append(top_k)
        return "turn " * 100 * top_k, []

    monkeypatch.setattr(conversation_archive, "enabled", lambda: True)
    monkeypatch.setattr(conversation_archive, "has_archive", lambda _thread_id: True)
    monkeypatch.setattr(conversation_archive, "recall", recall)
    monkeypatch.setattr(config, "CONVERSATION_ARCHIVE_TOP_K", 4)
    scope = {"thread_id": "t", "budget_tokens": config.CHUNK_TOKENS}
    count = lambda text: len(text.split())

    tools._search_conversation({"query": "the key"}, {**scope, "token_counter": count})
    assert asked == [4]
    asked.clear()
    # What does not fit is measured, and fewer turns are shown.
    tools._search_conversation(
        {"query": "the key"}, {**scope, "budget_tokens": 250, "token_counter": count}
    )
    assert asked == [4, 3, 2]
    asked.clear()
    tools._search_conversation({"query": "the key"}, scope)
    assert asked == [1]


def test_a_search_that_is_cut_to_the_room_embeds_its_query_once(monkeypatch):
    from core.inference import tools
    from core.rag import conversation_archive, embeddings, retrieval

    encoded = []

    def encode(texts, **_kwargs):
        encoded.append(texts)
        return [[1.0]], "model"

    def recall(_thread_id, query, *, top_k, **_kwargs):
        retrieval._query_vector(query, "model")
        return "turn " * 100 * top_k, []

    monkeypatch.setattr(embeddings, "encode_with_identity", encode)
    monkeypatch.setattr(conversation_archive, "enabled", lambda: True)
    monkeypatch.setattr(conversation_archive, "has_archive", lambda _thread_id: True)
    monkeypatch.setattr(conversation_archive, "recall", recall)
    scope = {"thread_id": "t", "budget_tokens": 150, "token_counter": lambda t: len(t.split())}

    assert tools._search_conversation({"query": "the key"}, scope).count("turn") == 100
    assert len(encoded) == 1
