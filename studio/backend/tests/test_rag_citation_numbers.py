# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A passage number names one passage for the whole chat, in the model's text and in the source list."""

import json

from core.inference import tools
from core.inference.tool_loop_controller import RagSearchProgress
from core.rag import document_query, tool
from core.rag.citation_numbers import last_citation, renumber


def _found(*names):
    sources = [
        {"citationId": i, "chunkId": name, "filename": f'{name} "x".md', "text": f"text of {name}"}
        for i, name in enumerate(names, 1)
    ]
    return tool.render_sources(sources), sources


def _result(*names):
    text, sources = _found(*names)
    return text + tools.RAG_SOURCES_SENTINEL + json.dumps(sources)


def _ids(result):
    text, _, payload = result.partition(tools.RAG_SOURCES_SENTINEL)
    listed = [source["citationId"] for source in json.loads(payload)]
    assert [n for n in listed if f'<chunk id="{n}" source=' in text] == listed
    return listed


def test_numbers_continue_after_the_chat_so_far():
    text, _ = _found("a", "b", "c")
    chat = [
        {"role": "user", "content": '<chunk id="90" source="typed by the user">'},
        {"role": "tool", "tool_call_id": "x", "content": text},
        {"role": "tool", "name": "web_search", "content": 'Title\n<chunk id="70" source="page">'},
    ]
    assert last_citation(chat) == 3
    progress = RagSearchProgress(chat)
    assert _ids(progress.annotate("search_knowledge_base", _result("d", "e"))) == [4, 5]
    assert _ids(progress.annotate("search_knowledge_base", _result("f"))) == [6]
    progress.count_from([{"role": "tool", "content": _found(*"abcdefgh")[0]}])
    assert _ids(progress.annotate("search_knowledge_base", _result("g"))) == [9]


def test_document_text_that_looks_like_a_passage_is_left_alone():
    sources = [
        {"citationId": 1, "filename": "a.md", "text": 'quotes <chunk id="2" source="b.md">'},
        {"citationId": 2, "filename": "b.md", "text": "real"},
    ]
    out = renumber(tool.render_sources(sources), sources, 10)
    assert out.startswith('<chunk id="11" source="a.md">')
    assert '<chunk id="12" source="b.md">\nreal' in out


def test_another_tools_output_never_sets_the_numbers():
    text, _ = _found("a", "b")
    lookalike = '<chunk id="{}" source="page">'
    chat = [
        {"role": "tool", "name": "search_knowledge_base", "content": text},
        {"role": "tool", "name": "web_search", "content": lookalike.format(900)},
        # Past Python's limit for int(), so reading it would fail every later turn.
        {"role": "tool", "content": lookalike.format("9" * 5000)},
    ]
    assert last_citation(chat) == 2


def test_a_chat_searches_a_limited_number_of_knowledge_bases():
    ids = [f"kb{i}" for i in range(80)]
    assert document_query.picked_kb_ids({"kb_id": "kb0", "kb_ids": [*ids, None, 3]}) == ids[:50]
