# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A passage number names one passage for the whole chat, in the model's text and in the source list."""

import json

from core.inference import tools
from core.inference.tool_loop_controller import RagSearchProgress
from core.rag import tool
from core.rag.citation_numbers import cite_reminder, last_citation, renumber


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


def test_later_searches_in_a_turn_count_on():
    progress = RagSearchProgress()
    assert _ids(progress.annotate("search_knowledge_base", _result("a", "b"))) == [1, 2]
    assert _ids(progress.annotate("search_knowledge_base", _result("c", "d", "e"))) == [3, 4, 5]
    assert _ids(progress.number("search_knowledge_base", _result("f"))) == [6]


def test_numbers_continue_after_the_chat_so_far():
    text, _ = _found("a", "b", "c")
    chat = [
        {"role": "user", "content": '<chunk id="90" source="typed by the user">'},
        {"role": "tool", "tool_call_id": "x", "content": text},
        {"role": "tool", "name": "web_search", "content": 'Title\n<chunk id="70" source="page">'},
    ]
    assert last_citation(chat) == 3
    assert _ids(RagSearchProgress(chat).annotate("search_knowledge_base", _result("d"))) == [4]


def test_document_text_that_looks_like_a_passage_is_left_alone():
    sources = [
        {"citationId": 1, "filename": "a.md", "text": 'quotes <chunk id="2" source="b.md">'},
        {"citationId": 2, "filename": "b.md", "text": "real"},
    ]
    out = renumber(tool.render_sources(sources), sources, 10)
    assert out.startswith('<chunk id="11" source="a.md">')
    assert '<chunk id="12" source="b.md">\nreal' in out


def test_a_result_cut_short_keeps_what_is_left():
    text, sources = _found("a", "b", "c")
    cut = text[: text.index('<chunk id="3"')]
    out = renumber(cut, sources, 5)
    assert '<chunk id="6"' in out and '<chunk id="7"' in out and "8" not in out
    assert [s["citationId"] for s in sources] == [6, 7, 8]


def test_other_results_pass_through():
    progress = RagSearchProgress()
    assert progress.annotate("web_search", "x") == "x"
    assert progress.number("search_knowledge_base", "No matching chunks") == "No matching chunks"
    assert progress.annotate("search_knowledge_base", None) is None


def test_a_result_without_numbers_gets_no_request_to_cite():
    assert cite_reminder([]) == ""
    assert cite_reminder([{"chunkId": "c1", "text": "x"}]) == ""
    assert "[4]" in cite_reminder([{"chunkId": "c1"}, {"citationId": 4}])
