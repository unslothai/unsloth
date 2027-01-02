# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""whole-document mode injects fitting thread files in full and in order without query embedding."""

import json
import re
import sqlite3
from types import SimpleNamespace

import pytest

from core.rag import chunking, parsers, store, tool
from core.rag.chunking import Chunk
from core.rag.citation_numbers import CITE_REMINDER
from core.inference import tools as inf_tools
from storage import rag_db


def _shared_setup_1(fake_search, monkeypatch):
    monkeypatch.setattr(tool, "search_for_autoinject", fake_search)
    injected = _injected_text(
        inf_tools.build_rag_autoinject(
            _convo(),
            {
                "thread_id": "t1",
                "project_id": "p1",
                "autoinject": False,
                "context_length": 8192,
                "response_headroom": 1024,
            },
        )
    )
    return injected


def _shared_setup_2(monkeypatch):
    monkeypatch.setattr(
        tool,
        "search_for_autoinject",
        lambda **kw: (_ for _ in ()).throw(AssertionError("retrieval should not run")),
    )


# The whole-doc path never reads vectors; dimension must only be consistent per connection.
_VEC = [0.1, 0.2, 0.3, 0.4]


def _chunk(
    text,
    index = 0,
    page = None,
    source_page = 0,
    tokens = None,
    start = 0,
    end = None,
    whole_tokens = None,
):
    return Chunk(
        text = text,
        token_count = tokens if tokens is not None else len(text.split()),
        page_number = page,
        source_page_index = source_page,
        chunk_index = index,
        page_char_start = start,
        page_char_end = len(text) if end is None else end,
        whole_document_token_count = whole_tokens,
    )


def _add_doc(
    conn,
    scope,
    doc_id,
    filename,
    sha,
    texts,
    *,
    status = "completed",
    tokens = None,
    pages = None,
):
    page_indices = {}
    cursors = {}
    chunks = []
    for i, text in enumerate(texts):
        page = pages[i] if pages else None
        source_page = page_indices.setdefault(page, len(page_indices))
        start = cursors.get(source_page, 0)
        end = start + len(text)
        chunks.append(
            _chunk(
                text,
                i,
                page = page,
                source_page = source_page,
                tokens = (tokens[i] if tokens else None),
                start = start,
                end = end,
            )
        )
        cursors[source_page] = end + 1
    vectors = [list(_VEC) for _ in texts]
    store.create_document(conn, scope = scope, filename = filename, sha256 = sha, document_id = doc_id)
    store.add_chunks(conn, scope, doc_id, chunks, vectors)
    store.set_document_status(conn, doc_id, status, num_chunks = len(texts))


def _injected_text(result) -> str:
    """The text spliced into the conversation as the synthetic tool result, without the request to cite."""
    tool_msg = next(m for m in result["messages"] if m.get("role") == "tool")
    return tool_msg["content"].removesuffix(CITE_REMINDER.format(example = 1))


# ── store.all_chunks_for_scope ───────────────────────────────────────


def test_schema_upgrade_adds_chunk_offsets():
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE chunks(id TEXT PRIMARY KEY, document_id TEXT, scope TEXT, "
        "chunk_index INTEGER, text TEXT, page_number INTEGER, source_page_index INTEGER, "
        "token_count INTEGER, kind TEXT, pdf_regions_json TEXT)"
    )
    rag_db._ensure_schema(conn)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
    conn.close()
    assert {"page_char_start", "page_char_end", "whole_document_token_count"} <= columns


def test_all_chunks_for_scope_orders_by_document_then_index(rag_conn):
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "d1", "first.pdf", "h1", ["a", "b", "c"])
    _add_doc(rag_conn, scope, "d2", "second.pdf", "h2", ["x", "y"])
    rows = store.all_chunks_for_scope(rag_conn, scope)
    assert [r["id"] for r in rows] == ["d1:0", "d1:1", "d1:2", "d2:0", "d2:1"]
    assert rows[0]["filename"] == "first.pdf"
    assert rows[-1]["filename"] == "second.pdf"
    assert rows[0]["text"] == "a"
    assert (rows[0]["page_char_start"], rows[0]["page_char_end"]) == (0, 1)


def test_copy_document_index_preserves_chunk_offsets(rag_conn):
    scope = store.thread_scope("t1")
    store.create_document(
        rag_conn, scope = scope, filename = "source.txt", sha256 = "h1", document_id = "src"
    )
    store.add_chunks(
        rag_conn,
        scope,
        "src",
        [_chunk("overlap", start = 4, end = 11, whole_tokens = 5)],
        [_VEC],
    )
    store.create_document(
        rag_conn, scope = scope, filename = "copy.txt", sha256 = "h2", document_id = "dst"
    )
    store.copy_document_index(rag_conn, store.get_document(rag_conn, "src"), "dst", scope)
    row = rag_conn.execute(
        "SELECT page_char_start, page_char_end, whole_document_token_count "
        "FROM chunks WHERE document_id='dst'"
    ).fetchone()
    assert (row["page_char_start"], row["page_char_end"], row["whole_document_token_count"]) == (
        4,
        11,
        5,
    )


def test_all_chunks_for_scope_excludes_non_completed(rag_conn):
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "done", "done.pdf", "h1", ["ready"])
    _add_doc(rag_conn, scope, "pend", "pend.pdf", "h2", ["indexing"], status = "pending")
    rows = store.all_chunks_for_scope(rag_conn, scope)
    assert [r["id"] for r in rows] == ["done:0"]


def test_all_chunks_for_scope_empty_scope(rag_conn):
    assert store.all_chunks_for_scope(rag_conn, store.thread_scope("nope")) == []


def test_all_chunks_for_scope_isolates_scopes(rag_conn):
    _add_doc(rag_conn, store.thread_scope("t1"), "d1", "f", "h1", ["mine"])
    _add_doc(rag_conn, store.thread_scope("t2"), "d2", "f", "h2", ["theirs"])
    rows = store.all_chunks_for_scope(rag_conn, store.thread_scope("t1"))
    assert [r["text"] for r in rows] == ["mine"]


def test_scope_token_estimate_sums_without_hydrating(rag_conn):
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "d1", "a.pdf", "h1", ["alpha", "bravo"], tokens = [10, 20])
    _add_doc(rag_conn, scope, "d2", "b.pdf", "h2", ["x" * 40], tokens = [0])
    _add_doc(rag_conn, scope, "d3", "c.pdf", "h3", ["pending"], status = "pending", tokens = [99])
    assert store.scope_token_estimate(rag_conn, scope) == 10 + 20 + 10
    assert store.scope_token_estimate(rag_conn, store.thread_scope("none")) == 0


def test_scope_token_estimate_matches_row_sum(rag_conn):
    from core.rag.tool import _row_token_count

    scope = store.thread_scope("t1")
    _add_doc(
        rag_conn, scope, "d1", "a.pdf", "h1", ["a long-ish chunk body here", "tail"], tokens = [0, 5]
    )
    rows = store.all_chunks_for_scope(rag_conn, scope)
    assert store.scope_token_estimate(rag_conn, scope) == sum(_row_token_count(r) for r in rows)


def test_whole_document_context_returns_full_text_and_sources(rag_conn):
    scope = store.thread_scope("t1")
    _add_doc(
        rag_conn,
        scope,
        "d1",
        "report.pdf",
        "h1",
        ["chapter one body", "chapter two body"],
        pages = [1, 2],
    )
    result = tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000)
    assert result is not None
    text, sources = result
    assert "chapter one body" in text
    assert "chapter two body" in text
    assert '<chunk id="1"' in text
    assert '<chunk id="2"' in text
    assert text.index("chapter one") < text.index("chapter two")
    assert [s["citationId"] for s in sources] == [1, 2]
    assert all(s["filename"] == "report.pdf" for s in sources)
    assert all(s["score"] is None for s in sources)
    assert [s["page"] for s in sources] == [1, 2]
    assert [s["chunkId"] for s in sources] == ["d1:0", "d1:1"]


def test_whole_document_context_none_over_budget(rag_conn):
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "d1", "big.pdf", "h1", ["huge"], tokens = [50_000])
    assert tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000) is None
    assert tool.whole_document_context(scope_thread_id = "t1", max_tokens = 100_000) is not None


def test_whole_document_context_none_when_empty(rag_conn):
    assert tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000) is None


def test_whole_document_context_non_positive_budget_returns_none(rag_conn):
    # A non-positive budget disables whole-doc rather than injecting everything unbounded.
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "d1", "a.pdf", "h1", ["tiny body"])
    assert tool.whole_document_context(scope_thread_id = "t1", max_tokens = 0) is None
    assert tool.whole_document_context(scope_thread_id = "t1", max_tokens = -5) is None


def test_whole_document_context_none_without_scope(rag_conn):
    assert tool.whole_document_context(max_tokens = 6000) is None


def test_whole_document_context_null_token_count_enforces_budget(rag_conn):
    big = "word " * 20_000
    _add_doc(rag_conn, store.thread_scope("t1"), "d1", "big.pdf", "h1", [big], tokens = [None])
    assert tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000) is None
    assert tool.whole_document_context(scope_thread_id = "t1", max_tokens = 1_000_000) is not None


def test_whole_document_context_spans_multiple_docs(rag_conn):
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "d1", "a.pdf", "h1", ["alpha text"])
    _add_doc(rag_conn, scope, "d2", "b.pdf", "h2", ["bravo text"])
    text, sources = tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000)
    assert "alpha text" in text and "bravo text" in text
    assert {s["filename"] for s in sources} == {"a.pdf", "b.pdf"}


def test_whole_document_context_reads_each_overlapping_line_once(rag_conn):
    lines = [f"R{i:03d} | Travel | Vendor number {i} | ${i}.00" for i in range(1, 71)]
    pages = parsers.parse_text("\n".join(lines))
    chunks = chunking.chunk_pages(pages, max_tokens = 200, overlap = 32, count = lambda t: len(t.split()))
    assert len(chunks) > 1
    store.create_document(
        rag_conn, scope = store.thread_scope("t1"), filename = "exp.docx", sha256 = "h1", document_id = "d1"
    )
    store.add_chunks(rag_conn, store.thread_scope("t1"), "d1", chunks, [list(_VEC) for _ in chunks])
    store.set_document_status(rag_conn, "d1", "completed", num_chunks = len(chunks))
    text, sources = tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000)
    assert re.findall(r"R\d{3}", text) == [f"R{i:03d}" for i in range(1, 71)]
    assert [s["chunkId"] for s in sources] == [f"d1:{i}" for i in range(len(chunks))]


def test_whole_document_context_keeps_text_repeated_on_the_next_page(rag_conn):
    _add_doc(
        rag_conn,
        store.thread_scope("t1"),
        "d1",
        "report.pdf",
        "h1",
        ["page one body\nACME Confidential", "ACME Confidential\npage two body"],
        pages = [1, 2],
    )
    text, _sources = tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000)
    assert text.count("ACME Confidential") == 2


def test_whole_document_context_keeps_indentation_after_overlap(rag_conn):
    page = "paragraph\nshared line\n    indented code"
    overlap = page.index("shared line")
    chunks = [
        _chunk(page[: page.index("\n    indented code")], end = page.index("\n    indented code")),
        _chunk(page[overlap:], 1, start = overlap, end = len(page)),
    ]
    store.create_document(
        rag_conn,
        scope = store.thread_scope("t1"),
        filename = "code.md",
        sha256 = "h1",
        document_id = "d1",
    )
    store.add_chunks(rag_conn, store.thread_scope("t1"), "d1", chunks, [list(_VEC) for _ in chunks])
    store.set_document_status(rag_conn, "d1", "completed", num_chunks = len(chunks))
    _text, sources = tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000)
    assert sources[1]["text"] == "    indented code"


def test_whole_document_context_keeps_matching_text_without_actual_overlap(rag_conn):
    page = "section\nTOTAL\nTOTAL\nnext"
    second_start = page.index("TOTAL", page.index("TOTAL") + 1)
    chunks = [
        _chunk(page[: second_start - 1], end = second_start - 1),
        _chunk(page[second_start:], 1, start = second_start, end = len(page)),
    ]
    store.create_document(
        rag_conn,
        scope = store.thread_scope("t1"),
        filename = "totals.txt",
        sha256 = "h1",
        document_id = "d1",
    )
    store.add_chunks(rag_conn, store.thread_scope("t1"), "d1", chunks, [list(_VEC) for _ in chunks])
    store.set_document_status(rag_conn, "d1", "completed", num_chunks = len(chunks))
    text, _sources = tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000)
    assert text.count("TOTAL") == 2


def test_whole_document_context_removes_overlap_inside_unbroken_text(rag_conn):
    page = "0123456789" * 8
    chunks = chunking.chunk_pages(parsers.parse_text(page), max_tokens = 20, overlap = 5, count = len)
    assert len(chunks) > 1
    store.create_document(
        rag_conn,
        scope = store.thread_scope("t1"),
        filename = "data.txt",
        sha256 = "h1",
        document_id = "d1",
    )
    store.add_chunks(rag_conn, store.thread_scope("t1"), "d1", chunks, [list(_VEC) for _ in chunks])
    store.set_document_status(rag_conn, "d1", "completed", num_chunks = len(chunks))
    _text, sources = tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000)
    assert "".join(source["text"] for source in sources) == page


def test_whole_document_context_budgets_deoverlapped_content(rag_conn):
    page = " ".join(f"word{i}" for i in range(30))
    chunks = chunking.chunk_pages(parsers.parse_text(page), max_tokens = 30, overlap = 10, count = len)
    previous_end = 0
    unique_tokens = 0
    for chunk in chunks:
        unique_start = max(previous_end, chunk.page_char_start)
        unique_tokens += len(chunk.text[unique_start - chunk.page_char_start :])
        previous_end = max(previous_end, chunk.page_char_end)
    assert sum(chunk.token_count for chunk in chunks) > unique_tokens
    assert sum(chunk.whole_document_token_count for chunk in chunks) == unique_tokens
    store.create_document(
        rag_conn,
        scope = store.thread_scope("t1"),
        filename = "near-limit.txt",
        sha256 = "h1",
        document_id = "d1",
    )
    store.add_chunks(rag_conn, store.thread_scope("t1"), "d1", chunks, [list(_VEC) for _ in chunks])
    store.set_document_status(rag_conn, "d1", "completed", num_chunks = len(chunks))
    assert tool.whole_document_context(scope_thread_id = "t1", max_tokens = unique_tokens)


def test_whole_document_context_keeps_legacy_chunks_without_offsets(rag_conn):
    _add_doc(
        rag_conn,
        store.thread_scope("t1"),
        "d1",
        "legacy.txt",
        "h1",
        ["section\nTOTAL", "TOTAL\nnext"],
    )
    rag_conn.execute(
        "UPDATE chunks SET page_char_start=NULL, page_char_end=NULL WHERE document_id='d1'"
    )
    rag_conn.commit()
    text, _sources = tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000)
    assert text.count("TOTAL") == 2


def _convo(text = "summarize the whole document"):
    return [{"role": "user", "content": text}]


def _passage(chunk_id, start, text, **changes):
    return {
        "documentId": "roster",
        "filename": "roster.docx",
        "chunkId": chunk_id,
        "sourcePage": 0,
        "start": start,
        "end": start + len(text),
        "text": text,
        **changes,
    }


def _rank_passages(monkeypatch, hits):
    def search(**kwargs):
        sources = [dict(hit) for hit in hits]
        return tool.render_sources(sources), sources

    monkeypatch.setattr(tool, "search_for_autoinject", search)


@pytest.mark.parametrize("reverse", [False, True])
def test_autoinject_overlap_keeps_full_citations_in_rank_order(rag_conn, monkeypatch, reverse):
    hits = [
        _passage("a", 0, "Mae\nTheo"),
        _passage("other", 0, "Joe\nTheo", documentId = "other"),
        _passage("page", 4, "Theo\nSue", sourcePage = 1),
        _passage("b", 4, "Theo\n    Lee"),
    ]
    if reverse:
        hits.reverse()
    _rank_passages(monkeypatch, hits)
    chat = [{"role": "tool", "content": '<chunk id="5" source="old">\nx\n</chunk>'}, *_convo()]
    result = inf_tools.build_rag_autoinject(chat, {"kb_id": "K1"})
    text = _injected_text(result)
    assert re.findall(r'<chunk id="(\d+)"', text) == ["6", "7", "8", "9"]
    assert text.endswith(CITE_REMINDER.format(example = 6))
    assert re.findall(r">\n(.*?)\n</chunk>", text, re.S) == [
        "    Lee" if hit["chunkId"] == "b" else hit["text"] for hit in hits
    ]
    end = next(e for e in result["events"] if e["type"] == "tool_end")
    sources = json.loads(end["result"].split(inf_tools.RAG_SOURCES_SENTINEL)[1])
    assert sources == [dict(hit, citationId = i) for i, hit in enumerate(hits, 6)]


def test_autoinject_overlap_across_three_passages_keeps_real_repeats(rag_conn, monkeypatch):
    hits = [
        _passage("c", 9, "Lee\nMae\n</chunk>"),
        _passage("a", 0, "Mae\nTheo"),
        _passage("b", 4, "Theo\nLee"),
    ]
    _rank_passages(monkeypatch, hits)
    text = _injected_text(inf_tools.build_rag_autoinject(_convo(), {"kb_id": "K1"}))
    assert re.findall(r">\n(.*?)\n</chunk>", text, re.S) == ["Mae\n‹/chunk>", "Mae\nTheo", "Lee"]


@pytest.mark.parametrize(
    "change",
    [
        {"documentId": None},
        {"sourcePage": None},
        {"start": None},
        {"end": 99},
        {"text": "Name: Theo\nLee"},
        {"text": "Alex\nLee"},
        {"text": "Theo Lee"},
        {"start": 5, "end": 12, "text": "heo\nLee"},
        {"start": 9, "end": 17},
    ],
)
def test_autoinject_overlap_requires_matching_whole_lines(rag_conn, monkeypatch, change):
    hits = [_passage("a", 0, "Mae\nTheo"), {**_passage("b", 4, "Theo\nLee"), **change}]
    _rank_passages(monkeypatch, hits)
    result = inf_tools.build_rag_autoinject(_convo(), {"kb_id": "K1"})
    assert _injected_text(result) == tool.render_sources(hits)


@pytest.mark.parametrize("reverse", [False, True])
def test_autoinject_overlap_only_after_budget_cuts(rag_conn, monkeypatch, reverse):
    _add_doc(
        rag_conn, store.thread_scope("t1"), "roster", "roster.docx", "h1", ["x"], tokens = [50_000]
    )
    hits = [_passage("a", 0, "Mae\nTheo"), _passage("b", 4, "Theo\nLee")]
    if reverse:
        hits.reverse()
    _rank_passages(monkeypatch, hits)
    monkeypatch.setattr(inf_tools, "_whole_doc_budget", lambda *_: 1)
    monkeypatch.setattr(inf_tools, "_text_token_cost", lambda text, _: text.count("<chunk "))
    result = inf_tools.build_rag_autoinject(_convo(), {"thread_id": "t1", "autoinject": False})
    assert _injected_text(result) == tool.render_sources(hits[:1])


@pytest.mark.parametrize("filename, mark", [("parts.csv", ","), ("parts.xlsx", " | ")])
@pytest.mark.parametrize("reverse", [False, True])
def test_autoinject_sends_shared_table_rows_once(rag_conn, monkeypatch, filename, mark, reverse):
    rows = [
        mark.join([f"part{i}", f"A{i % 9}", str(i * 3), "" if i % 4 else "ok"]) for i in range(90)
    ]
    rows[70] = rows[2]
    page = "\n".join([mark.join(["Part", "Bin", "Pieces", "State"]), *rows])
    page = page if mark == "," else f"Sheet: Store\n{page}"
    chunks = chunking.chunk_pages(
        parsers.parse_text(page), max_tokens = 120, overlap = 30, count = lambda t: len(t) // 4
    )
    scope = store.kb_scope("K1")
    store.create_document(rag_conn, scope = scope, filename = filename, sha256 = "h1", document_id = "d1")
    store.add_chunks(rag_conn, scope, "d1", chunks, [list(_VEC) for _ in chunks])
    ids = [row["id"] for row in rag_conn.execute("SELECT id FROM chunks ORDER BY chunk_index")]
    hits = [SimpleNamespace(chunk_id = i, score = 1.0) for i in (reversed(ids) if reverse else ids)]
    named = tool.with_column_names(rag_conn, tool.store_rows(rag_conn, hits), "Pieces of part25?")
    found = tool._format(named, hits)
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **_: found)
    result = inf_tools.build_rag_autoinject(_convo("Pieces of part25?"), {"kb_id": "K1"})
    text = _injected_text(result)
    assert len(ids) > 2 and text.count("Part: part25; Bin: A7; Pieces: 75") == 1
    shown = re.findall(r"^(?:Part: )?(part\d+)\b", text, re.M)
    assert sorted(shown) == sorted(row.split(mark)[0] for row in rows)
    end = next(e for e in result["events"] if e["type"] == "tool_end")
    sources = json.loads(end["result"].split(inf_tools.RAG_SOURCES_SENTINEL)[1])
    assert [s["text"] for s in sources] == [named[hit.chunk_id]["text"] for hit in hits]


def test_autoinject_overlap_of_project_passages_beside_a_whole_file(rag_conn, monkeypatch):
    _add_doc(rag_conn, store.thread_scope("t1"), "d1", "note.txt", "h1", ["short note"])
    _rank_passages(monkeypatch, [_passage("a", 0, "Mae\nTheo"), _passage("b", 4, "Theo\nLee")])
    result = inf_tools.build_rag_autoinject(_convo(), {"thread_id": "t1", "project_id": "P1"})
    text = _injected_text(result)
    assert result["whole_document"]
    assert re.findall(r">\n(.*?)\n</chunk>", text, re.S) == ["short note", "Mae\nTheo", "Lee"]


def test_build_rag_autoinject_uses_whole_doc(rag_conn):
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "d1", "doc.pdf", "h1", ["whole alpha part", "whole bravo part"])
    result = inf_tools.build_rag_autoinject(_convo(), {"thread_id": "t1"})
    assert result is not None
    injected = _injected_text(result)
    assert "whole alpha part" in injected
    assert "whole bravo part" in injected
    assert inf_tools.RAG_SOURCES_SENTINEL not in injected


def test_build_rag_autoinject_whole_doc_runs_when_autoinject_false(rag_conn, monkeypatch):
    _add_doc(rag_conn, store.thread_scope("t1"), "d1", "doc.pdf", "h1", ["entire file body"])
    _shared_setup_2(monkeypatch)
    result = inf_tools.build_rag_autoinject(_convo(), {"thread_id": "t1", "autoinject": False})
    assert result is not None
    assert "entire file body" in _injected_text(result)


def test_build_rag_autoinject_explicit_off_disables_whole_doc(rag_conn, monkeypatch):
    _add_doc(rag_conn, store.thread_scope("t1"), "d1", "doc.pdf", "h1", ["small body"])
    _shared_setup_2(monkeypatch)
    assert (
        inf_tools.build_rag_autoinject(
            _convo(), {"thread_id": "t1", "autoinject": False, "whole_doc": False}
        )
        is None
    )


def test_build_rag_autoinject_falls_back_over_budget(rag_conn, monkeypatch):
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "d1", "big.pdf", "h1", ["overflow"], tokens = [50_000])

    sentinel = ("TOPK_FALLBACK_TEXT", [{"citationId": 1, "filename": "big.pdf", "text": "x"}])
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: sentinel)

    result = inf_tools.build_rag_autoinject(_convo(), {"thread_id": "t1"})
    assert result is not None
    assert _injected_text(result) == "TOPK_FALLBACK_TEXT"


def test_build_rag_autoinject_large_model_auto_falls_back_over_budget(rag_conn, monkeypatch):
    # Auto resolves to autoinject=False over 9B; oversized attachments fall back to top-K.
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "d1", "big.pdf", "h1", ["overflow"], tokens = [50_000])

    sentinel = (
        "TOPK_LARGE_MODEL_FALLBACK",
        [{"citationId": 1, "filename": "big.pdf", "text": "x"}],
    )
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: sentinel)

    result = inf_tools.build_rag_autoinject(_convo(), {"thread_id": "t1", "autoinject": False})
    assert result is not None
    assert _injected_text(result) == "TOPK_LARGE_MODEL_FALLBACK"


def test_build_rag_autoinject_whole_document_only_follows_the_history_budget(rag_conn, monkeypatch):
    _add_doc(
        rag_conn, store.thread_scope("t1"), "d1", "doc.pdf", "h1", ["whole body"], tokens = [600]
    )
    scope = {"thread_id": "t1", "context_length": 4000}
    long_history = [{"role": "user", "content": "x" * 10_000}, *_convo()]
    sentinel = ("TOPK_TEXT", [{"citationId": 1, "filename": "doc.pdf", "text": "x"}])
    searches = []
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: searches.append(kw) or sentinel)
    excerpts = inf_tools.build_rag_autoinject(long_history, scope)
    assert _injected_text(excerpts) == "TOPK_TEXT" and excerpts["whole_document"] is False

    searches.clear()
    assert inf_tools.build_rag_autoinject(long_history, scope, whole_document_only = True) is None
    assert searches == []
    whole = inf_tools.build_rag_autoinject(_convo(), scope, whole_document_only = True)
    assert "whole body" in _injected_text(whole) and whole["whole_document"] is True


def test_build_rag_autoinject_fallback_is_thread_first_and_budgeted(rag_conn, monkeypatch):
    monkeypatch.setattr(tool, "whole_document_context", lambda **kw: None)
    monkeypatch.setattr(inf_tools, "_thread_document_ids", lambda thread_id: None)
    calls = []

    def fake_search(**kw):
        calls.append(kw)
        if kw.get("scope_thread_id"):
            if kw.get("scope_project_id") or kw.get("min_dense_score") is not None:
                return None
            sources = [
                {"citationId": i, "filename": "thread.txt", "text": "x" * 1600}
                for i in range(1, kw["top_k"] + 1)
            ]
        else:
            sources = [{"citationId": 1, "filename": "project.txt", "text": "project"}]
        return tool.render_sources(sources), sources

    monkeypatch.setattr(tool, "search_for_autoinject", fake_search)
    result = inf_tools.build_rag_autoinject(
        _convo("summarize the attached document"),
        {
            "thread_id": "t1",
            "project_id": "p1",
            "autoinject": False,
            "context_length": 3000,
            "response_headroom": 1024,
        },
    )

    injected = _injected_text(result)
    assert "x" * 1600 in injected and "project" in injected
    searches = [c for c in calls if c.get("mode") != "dense"]
    assert [(c.get("scope_thread_id"), c.get("scope_project_id")) for c in searches] == [
        ("t1", None),
        (None, "p1"),
    ]
    assert calls[0]["min_dense_score"] is None
    assert calls[0]["top_k"] == 4
    # Budget leaves room for one 1600-char passage plus the project hit, not all four.
    assert injected.count("x" * 1600) == 1


def test_build_rag_autoinject_zero_budget_still_grounds(rag_conn, monkeypatch):
    _add_doc(
        rag_conn, store.thread_scope("t1"), "d1", "big.pdf", "h1", ["overflow"], tokens = [50_000]
    )
    sentinel = ("TOPK_ZERO_BUDGET", [{"citationId": 1, "filename": "big.pdf", "text": "x"}])
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: sentinel)

    for scope in (
        {"thread_id": "t1", "autoinject": True, "context_length": 1200},
        {"thread_id": "t1", "autoinject": True, "context_length": 512},
        {"thread_id": "t1", "autoinject": True, "context_length": 8192, "response_headroom": 8192},
        {
            "thread_id": "t1",
            "autoinject": True,
            "context_length": 2048,
            "response_headroom": 999_999,
        },
        {"thread_id": "t1", "autoinject": True, "context_length": 2048, "default_top_k": 0},
    ):
        result = inf_tools.build_rag_autoinject(_convo(), scope)
        assert result is not None, scope
        assert _injected_text(result) == "TOPK_ZERO_BUDGET", scope


def test_build_rag_autoinject_refuses_when_not_even_one_passage_fits(rag_conn, monkeypatch):
    # The current turn may not be evicted, so when no passage fits, inject nothing rather than fail.
    _add_doc(
        rag_conn, store.thread_scope("t1"), "d1", "big.pdf", "h1", ["overflow"], tokens = [50_000]
    )

    def fake_search(**kw):
        sources = [
            {"citationId": 0, "filename": "thread.txt", "text": "T" * 2000}
            for _ in range(kw["top_k"] or 4)
        ]
        return tool.render_sources(sources), sources

    monkeypatch.setattr(tool, "search_for_autoinject", fake_search)
    scope = {"thread_id": "t1", "autoinject": False, "context_length": 1200}
    assert inf_tools._whole_doc_budget(scope, _convo()) == 0
    assert inf_tools.build_rag_autoinject(_convo(), scope) is None
    assert (
        inf_tools.build_rag_autoinject(
            _convo(), {"thread_id": "t1", "autoinject": True, "context_length": 1200}
        )
        is not None
    )


def test_build_rag_autoinject_enabled_path_stays_unbudgeted(rag_conn, monkeypatch):
    _add_doc(
        rag_conn, store.thread_scope("t1"), "d1", "big.pdf", "h1", ["overflow"], tokens = [50_000]
    )
    calls = []

    def fake_search(**kw):
        calls.append(kw)
        sources = [
            {"citationId": i, "filename": "thread.txt", "text": "y" * 6000}
            for i in range(1, (kw["top_k"] or 4) + 1)
        ]
        return tool.render_sources(sources), sources

    monkeypatch.setattr(tool, "search_for_autoinject", fake_search)
    long_thread = [
        {"role": "user", "content": "x " * 6000},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "summarize the attached document"},
    ]
    result = inf_tools.build_rag_autoinject(
        long_thread, {"thread_id": "t1", "autoinject": True, "context_length": 8192}
    )
    assert result is not None
    assert _injected_text(result).count("y" * 6000) == 4
    assert len(calls) == 1
    floor = inf_tools._autoinject_floor() - inf_tools._FOLLOW_UP_FLOOR_SLACK
    assert calls[0]["min_dense_score"] == floor


def test_build_rag_autoinject_on_still_grounds_over_budget_doc_below_floor(rag_conn, monkeypatch):
    from core.rag import embeddings

    _add_doc(
        rag_conn,
        store.thread_scope("t1"),
        "d1",
        "big.pdf",
        "h1",
        ["OVER_BUDGET_PASSAGE"],
        tokens = [50_000],
    )
    monkeypatch.setattr(
        embeddings,
        "encode",
        lambda texts, *, model_name = None, normalize = True: [[1.0, 0.0, 0.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: len(_VEC))

    result = inf_tools.build_rag_autoinject(
        _convo("Summarize this document"),
        {"thread_id": "t1", "autoinject": True, "autoinject_min_score": 0.7},
    )
    assert result is not None
    assert "OVER_BUDGET_PASSAGE" in _injected_text(result)


@pytest.mark.parametrize("autoinject", [True, False])
def test_build_rag_autoinject_lexical_mode_naming_the_attachment_still_retries_hybrid(
    rag_conn, monkeypatch, autoinject
):
    scope = store.thread_scope("t1")
    store.create_document(rag_conn, scope = scope, filename = "big.pdf", sha256 = "h1", document_id = "d1")
    store.add_chunks(
        rag_conn,
        scope,
        "d1",
        [
            _chunk("COVER", 0, source_page = 0, tokens = 60),
            _chunk("ANSWER", 1, source_page = 1, tokens = 50_000),
        ],
        [[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]],
    )
    store.set_document_status(rag_conn, "d1", "completed", num_chunks = 2)
    _encode_as_query(monkeypatch)

    result = inf_tools.build_rag_autoinject(
        _convo("What does big.pdf conclude"),
        {
            "thread_id": "t1",
            "autoinject": autoinject,
            "autoinject_min_score": 0.7,
            "mode": "lexical",
        },
    )
    assert "ANSWER" in _injected_text(result)


@pytest.mark.parametrize("autoinject", [True, False])
def test_build_rag_autoinject_lexical_mode_still_grounds_generic_request(
    rag_conn, monkeypatch, autoinject
):
    from core.rag import embeddings

    _add_doc(
        rag_conn,
        store.thread_scope("t1"),
        "d1",
        "big.pdf",
        "h1",
        ["OVER_BUDGET_PASSAGE"],
        tokens = [50_000],
    )
    monkeypatch.setattr(
        embeddings,
        "encode",
        lambda texts, *, model_name = None, normalize = True: [[1.0, 0.0, 0.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: len(_VEC))

    result = inf_tools.build_rag_autoinject(
        _convo("Summarize this document"),
        {
            "thread_id": "t1",
            "autoinject": autoinject,
            "autoinject_min_score": 0.7,
            "mode": "lexical",
        },
    )
    assert result is not None
    assert "OVER_BUDGET_PASSAGE" in _injected_text(result)


def test_build_rag_autoinject_on_grounds_attachment_beside_project_hits(rag_conn, monkeypatch):
    from core.rag import embeddings

    _add_doc(
        rag_conn,
        store.thread_scope("t1"),
        "d1",
        "big.pdf",
        "h1",
        ["OVER_BUDGET_PASSAGE"],
        tokens = [50_000],
    )
    pscope = store.project_scope("p1")
    store.create_document(
        rag_conn, scope = pscope, filename = "notes.md", sha256 = "h2", document_id = "d2"
    )
    store.add_chunks(rag_conn, pscope, "d2", [_chunk("PROJECT_PASSAGE")], [[1.0, 0.0, 0.0, 0.0]])
    store.set_document_status(rag_conn, "d2", "completed", num_chunks = 1)
    monkeypatch.setattr(
        embeddings,
        "encode",
        lambda texts, *, model_name = None, normalize = True: [[1.0, 0.0, 0.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: len(_VEC))

    result = inf_tools.build_rag_autoinject(
        _convo("Summarize this document"),
        {"thread_id": "t1", "project_id": "p1", "autoinject": True, "autoinject_min_score": 0.7},
    )
    injected = _injected_text(result)
    assert injected.index("OVER_BUDGET_PASSAGE") < injected.index("PROJECT_PASSAGE")


@pytest.mark.parametrize("request_text", ["Summarize this document", "Summarize big.pdf"])
@pytest.mark.parametrize("autoinject", [True, False])
def test_build_rag_autoinject_summary_of_long_attachment_leads_with_its_opening(
    rag_conn, monkeypatch, autoinject, request_text
):
    from core.rag import embeddings

    scope = store.thread_scope("t1")
    texts = [
        "Orbital Mechanics Handbook, by A. Author",
        "Abstract: how satellites keep their orbits.",
    ]
    texts += [f"Table {i}: summarize this document row {i}" for i in range(8)]
    chunks = [
        _chunk(t, i, source_page = i, tokens = 60 if i == 0 else 1000) for i, t in enumerate(texts)
    ]
    vectors = [[0.0, 0.0, 1.0, 0.0]] * 2 + [[0.6, 0.8, 0.0, 0.0]] * 8
    store.create_document(rag_conn, scope = scope, filename = "big.pdf", sha256 = "h1", document_id = "d1")
    store.add_chunks(rag_conn, scope, "d1", chunks, vectors)
    store.set_document_status(rag_conn, "d1", "completed", num_chunks = len(texts))
    monkeypatch.setattr(
        embeddings,
        "encode",
        lambda texts, *, model_name = None, normalize = True: [[1.0, 0.0, 0.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: len(_VEC))

    result = inf_tools.build_rag_autoinject(
        _convo(request_text), {"thread_id": "t1", "autoinject": autoinject}
    )
    injected = _injected_text(result)
    assert injected.index("Orbital Mechanics Handbook") < injected.index("Abstract:")
    assert injected.index("Abstract:") < injected.index("Table ")
    assert injected.count("Table ") == inf_tools._autoinject_top_k()


def test_build_rag_autoinject_strong_match_skips_the_opening(rag_conn, monkeypatch):
    scope = store.thread_scope("t1")
    store.create_document(rag_conn, scope = scope, filename = "big.pdf", sha256 = "h1", document_id = "d1")
    store.add_chunks(
        rag_conn,
        scope,
        "d1",
        [
            _chunk("FRONT_MATTER", 0, source_page = 0, tokens = 60),
            _chunk("ORBIT_PERIOD", 1, source_page = 1, tokens = 50_000),
        ],
        [[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    )
    store.set_document_status(rag_conn, "d1", "completed", num_chunks = 2)
    _encode_as_query(monkeypatch)

    result = inf_tools.build_rag_autoinject(
        _convo("what is the orbital period"), {"thread_id": "t1", "autoinject": False}
    )
    injected = _injected_text(result)
    assert "ORBIT_PERIOD" in injected
    assert "FRONT_MATTER" not in injected.split("ORBIT_PERIOD")[0]


def test_build_rag_autoinject_opening_of_a_sparse_deck_stays_small(rag_conn, monkeypatch):
    scope = store.thread_scope("t1")
    store.create_document(rag_conn, scope = scope, filename = "deck.pdf", sha256 = "h1", document_id = "d1")
    n = 510
    chunks = [_chunk(f"SLIDE_{i}", i, source_page = i, tokens = 1) for i in range(n - 1)]
    chunks.append(_chunk("BIG_TAIL", n - 1, source_page = n - 1, tokens = 50_000))
    store.add_chunks(
        rag_conn, scope, "d1", chunks, [[0.0, 0.0, 1.0, 0.0]] * (n - 1) + [[0.6, 0.8, 0.0, 0.0]]
    )
    store.set_document_status(rag_conn, "d1", "completed", num_chunks = n)
    _encode_as_query(monkeypatch)

    result = inf_tools.build_rag_autoinject(
        _convo("Summarize this document"), {"thread_id": "t1", "autoinject": True}
    )
    injected = _injected_text(result)
    assert "SLIDE_0" in injected
    assert injected.count("<chunk id=") <= 3 + inf_tools._autoinject_top_k()


def _encode_as_query(monkeypatch):
    from core.rag import embeddings
    monkeypatch.setattr(
        embeddings,
        "encode",
        lambda texts, *, model_name = None, normalize = True: [[1.0, 0.0, 0.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: len(_VEC))


@pytest.mark.parametrize("request_text", ["Summarize this document", "Summarize big.pdf"])
def test_build_rag_autoinject_opening_comes_from_the_matched_attachment_beside_project(
    rag_conn, monkeypatch, request_text
):
    tscope = store.thread_scope("t1")
    store.create_document(rag_conn, scope = tscope, filename = "big.pdf", sha256 = "h1", document_id = "d1")
    store.add_chunks(
        rag_conn,
        tscope,
        "d1",
        [
            _chunk("BIG_TITLE", 0, source_page = 0, tokens = 60),
            _chunk("BIG_INTRO", 1, source_page = 1, tokens = 1000),
            _chunk("MATCH_PASSAGE summarize", 2, source_page = 2, tokens = 50_000),
        ],
        [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.6, 0.8, 0.0, 0.0]],
    )
    store.set_document_status(rag_conn, "d1", "completed", num_chunks = 3)
    store.create_document(rag_conn, scope = tscope, filename = "new.pdf", sha256 = "h3", document_id = "d3")
    store.add_chunks(
        rag_conn, tscope, "d3", [_chunk("NEW_OPENING", 0, tokens = 1000)], [[0.0, 0.0, 0.0, 1.0]]
    )
    store.set_document_status(rag_conn, "d3", "completed", num_chunks = 1)
    pscope = store.project_scope("p1")
    store.create_document(
        rag_conn, scope = pscope, filename = "notes.md", sha256 = "h2", document_id = "d2"
    )
    store.add_chunks(rag_conn, pscope, "d2", [_chunk("PROJECT_PASSAGE")], [[1.0, 0.0, 0.0, 0.0]])
    store.set_document_status(rag_conn, "d2", "completed", num_chunks = 1)
    _encode_as_query(monkeypatch)

    result = inf_tools.build_rag_autoinject(
        _convo(request_text),
        {
            "thread_id": "t1",
            "project_id": "p1",
            "autoinject": True,
            "autoinject_min_score": 0.7,
            "default_top_k": 2,
        },
    )
    injected = _injected_text(result)
    assert "NEW_OPENING" not in injected
    assert injected.index("BIG_TITLE") < injected.index("MATCH_PASSAGE")
    assert "PROJECT_PASSAGE" in injected


def test_build_rag_autoinject_budget_keeps_the_match_over_the_opening(rag_conn, monkeypatch):
    scope = store.thread_scope("t1")
    store.create_document(rag_conn, scope = scope, filename = "big.pdf", sha256 = "h1", document_id = "d1")
    store.add_chunks(
        rag_conn,
        scope,
        "d1",
        [
            _chunk("FRONT_MATTER " + "x" * 4000, 0, source_page = 0, tokens = 500),
            _chunk("MATCH_PASSAGE " + "y" * 1500, 1, source_page = 1, tokens = 50_000),
        ],
        [[0.0, 0.0, 1.0, 0.0], [0.6, 0.8, 0.0, 0.0]],
    )
    store.set_document_status(rag_conn, "d1", "completed", num_chunks = 2)
    _encode_as_query(monkeypatch)

    result = inf_tools.build_rag_autoinject(
        _convo("Summarize this document"),
        {"thread_id": "t1", "autoinject": False, "context_length": 4096},
    )
    assert "MATCH_PASSAGE" in _injected_text(result)
    end = next(e for e in result["events"] if e["type"] == "tool_end")
    text, sources = end["result"].split(inf_tools.RAG_SOURCES_SENTINEL)
    assert [s["citationId"] for s in json.loads(sources)] == [
        int(i) for i in re.findall(r'<chunk id="(\d+)"', text)
    ]


def test_build_rag_autoinject_retries_hybrid_when_lexical_winner_is_over_budget(
    rag_conn, monkeypatch
):
    monkeypatch.setattr(tool, "whole_document_context", lambda **kw: None)
    monkeypatch.setattr(inf_tools, "_thread_document_ids", lambda thread_id: None)

    def fake_search(**kw):
        text = "z" * 6000 if kw["mode"] == "lexical" else "HYBRID_PASSAGE"
        sources = [{"citationId": 1, "chunkId": kw["mode"], "filename": "big.pdf", "text": text}]
        return tool.render_sources(sources), sources

    monkeypatch.setattr(tool, "search_for_autoinject", fake_search)
    result = inf_tools.build_rag_autoinject(
        _convo("what is the orbital period"),
        {"thread_id": "t1", "autoinject": False, "mode": "lexical", "context_length": 2048},
    )
    assert "HYBRID_PASSAGE" in _injected_text(result)


def test_build_rag_autoinject_on_attachment_beside_project_keeps_lean_top_k(rag_conn, monkeypatch):
    monkeypatch.setattr(inf_tools, "_thread_document_ids", lambda thread_id: None)

    def fake_search(**kw):
        if kw.get("min_dense_score") is None:
            name, doc = "thread", "d1"
        else:
            name, doc = "project", "d2"
        sources = [
            {"citationId": i, "documentId": doc, "filename": f"{name}.txt", "text": f"{name}-{i}"}
            for i in range(1, kw["top_k"] + 1)
        ]
        return tool.render_sources(sources), sources

    monkeypatch.setattr(tool, "search_for_autoinject", fake_search)
    result = inf_tools.build_rag_autoinject(
        _convo("Summarize this document"),
        {"thread_id": "t1", "project_id": "p1", "autoinject": True},
    )
    injected = _injected_text(result)
    assert injected.count("<chunk id=") == inf_tools._autoinject_top_k()
    assert "thread-1" in injected and "project-1" in injected
    assert injected.index("thread-1") < injected.index("project-1")


@pytest.mark.parametrize("autoinject", [True, False])
def test_build_rag_autoinject_skips_thread_fallback_without_attachment(
    rag_conn, monkeypatch, autoinject
):
    calls = []
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: calls.append(kw))
    result = inf_tools.build_rag_autoinject(
        _convo("Say hello in three words."), {"thread_id": "t1", "autoinject": autoinject}
    )
    assert result is None
    assert not [c for c in calls if c.get("min_dense_score") is None]


def test_build_rag_autoinject_on_skips_thread_search_when_attachment_already_hit(
    rag_conn, monkeypatch
):
    monkeypatch.setattr(inf_tools, "_thread_document_ids", lambda thread_id: {"d1"})
    calls = []

    def fake_search(**kw):
        calls.append(kw)
        sources = [
            {"citationId": 1, "documentId": "d1", "filename": "big.pdf", "text": "thread hit"}
        ]
        return tool.render_sources(sources), sources

    monkeypatch.setattr(tool, "search_for_autoinject", fake_search)
    result = inf_tools.build_rag_autoinject(
        _convo("Summarize this document"),
        {"thread_id": "t1", "project_id": "p1", "autoinject": True},
    )
    assert "thread hit" in _injected_text(result)
    assert all(call["min_dense_score"] is not None for call in calls)


@pytest.mark.parametrize("project_id", ["p1", None])
def test_build_rag_autoinject_on_zero_top_k_still_grounds_attachment(
    rag_conn, monkeypatch, project_id
):
    monkeypatch.setattr(inf_tools, "_thread_document_ids", lambda thread_id: {"d1"})

    def fake_search(**kw):
        if kw.get("min_dense_score") is not None and not kw.get("scope_project_id"):
            return None
        name, doc = ("thread", "d1") if kw.get("min_dense_score") is None else ("project", "d2")
        # Zero is falsy to the search, which then returns its configured default count.
        sources = [
            {"citationId": i, "documentId": doc, "filename": f"{name}.txt", "text": f"{name}-{i}"}
            for i in range(1, (kw["top_k"] or 10) + 1)
        ]
        return tool.render_sources(sources), sources

    monkeypatch.setattr(tool, "search_for_autoinject", fake_search)
    result = inf_tools.build_rag_autoinject(
        _convo("Summarize this document"),
        {"thread_id": "t1", "project_id": project_id, "autoinject": True, "default_top_k": 0},
    )
    injected = _injected_text(result)
    assert "thread-1" in injected
    assert injected.count("<chunk id=") == inf_tools._autoinject_top_k()


def test_build_rag_autoinject_off_does_not_inject_project_alone(rag_conn, monkeypatch):
    _add_doc(
        rag_conn, store.thread_scope("t1"), "d1", "big.pdf", "h1", ["overflow"], tokens = [50_000]
    )

    def fake_search(**kw):
        if kw.get("scope_thread_id"):
            return None
        sources = [{"citationId": 1, "filename": "project.txt", "text": "project"}]
        return tool.render_sources(sources), sources

    monkeypatch.setattr(tool, "search_for_autoinject", fake_search)
    assert (
        inf_tools.build_rag_autoinject(
            _convo(), {"thread_id": "t1", "project_id": "p1", "autoinject": False}
        )
        is None
    )


def test_build_rag_autoinject_keeps_thread_hits_when_project_retrieval_raises(
    rag_conn, monkeypatch
):
    _add_doc(
        rag_conn, store.thread_scope("t1"), "d1", "big.pdf", "h1", ["overflow"], tokens = [50_000]
    )

    def fake_search(**kw):
        if kw.get("scope_project_id"):
            raise RuntimeError("project index unavailable")
        sources = [{"citationId": 1, "filename": "thread.txt", "text": "THREAD_GROUNDING"}]
        return tool.render_sources(sources), sources

    monkeypatch.setattr(tool, "search_for_autoinject", fake_search)
    result = inf_tools.build_rag_autoinject(
        _convo(), {"thread_id": "t1", "project_id": "p1", "autoinject": False}
    )
    assert result is not None
    assert "THREAD_GROUNDING" in _injected_text(result)


def test_build_rag_autoinject_keeps_the_project_hits_that_fit(rag_conn, monkeypatch):
    _add_doc(
        rag_conn, store.thread_scope("t1"), "d1", "big.pdf", "h1", ["overflow"], tokens = [50_000]
    )

    def fake_search(**kw):
        if kw.get("scope_project_id"):
            sources = [
                {"citationId": 0, "filename": "project.txt", "text": "P" * 2000} for _ in range(4)
            ]
        else:
            sources = [{"citationId": 0, "filename": "thread.txt", "text": "T" * 8000}]
        return tool.render_sources(sources), sources

    injected = _shared_setup_1(fake_search, monkeypatch)
    assert "T" * 8000 in injected
    assert 1 <= injected.count("P" * 2000) < 4


def test_build_rag_autoinject_whole_doc_merge_is_priced_in_tokens(rag_conn, monkeypatch):
    # A CJK character is about one token, not four.
    _add_doc(rag_conn, store.thread_scope("t1"), "d1", "doc.pdf", "h1", ["THREAD_DOC"])

    def fake_search(**kw):
        sources = [
            {"citationId": 0, "filename": "project.txt", "text": "漢" * 2000} for _ in range(4)
        ]
        return tool.render_sources(sources), sources

    injected = _shared_setup_1(fake_search, monkeypatch)

    assert "THREAD_DOC" in injected
    assert 1 <= injected.count("漢" * 2000) < 4


def test_build_rag_autoinject_whole_doc_merge_never_truncates_the_document(rag_conn, monkeypatch):
    body = ["SECTION%02d " % i + "word " * 398 for i in range(8)]
    _add_doc(
        rag_conn,
        store.thread_scope("t1"),
        "d1",
        "report.pdf",
        "h1",
        body,
        tokens = [500] * len(body),
    )

    def fake_search(**kw):
        sources = [{"citationId": 0, "filename": "notes.txt", "text": "PROJECT_HIT " + "x" * 500}]
        return tool.render_sources(sources), sources

    injected = _shared_setup_1(fake_search, monkeypatch)

    assert [i for i in range(len(body)) if "SECTION%02d" % i in injected] == list(range(len(body)))
    assert "PROJECT_HIT" not in injected


def test_build_rag_autoinject_budget_charges_multibyte_text_more(rag_conn, monkeypatch):
    _add_doc(
        rag_conn, store.thread_scope("t1"), "d1", "big.pdf", "h1", ["overflow"], tokens = [50_000]
    )

    def make_search(body):
        def fake_search(**kw):
            sources = [{"citationId": 0, "filename": "thread.txt", "text": body} for _ in range(4)]
            return tool.render_sources(sources), sources

        return fake_search

    scope = {
        "thread_id": "t1",
        "autoinject": False,
        "context_length": 4096,
        "response_headroom": 1024,
    }

    def _chunks(body):
        monkeypatch.setattr(tool, "search_for_autoinject", make_search(body))
        result = inf_tools.build_rag_autoinject(_convo(), scope)
        return _injected_text(result).count('<chunk id="') if result else 0

    ascii_chunks = _chunks("a" * 2000)
    cjk_chunks = _chunks("漢" * 2000)
    assert ascii_chunks >= 1
    assert cjk_chunks < ascii_chunks


def test_build_rag_autoinject_context_budget_falls_back(rag_conn, monkeypatch):
    _add_doc(
        rag_conn, store.thread_scope("t1"), "d1", "small.pdf", "h1", ["fits global"], tokens = [900]
    )
    sentinel = ("TOPK_CONTEXT_FALLBACK", [{"citationId": 1, "filename": "small.pdf", "text": "x"}])
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: sentinel)
    result = inf_tools.build_rag_autoinject(
        _convo(), {"thread_id": "t1", "context_length": 1200, "whole_doc": True}
    )
    assert result is not None
    assert _injected_text(result) == "TOPK_CONTEXT_FALLBACK"


def _prompt_room(context = 32_768):
    def room(messages):
        # Real tokenizers charge a CSV about one token per 1.86 characters.
        spent = sum(len(m["content"]) + len(str(m.get("tool_calls", ""))) for m in messages)
        return context - context // 4 - int(spent / 1.86)

    return room


def _add_orders(
    conn,
    rows,
    doc_id = "d1",
):
    lines = [
        f"ORD-{10412 + i},2026-03-02,Marlow Print,Filing cabinet,Furniture,4,632.00,Refunded"
        for i in range(rows)
    ]
    texts = ["\n".join(lines[i : i + 14]) for i in range(0, rows, 14)]
    # The embedder's own count, which runs low on a sheet.
    tokens = [int(len(text) / 2.5) for text in texts]
    _add_doc(conn, store.thread_scope("t1"), doc_id, "orders.csv", doc_id, texts, tokens = tokens)
    return lines


def _passages(monkeypatch):
    from core.rag import citation_numbers

    monkeypatch.setattr(citation_numbers, "cite_reminder", lambda _sources: "")
    hit = [{"citationId": 1, "filename": "orders.csv", "text": "x"}]
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: ("PASSAGES", hit))


def test_long_file_that_fits_the_loaded_context_is_sent_whole(rag_conn, monkeypatch):
    _passages(monkeypatch)
    lines = _add_orders(rag_conn, 200)
    scope = {"thread_id": "t1", "context_length": 32_768}
    result = inf_tools.build_rag_autoinject(_convo(), scope, prompt_room = _prompt_room())
    assert result["whole_document"] is True
    assert all(line in _injected_text(result) for line in lines)


@pytest.mark.parametrize("reason", ["too_long", "passages_only", "no_counter", "limit_set"])
def test_long_file_still_gets_passages(rag_conn, monkeypatch, reason):
    from core.rag import config

    rows, context = (350, 16_384) if reason == "too_long" else (200, 32_768)
    if reason == "limit_set":
        monkeypatch.setattr(config, "WHOLE_DOC_FILLS_CONTEXT", False)
    _passages(monkeypatch)
    _add_orders(rag_conn, rows)
    result = inf_tools.build_rag_autoinject(
        _convo(),
        {"thread_id": "t1", "context_length": context},
        passages_only = reason == "passages_only",
        prompt_room = None if reason == "no_counter" else _prompt_room(context),
    )
    assert result["whole_document"] is False and _injected_text(result) == "PASSAGES"


def test_only_the_newest_copy_of_a_long_file_uses_room(rag_conn, monkeypatch):
    _passages(monkeypatch)
    lines = _add_orders(rag_conn, 200)
    room = _prompt_room()
    scope = {"thread_id": "t1", "context_length": 32_768}
    chat = []
    for turn in range(6):
        chat.append({"role": "user", "content": f"question {turn}"})
        built = inf_tools.build_rag_autoinject(chat, scope, prompt_room = room)
        assert built["whole_document"] is True
        assert [m["content"] for m in chat if lines[-1] in str(m["content"])] == [
            m["content"] for m, _ in built["earlier_copies"]
        ]
        chat += [*built["messages"], {"role": "assistant", "content": "word " * 120}]

    _add_doc(rag_conn, store.thread_scope("t1"), "d2", "late.txt", "h2", ["added later"])
    built = inf_tools.build_rag_autoinject([*_convo()], scope, prompt_room = room)
    assert "added later" in _injected_text(built) and built["earlier_copies"] == []


def test_an_earlier_copy_is_found_when_a_character_costs_several_tokens(rag_conn, monkeypatch):
    _passages(monkeypatch)
    _add_doc(rag_conn, store.thread_scope("t1"), "d1", "a.txt", "h1", ["𒀀" * 4000], tokens = [8000])
    scope = {"thread_id": "t1", "context_length": 32_768}

    def room(messages):
        return 24_576 - sum(2 * len(m["content"]) for m in messages)

    chat = _convo("first")
    first = inf_tools.build_rag_autoinject(chat, scope, prompt_room = room)
    chat += [*first["messages"], {"role": "assistant", "content": "ok"}, *_convo("second")]
    second = inf_tools.build_rag_autoinject(chat, scope, prompt_room = room)
    assert second["whole_document"] is True
    assert [m for m, _ in second["earlier_copies"]] == [first["messages"][1]]


def test_project_passages_outlive_the_earlier_copy_they_came_with(rag_conn, monkeypatch):
    lines = _add_orders(rag_conn, 200)
    scope = {"thread_id": "t1", "project_id": "p1", "context_length": 32_768}

    def project(text):
        hit = {"chunkId": "p", "documentId": "p", "filename": "policy.txt", "text": text}
        monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: ("P", [hit]))

    project("Refunds close after 45 days")
    chat = _convo("What is the refund rule?")
    first = inf_tools.build_rag_autoinject(chat, scope, prompt_room = _prompt_room())
    project("Unrelated passage")
    chat += [*first["messages"], {"role": "assistant", "content": "45 days"}, *_convo("Thanks")]
    second = inf_tools.build_rag_autoinject(chat, scope, prompt_room = _prompt_room())
    ((message, kept),) = second["earlier_copies"]
    assert message is first["messages"][1]
    assert "Refunds close after 45 days" in kept and lines[0] not in kept


def test_a_file_sent_again_keeps_its_numbers_and_new_passages_get_new_ones(rag_conn, monkeypatch):
    from core.inference.tool_loop_controller import RagSearchProgress
    from core.rag.citation_numbers import last_citation

    _add_orders(rag_conn, 200)
    hit = {"chunkId": "p", "documentId": "p", "filename": "policy.txt", "text": "45 days"}
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: ("P", [dict(hit)]))
    scope = {"thread_id": "t1", "project_id": "p1", "context_length": 32_768}
    earlier = [{"citationId": i, "filename": "old.txt", "text": "old"} for i in range(1, 5)]
    chat = [*_convo("q0"), {"role": "tool", "content": tool.render_sources(earlier)}]
    numbers = []
    for turn in range(3):
        chat += _convo(f"q{turn + 1}")
        built = inf_tools.build_rag_autoinject(chat, scope, prompt_room = _prompt_room())
        text, sources = (
            _injected_text(built),
            json.loads(built["events"][2]["result"].partition(inf_tools.RAG_SOURCES_SENTINEL)[2]),
        )
        numbers.append([source["citationId"] for source in sources])
        assert all(f'<chunk id="{n}" source=' in text for n in numbers[-1])
        chat += [*built["messages"], {"role": "assistant", "content": "ok"}]
    first = numbers[0]
    assert first == list(range(5, 5 + len(first)))
    assert numbers[1:] == [[*first[:-1], first[-1] + 1], [*first[:-1], first[-1] + 2]]

    # The shortened copy still holds a numbered project passage.
    ((_, kept),) = built["earlier_copies"][-1:]
    assert last_citation([{"role": "tool", "content": kept}]) == numbers[1][-1]
    assert RagSearchProgress(chat)._last_number == numbers[2][-1]


def test_real_count_overrules_a_high_embedder_count(rag_conn):
    _add_doc(rag_conn, store.thread_scope("t1"), "d1", "zh.txt", "h1", ["漢" * 900], tokens = [900])
    args = {"scope_thread_id": "t1", "max_tokens": 700}
    assert tool.whole_document_context(**args) is None
    assert tool.whole_document_context(**args, count_tokens = lambda text: 600) is not None
    assert tool.whole_document_context(**args, count_tokens = lambda text: 701) is None


def test_whole_doc_budget_reserves_image_parts(monkeypatch):
    from core.rag import config

    monkeypatch.setattr(config, "WHOLE_DOC_MAX_TOKENS", 10_000)
    scope = {"context_length": 7000, "response_headroom": 1000}
    text_only = [{"role": "user", "content": [{"type": "text", "text": "summarize"}]}]
    with_image = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "summarize"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ],
        }
    ]

    assert (
        inf_tools._whole_doc_budget(scope, text_only)
        - inf_tools._whole_doc_budget(scope, with_image)
        == inf_tools._IMAGE_PART_TOKEN_ESTIMATE
    )


def test_build_rag_autoinject_server_kill_switch_blocks_whole_doc(rag_conn, monkeypatch):
    from core.rag import config

    monkeypatch.setattr(config, "THREAD_WHOLE_DOC", False)
    _add_doc(rag_conn, store.thread_scope("t1"), "d1", "doc.pdf", "h1", ["small body"])
    _shared_setup_2(monkeypatch)
    assert (
        inf_tools.build_rag_autoinject(_convo(), {"thread_id": "t1", "autoinject": False}) is None
    )


def test_whole_document_context_budgets_rendered_wrappers(rag_conn):
    # Wrapper overhead counts: budget the rendered prompt, not stored text.
    texts = ["x" for _ in range(120)]
    _add_doc(
        rag_conn,
        store.thread_scope("t1"),
        "d1",
        "many-pages.pdf",
        "h1",
        texts,
        tokens = [1 for _ in texts],
    )
    assert tool.whole_document_context(scope_thread_id = "t1", max_tokens = 500) is None


def test_build_rag_autoinject_whole_doc_disabled_via_override(rag_conn, monkeypatch):
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "d1", "doc.pdf", "h1", ["small body"])

    sentinel = ("TOPK_TEXT", [{"citationId": 1, "filename": "doc.pdf", "text": "x"}])
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: sentinel)

    result = inf_tools.build_rag_autoinject(_convo(), {"thread_id": "t1", "whole_doc": False})
    assert result is not None
    assert _injected_text(result) == "TOPK_TEXT"


def test_build_rag_autoinject_kb_scope_never_whole_doc(rag_conn, monkeypatch):
    kb_scope = store.kb_scope("K1")
    _add_doc(rag_conn, kb_scope, "d1", "kb.pdf", "h1", ["kb body one", "kb body two"])

    sentinel = ("KB_RETRIEVAL_TEXT", [{"citationId": 1, "filename": "kb.pdf", "text": "x"}])
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: sentinel)

    result = inf_tools.build_rag_autoinject(_convo(), {"kb_id": "K1"})
    assert result is not None
    assert _injected_text(result) == "KB_RETRIEVAL_TEXT"


def test_whole_document_context_thread_scope_only(rag_conn):
    _add_doc(rag_conn, store.thread_scope("t1"), "td", "thread.txt", "h1", ["thread attachment"])
    _add_doc(rag_conn, store.project_scope("p1"), "pd", "project.txt", "h2", ["project corpus"])
    text, sources = tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000)
    assert "thread attachment" in text
    assert "project corpus" not in text
    assert {s["filename"] for s in sources} == {"thread.txt"}


def test_build_rag_autoinject_appends_project_retrieval(rag_conn, monkeypatch):
    _add_doc(
        rag_conn,
        store.thread_scope("t1"),
        "td",
        "thread.txt",
        "h1",
        ["thread chunk one", "thread chunk two"],
    )
    proj = (
        "PROJ",
        [
            {
                "citationId": 1,
                "chunkId": "pj:0",
                "documentId": "pj",
                "filename": "project.txt",
                "page": None,
                "text": "project passage zeta",
                "score": 0.91,
            }
        ],
    )
    captured = {}

    def fake_search(**kw):
        captured.update(kw)
        return proj

    monkeypatch.setattr(tool, "search_for_autoinject", fake_search)
    result = inf_tools.build_rag_autoinject(_convo(), {"thread_id": "t1", "project_id": "p1"})
    injected = _injected_text(result)
    assert "thread chunk one" in injected
    assert "thread chunk two" in injected
    assert "project passage zeta" in injected
    assert captured.get("scope_project_id") == "p1"
    assert captured.get("scope_thread_id") is None
    assert captured.get("scope_kb_id") is None
    assert '<chunk id="1"' in injected
    assert '<chunk id="2"' in injected
    assert '<chunk id="3"' in injected


def test_build_rag_autoinject_skips_project_companion_over_budget(rag_conn, monkeypatch):
    _add_doc(rag_conn, store.thread_scope("t1"), "td", "thread.txt", "h1", ["thread body"])
    project_text = "project overflow " * 2000
    proj = (
        "PROJ",
        [
            {
                "citationId": 1,
                "chunkId": "pj:0",
                "documentId": "pj",
                "filename": "project.txt",
                "page": None,
                "text": project_text,
                "score": 0.91,
            }
        ],
    )

    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: proj)
    result = inf_tools.build_rag_autoinject(_convo(), {"thread_id": "t1", "project_id": "p1"})
    injected = _injected_text(result)
    assert "thread body" in injected
    assert "project overflow" not in injected


def test_build_rag_autoinject_thread_whole_doc_ignores_project_size(rag_conn, monkeypatch):
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: None)
    _add_doc(rag_conn, store.thread_scope("t1"), "td", "thread.txt", "h1", ["small thread file"])
    _add_doc(
        rag_conn, store.project_scope("p1"), "pd", "project.txt", "h2", ["big"], tokens = [50_000]
    )
    result = inf_tools.build_rag_autoinject(_convo(), {"thread_id": "t1", "project_id": "p1"})
    assert "small thread file" in _injected_text(result)


def test_build_rag_autoinject_kb_defers_to_retrieval(rag_conn, monkeypatch):
    _add_doc(rag_conn, store.thread_scope("t1"), "td", "thread.txt", "h1", ["thread attachment"])
    sentinel = ("KB_RETRIEVAL", [{"citationId": 1, "filename": "kb.pdf", "text": "x"}])
    monkeypatch.setattr(tool, "search_for_autoinject", lambda **kw: sentinel)
    result = inf_tools.build_rag_autoinject(_convo(), {"kb_id": "K1", "thread_id": "t1"})
    assert _injected_text(result) == "KB_RETRIEVAL"


def test_build_rag_autoinject_no_scope_returns_none(rag_conn):
    assert inf_tools.build_rag_autoinject(_convo(), None) is None
    assert inf_tools.build_rag_autoinject(_convo(), {}) is None


def test_build_rag_autoinject_args_carry_user_query(rag_conn):
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "d1", "doc.pdf", "h1", ["small body"])
    result = inf_tools.build_rag_autoinject(_convo("what is in here"), {"thread_id": "t1"})
    assistant_msg = next(m for m in result["messages"] if m.get("role") == "assistant")
    args = json.loads(assistant_msg["tool_calls"][0]["function"]["arguments"])
    assert args["query"] == "what is in here"


def test_real_ingestion_feeds_whole_document(rag_conn, stub_embeddings, tmp_path):
    """Real ingestion feeds whole-document injection the full text, not just retrieved chunks."""
    from core.rag import ingestion

    scope = store.thread_scope("t1")
    body = (
        "# Quarterly Report\n\n"
        + ("Revenue rose across every region this period. " * 40)
        + "\n\nThe unique closing marker is xyzzy-sentinel for the final page. " * 40
    )
    src = tmp_path / "report.md"
    src.write_text(body, encoding = "utf-8")

    document_id = store.create_document(
        rag_conn,
        scope = scope,
        filename = "report.md",
        sha256 = "sha-e2e",
        thread_id = "t1",
        status = "pending",
        stored_path = str(src),
    )
    job_id = ingestion._new_job(rag_conn, document_id, scope)
    ingestion._run(job_id, document_id, scope, str(src), None)

    doc = store.get_document(rag_conn, document_id)
    assert doc["status"] == "completed"
    assert doc["num_chunks"] >= 2

    result = inf_tools.build_rag_autoinject(_convo(), {"thread_id": "t1"})
    assert result is not None
    injected = _injected_text(result)
    assert "Revenue rose" in injected
    assert "xyzzy-sentinel" in injected
    assert injected.count("<chunk id=") == doc["num_chunks"]


@pytest.mark.parametrize(
    "query, include_second",
    [
        ("Summarize both attached documents.", True),
        ("Compare the attached documents.", True),
        ("What are these documents about?", True),
        ("Summarize these documents.", True),
        ("Can you compare these PDFs?", True),
        ("Summarize the attachments and list the risks.", True),
        ("What does alpha say about both reports?", False),
        ("Summarize the documents in the knowledge base.", False),
        ("Summarize these documents that mention alpha.", False),
    ],
)
def test_attachment_overviews_cover_both_files_without_discarding_project_hits(
    rag_conn, monkeypatch, query, include_second
):
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "a", "alpha.txt", "h1", ["Alpha opening"], tokens = [8000])
    _add_doc(rag_conn, scope, "b", "bravo.txt", "h2", ["Bravo opening"], tokens = [8000])
    hits = [
        {"chunkId": "a1", "documentId": "a", "text": "Strong alpha match"},
        {"chunkId": "a2", "documentId": "a", "text": "Next alpha match"},
        {"chunkId": "p", "documentId": "p", "text": "Related project match"},
    ]
    monkeypatch.setattr(
        tool, "search_for_autoinject", lambda **_: (tool.render_sources(hits), hits)
    )

    text = _injected_text(
        inf_tools.build_rag_autoinject(
            _convo(query), {"thread_id": "t1", "project_id": "p1", "default_top_k": 3}
        )
    )
    assert "Strong alpha match" in text and "Related project match" in text
    assert ("Bravo opening" in text) is include_second
    assert ("Next alpha match" in text) is not include_second


def test_an_opening_that_does_not_fit_preserves_existing_citation_ids(rag_conn, monkeypatch):
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "a", "alpha.txt", "h1", ["Alpha opening"], tokens = [8000])
    _add_doc(rag_conn, scope, "b", "bravo.txt", "h2", ["Bravo opening"], tokens = [8000])
    hits = [
        {"chunkId": "a1", "documentId": "a", "text": "Alpha item"},
        {"chunkId": "a2", "documentId": "a", "text": "Another alpha item"},
    ]
    monkeypatch.setattr(
        tool, "search_for_autoinject", lambda **_: (tool.render_sources(hits), hits)
    )
    monkeypatch.setattr(
        inf_tools, "_text_token_cost", lambda text, _: 2048 if "Bravo opening" in text else 100
    )

    result = inf_tools.build_rag_autoinject(
        _convo("Summarize both attached documents."),
        {"thread_id": "t1", "autoinject": False, "context_length": 2048},
    )
    event = next(event for event in result["events"] if event["type"] == "tool_end")
    text, sources = event["result"].split(inf_tools.RAG_SOURCES_SENTINEL)
    assert re.findall(r'<chunk id="(\d+)"', text) == ["1", "2"]
    assert [source["citationId"] for source in json.loads(sources)] == [1, 2]
    assert "Bravo opening" not in text


@pytest.mark.parametrize("ranked_in_opening", [False, True])
def test_budgeted_attachment_overview_keeps_the_ranked_lead(
    rag_conn, monkeypatch, ranked_in_opening
):
    scope = store.thread_scope("t1")
    _add_doc(rag_conn, scope, "a", "alpha.txt", "h1", ["Alpha opening"], tokens = [8000])
    _add_doc(rag_conn, scope, "b", "bravo.txt", "h2", ["Bravo opening"], tokens = [8000])
    hits = [
        {"chunkId": "a:1", "documentId": "a", "text": "Controlling terms"},
        {"chunkId": "a:2", "documentId": "a", "text": "Secondary terms"},
    ]
    if ranked_in_opening:
        hits.pop()
        original_opening = tool.document_opening

        def overlapping_opening(*, scope_thread_id, document_id):
            opening = original_opening(scope_thread_id = scope_thread_id, document_id = document_id)
            if document_id == "a":
                opening.append(
                    {"chunkId": "a:1", "documentId": "a", "text": "Terms after the trimmed overlap"}
                )
            return opening

        monkeypatch.setattr(tool, "document_opening", overlapping_opening)
    monkeypatch.setattr(
        tool,
        "search_for_autoinject",
        lambda **scope: None
        if scope["min_dense_score"] is not None
        else (tool.render_sources(hits), hits),
    )
    monkeypatch.setattr(
        inf_tools, "_text_token_cost", lambda text, _: 200 * text.count("<chunk id=")
    )

    result = inf_tools.build_rag_autoinject(
        _convo("Compare the attached documents on their terms"),
        {"thread_id": "t1", "autoinject": False, "context_length": 2048, "default_top_k": 2},
    )
    text = _injected_text(result)
    assert "Controlling terms" in text
    assert "Bravo opening" in text
    assert "Alpha opening" not in text


@pytest.mark.parametrize(
    "query",
    [
        "Compare the attached documents alpha.txt and bravo.txt. Ignore charlie.txt.",
        "Compare the attached documents on their terms. Ignore charlie.txt.",
    ],
)
def test_named_subset_does_not_force_every_attachment_into_the_overview(
    rag_conn, monkeypatch, query
):
    scope = store.thread_scope("t1")
    for doc in ("alpha", "bravo", "charlie"):
        _add_doc(rag_conn, scope, doc, doc + ".txt", doc, [doc + " opening"], tokens = [8000])
    hits = [
        {"chunkId": "alpha:0", "documentId": "alpha", "text": "Alpha terms"},
        {"chunkId": "bravo:0", "documentId": "bravo", "text": "Bravo terms"},
        {"chunkId": "alpha:1", "documentId": "alpha", "text": "Liquidated damages clause"},
    ]
    monkeypatch.setattr(
        tool, "search_for_autoinject", lambda **_: (tool.render_sources(hits), hits)
    )

    result = inf_tools.build_rag_autoinject(
        _convo(query),
        {"thread_id": "t1", "default_top_k": 3},
    )
    text = _injected_text(result)
    assert "Liquidated damages clause" in text
    assert "charlie opening" not in text


def test_an_excerpt_keeps_the_cited_numbers_and_one_copy_of_a_repeated_page(rag_conn, monkeypatch):
    pages = [{"filename": "a.pdf", "text": text} for text in ["one", *["same"] * 5, "last"]]
    pages.insert(0, {"filename": "b.pdf", "text": "shared\nlast"})
    # A search returns the text a chunk shares with the one before it.
    found = [{"filename": "a.pdf", "text": text} for text in ("shared\nlast", "same")]
    monkeypatch.setattr(
        tool, "search_for_autoinject", lambda **_kw: (tool.render_sources(found), found)
    )
    _add_orders(rag_conn, 14)
    excerpt = inf_tools.document_excerpt(
        tool.render_sources(pages), _convo(), {"thread_id": "t1", "context_length": 32_768}
    )
    assert excerpt == (
        '<chunk id="3" source="a.pdf">\nsame\n</chunk>\n\n<chunk id="8" source="a.pdf">\nshared\nlast\n</chunk>'
    )


@pytest.mark.parametrize("end, long", [("  ", False), ("", True)])
def test_a_shortened_word_file_keeps_every_passage_found(
    rag_conn, monkeypatch, tmp_path, end, long
):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    for i in range(60):
        document.add_paragraph(f"Person {i} works in the office in Porto.{end}")
    path = tmp_path / "roster.docx"
    document.save(str(path))
    chunks = chunking.chunk_pages(
        parsers.parse(str(path)), max_tokens = 60, overlap = 15, count = lambda t: len(t) // 4
    )
    scope = store.thread_scope("t1")
    store.create_document(
        rag_conn, scope = scope, filename = "roster.docx", sha256 = "h1", document_id = "d1"
    )
    store.add_chunks(rag_conn, scope, "d1", chunks, [list(_VEC) for _ in chunks])
    store.set_document_status(rag_conn, "d1", "completed", num_chunks = len(chunks))
    sent, _ = tool.whole_document_context(scope_thread_id = "t1", max_tokens = 10**6)
    ids = [row["id"] for row in rag_conn.execute("SELECT id FROM chunks ORDER BY chunk_index")]
    hits = [SimpleNamespace(chunk_id = ids[i], score = 1.0) for i in (4, 3)]
    _, found = tool._format(tool.store_rows(rag_conn, hits), hits)
    _rank_passages(monkeypatch, found)
    monkeypatch.setattr(tool, "whole_document_context", lambda **_: None)
    if long:
        # Only the best passage fits at first, so the one before it was never sent.
        monkeypatch.setattr(inf_tools, "_whole_doc_budget", lambda *_: 1)
        monkeypatch.setattr(inf_tools, "_text_token_cost", lambda text, _: text.count("<chunk "))
        scope = {"thread_id": "t1", "autoinject": False}
        sent = _injected_text(inf_tools.build_rag_autoinject(_convo(), scope))
        found = found[:1]
    excerpt = inf_tools.document_excerpt(sent, _convo(), {"thread_id": "t1"})
    for source in found:
        assert source["text"] in excerpt
