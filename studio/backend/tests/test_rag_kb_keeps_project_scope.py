# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#9485: picking a knowledge base in a project chat must not drop the project's sources."""

import asyncio
import json
import math

import pytest

from core.rag import store, tool
from core.rag.chunking import Chunk

VOCAB = ["alpha", "bravo", "company", "customer", "thread"]


def _embed(text):
    v = [float(text.lower().count(w)) for w in VOCAB]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


@pytest.fixture
def bow_embeddings(monkeypatch):
    from core.rag import embeddings
    monkeypatch.setattr(
        embeddings,
        "encode",
        lambda texts, *, model_name = None, normalize = True: [_embed(t) for t in texts],
    )
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: len(VOCAB))


def _add_doc(conn, scope, doc_id, filename, text):
    store.create_document(conn, scope = scope, filename = filename, sha256 = doc_id, document_id = doc_id)
    chunk = Chunk(
        text = text,
        token_count = len(text.split()),
        page_number = None,
        source_page_index = 0,
        chunk_index = 0,
        page_char_start = 0,
        page_char_end = len(text),
    )
    store.add_chunks(conn, scope, doc_id, [chunk], [_embed(text)])
    conn.execute("UPDATE documents SET status='completed', num_chunks=1 WHERE id=?", (doc_id,))
    conn.commit()


def test_scope_resolution():
    assert tool._resolve_scope("K", "T", "P") == ["kb_K", "project_P"]
    assert tool._resolve_scope("K", "T", None) == "kb_K"
    assert tool._resolve_scope(None, "T", "P") == ["project_P", "thread_T"]
    # The conversation archive stays exclusive.
    assert tool._resolve_scope("K", "T", "P", "C") == store.conversation_archive_scope("C")


def _seed(conn):
    _add_doc(conn, "kb_K", "dk", "company.pdf", "alpha bravo company policy")
    _add_doc(conn, "project_P", "dp", "customer.pdf", "alpha bravo customer notes")
    _add_doc(conn, "thread_T", "dt", "thread.pdf", "alpha bravo thread upload")


def test_search_with_kb_also_reads_project(rag_conn, bow_embeddings):
    _seed(rag_conn)
    _, sources = tool.search_knowledge_base_with_sources(
        query = "alpha bravo", scope_kb_id = "K", scope_thread_id = "T", scope_project_id = "P"
    )
    assert {s["filename"] for s in sources} == {"company.pdf", "customer.pdf"}


def test_autoinject_with_kb_also_reads_project(rag_conn, bow_embeddings, monkeypatch):
    from core.inference import tools
    from storage import rag_db

    monkeypatch.setattr(rag_db, "RAG_AVAILABLE", True, raising = False)
    monkeypatch.setattr(rag_db, "rag_available", lambda: True, raising = False)
    _seed(rag_conn)
    out = tools.build_rag_autoinject(
        [{"role": "user", "content": "alpha bravo"}],
        {
            "kb_id": "K",
            "thread_id": "T",
            "project_id": "P",
            "autoinject": True,
            "autoinject_min_score": 0.0,
        },
    )
    blob = json.dumps(out)
    assert "company.pdf" in blob and "customer.pdf" in blob and "thread.pdf" not in blob


def test_roster_with_kb_also_names_project(rag_conn):
    from routes import inference

    _seed(rag_conn)
    tools = [{"type": "function", "function": {"name": "search_knowledge_base"}}]
    out = asyncio.run(
        inference._apply_rag_nudge(
            "", tools, rag_scope = {"kb_id": "K", "thread_id": "T", "project_id": "P"}
        )
    )
    assert '"company.pdf"' in out and '"customer.pdf"' in out and '"thread.pdf"' not in out


def test_comparing_both_project_reports_keeps_both_sources(rag_conn, bow_embeddings, monkeypatch):
    from core.inference import tools
    from storage import rag_db

    texts = [
        f"office relocation schedule equipment starts September {day}. " * 5 for day in range(1, 7)
    ]
    store.create_document(
        rag_conn, scope = "project_P", filename = "move plan.pdf", sha256 = "plan", document_id = "plan"
    )
    chunks = [
        Chunk(text, len(text.split()), None, index, index, 0, len(text))
        for index, text in enumerate(texts)
    ]
    store.add_chunks(rag_conn, "project_P", "plan", chunks, [_embed(text) for text in texts])
    rag_conn.execute("UPDATE documents SET status='completed', num_chunks=6 WHERE id='plan'")
    rag_conn.commit()
    _add_doc(
        rag_conn, "project_P", "notice", "facilities notice.pdf", "Equipment moves in October."
    )
    monkeypatch.setattr(rag_db, "RAG_AVAILABLE", True, raising = False)
    monkeypatch.setattr(rag_db, "rag_available", lambda: True, raising = False)
    scope = {
        "project_id": "P",
        "thread_id": "T",
        "autoinject": True,
        "mode": "lexical",
    }

    comparison = "Compare both reports on the office relocation schedule and equipment dates."
    overview = "Summarize both reports."
    fact = "When does the office relocation schedule start?"
    for query in (comparison, overview):
        built = tools.build_rag_autoinject([{"role": "user", "content": query}], scope)
        assert built is not None
        serialized = json.dumps(built)
        assert "move plan.pdf" in serialized and "Equipment moves in October." in serialized

        _, manual_sources = tool.search_knowledge_base_with_sources(
            query = query, scope_project_id = "P", top_k = 5, mode = "lexical"
        )
        assert {s["documentId"] for s in manual_sources} == {"plan", "notice"}
        assert len(manual_sources) <= 5

    _, fact_sources = tool.search_knowledge_base_with_sources(
        query = fact, scope_project_id = "P", top_k = 5, mode = "lexical"
    )
    assert len(fact_sources) == 5
    assert {s["documentId"] for s in fact_sources} == {"plan"}


@pytest.mark.parametrize(
    "query, scope",
    [
        ("Compare both attached documents on the thread upload.", {"scope_thread_id": "T"}),
        ("Compare all reports in the knowledge base on company policy.", {"scope_kb_id": "K"}),
    ],
)
def test_attachment_or_kb_comparison_does_not_pull_project_sources(rag_conn, query, scope):
    _add_doc(rag_conn, "thread_T", "t1", "thread one.pdf", "thread upload alpha")
    _add_doc(rag_conn, "thread_T", "t2", "thread two.pdf", "thread upload bravo")
    _add_doc(rag_conn, "kb_K", "k1", "company one.pdf", "company policy alpha")
    _add_doc(rag_conn, "kb_K", "k2", "company two.pdf", "company policy bravo")
    _add_doc(rag_conn, "project_P", "p1", "project one.pdf", "unrelated roadmap")
    _add_doc(rag_conn, "project_P", "p2", "project two.pdf", "unrelated budget")

    _, sources = tool.search_knowledge_base_with_sources(
        query = query, scope_project_id = "P", top_k = 2, mode = "lexical", **scope
    )
    assert {s["documentId"] for s in sources} & {"p1", "p2"} == set()


def test_project_comparison_topic_naming_kb_keeps_both_sources(rag_conn):
    texts = [f"knowledge base performance benchmark run {i}. " * 3 for i in range(4)]
    store.create_document(
        rag_conn, scope = "project_P", filename = "bench.pdf", sha256 = "bench", document_id = "bench"
    )
    chunks = [
        Chunk(text, len(text.split()), None, index, index, 0, len(text))
        for index, text in enumerate(texts)
    ]
    store.add_chunks(rag_conn, "project_P", "bench", chunks, [_embed(text) for text in texts])
    rag_conn.execute("UPDATE documents SET status='completed', num_chunks=4 WHERE id='bench'")
    rag_conn.commit()
    _add_doc(rag_conn, "project_P", "notes", "notes.pdf", "Latency notes.")

    _, sources = tool.search_knowledge_base_with_sources(
        query = "Compare both project reports on knowledge base performance.",
        scope_project_id = "P",
        top_k = 2,
        mode = "lexical",
    )
    assert {s["documentId"] for s in sources} == {"bench", "notes"}
