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
KB_PICKS = pytest.mark.parametrize("pick", [{"kb_id": "K"}, {"kb_ids": ["K"]}])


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


@KB_PICKS
def test_autoinject_with_kb_also_reads_project(rag_conn, bow_embeddings, monkeypatch, pick):
    from core.inference import tools
    from storage import rag_db

    monkeypatch.setattr(rag_db, "RAG_AVAILABLE", True, raising = False)
    monkeypatch.setattr(rag_db, "rag_available", lambda: True, raising = False)
    _seed(rag_conn)
    out = tools.build_rag_autoinject(
        [{"role": "user", "content": "alpha bravo"}],
        {
            **pick,
            "thread_id": "T",
            "project_id": "P",
            "autoinject": True,
            "autoinject_min_score": 0.0,
        },
    )
    blob = json.dumps(out)
    assert "company.pdf" in blob and "customer.pdf" in blob and "thread.pdf" not in blob


@KB_PICKS
def test_roster_with_kb_also_names_project(rag_conn, pick):
    from routes import inference

    _seed(rag_conn)
    tools = [{"type": "function", "function": {"name": "search_knowledge_base"}}]
    out = asyncio.run(
        inference._apply_rag_nudge(
            "", tools, rag_scope = {**pick, "thread_id": "T", "project_id": "P"}
        )
    )
    assert '"company.pdf"' in out and '"customer.pdf"' in out and '"thread.pdf"' not in out


def test_exact_filename_prioritizes_the_named_document_in_its_scope(rag_conn, bow_embeddings):
    _add_doc(rag_conn, "kb_K", "named", "May invoices.pdf", "The total was 178 dollars.")
    _add_doc(rag_conn, "kb_K", "other", "April invoices.pdf", "invoice total total May May")
    _add_doc(rag_conn, "kb_hidden", "hidden", "May invoices.pdf", "The total was 999 dollars.")

    query = "What was the invoice total in MAY INVOICES.PDF?"
    _, sources = tool.search_knowledge_base_with_sources(
        query = query, scope_kb_id = "K", top_k = 1, mode = "lexical"
    )
    assert [source["documentId"] for source in sources] == ["named"]
    assert "178 dollars" in sources[0]["text"]

    _, similar = tool.search_knowledge_base_with_sources(
        query = "What was the invoice total in May invoices.pdf.bak?",
        scope_kb_id = "K",
        top_k = 1,
        mode = "lexical",
    )
    assert [source["documentId"] for source in similar] == ["other"]

    # Nothing clears the floor, so the caller's unfloored retry is what reserves the named file.
    assert tool.search_for_autoinject(query = query, scope_kb_id = "K", top_k = 1, mode = "lexical") is None
    result = tool.search_for_autoinject(
        query = query, scope_kb_id = "K", top_k = 1, mode = "lexical", min_dense_score = None
    )
    assert result is not None
    assert [source["documentId"] for source in result[1]] == ["named"]


def test_a_file_in_a_folder_is_found_by_its_bare_name(rag_conn, bow_embeddings):
    _add_doc(rag_conn, "kb_K", "named", "Book/one/May.md", "The total was 178 dollars.")
    _add_doc(rag_conn, "kb_K", "other", "Book/April.md", "invoice total total may may")
    _, sources = tool.search_knowledge_base_with_sources(
        query = "What was the invoice total in may.md?", scope_kb_id = "K", top_k = 1, mode = "lexical"
    )
    assert [source["documentId"] for source in sources] == ["named"]


def test_a_filename_inside_a_longer_named_filename_gets_no_slot(rag_conn):
    _add_doc(rag_conn, "kb_K", "signed", "report.pdf (signed).pdf", "Signed total 42.")
    _add_doc(rag_conn, "kb_K", "draft", "report.pdf", "Draft total total 7.")
    _add_doc(rag_conn, "kb_K", "q1", "Q1 report.pdf", "Quarter total 12.")

    def named(query, top_k):
        _, sources = tool.search_knowledge_base_with_sources(
            query = query, scope_kb_id = "K", top_k = top_k, mode = "lexical"
        )
        return [source["documentId"] for source in sources]

    assert named("What is the total in report.pdf (signed).pdf?", 1) == ["signed"]
    assert named("What is the total in Q1 report.pdf?", 1) == ["q1"]
    assert named("Compare Q1 report.pdf with report.pdf", 2) == ["q1", "draft"]


def test_lexical_autoinject_naming_a_file_keeps_the_other_admitted_passages(
    rag_conn, bow_embeddings
):
    _add_doc(rag_conn, "kb_K", "notes", "notes.txt", "alpha notes")
    _add_doc(rag_conn, "kb_K", "other", "other.txt", "alpha other")
    _add_doc(rag_conn, "kb_K", "third", "third.txt", "alpha third")

    result = tool.search_for_autoinject(
        query = "alpha in notes.txt", scope_kb_id = "K", top_k = 3, mode = "lexical"
    )
    assert result is not None
    ids = [source["documentId"] for source in result[1]]
    assert ids[0] == "notes" and sorted(ids) == ["notes", "other", "third"]


def test_a_filename_shared_by_kb_and_project_follows_retrieval_rank(rag_conn):
    _add_doc(rag_conn, "kb_K", "kb_report", "report.pdf", "alpha company policy")
    _add_doc(rag_conn, "project_P", "project_report", "report.pdf", "customer deployment endpoint")

    _, sources = tool.search_knowledge_base_with_sources(
        query = "What is the customer deployment endpoint in report.pdf?",
        scope_kb_id = "K",
        scope_project_id = "P",
        top_k = 1,
        mode = "lexical",
    )
    assert [source["documentId"] for source in sources] == ["project_report"]


def test_named_document_passage_is_ranked_with_the_original_words(rag_conn):
    texts = ["Title page", "Die Straße ist gesperrt."]
    store.create_document(
        rag_conn, scope = "kb_K", filename = "plan.pdf", sha256 = "plan", document_id = "plan"
    )
    store.add_chunks(
        rag_conn,
        "kb_K",
        "plan",
        [
            Chunk(
                text = text,
                token_count = len(text.split()),
                page_number = None,
                source_page_index = i,
                chunk_index = i,
                page_char_start = 0,
                page_char_end = len(text),
            )
            for i, text in enumerate(texts)
        ],
        [_embed(text) for text in texts],
    )
    rag_conn.execute("UPDATE documents SET status='completed', num_chunks=2 WHERE id='plan'")
    rag_conn.commit()
    _add_doc(rag_conn, "kb_K", "other", "other.txt", "Straße Straße Straße")

    _, sources = tool.search_knowledge_base_with_sources(
        query = "Straße (plan.pdf)", scope_kb_id = "K", top_k = 1, mode = "lexical"
    )
    assert [source["text"] for source in sources] == ["Die Straße ist gesperrt."]


def test_each_named_file_gets_a_slot_before_a_same_named_copy(rag_conn):
    _add_doc(rag_conn, "kb_K", "kb_report", "report.pdf", "alpha company policy")
    _add_doc(rag_conn, "project_P", "project_report", "report.pdf", "customer deployment endpoint")
    _add_doc(rag_conn, "project_P", "details", "details.pdf", "bravo thread notes")

    _, sources = tool.search_knowledge_base_with_sources(
        query = "Compare report.pdf with details.pdf",
        scope_kb_id = "K",
        scope_project_id = "P",
        top_k = 2,
        mode = "lexical",
    )
    ids = [source["documentId"] for source in sources]
    assert len(ids) == 2 and "details" in ids


@KB_PICKS
def test_kb_autoinject_below_the_floor_keeps_the_unfloored_retry(rag_conn, bow_embeddings, pick):
    from core.inference import tools as inf_tools

    _add_doc(rag_conn, "kb_K", "report", "report.pdf", "alpha company")
    _add_doc(rag_conn, "kb_K", "first", "first.pdf", "bravo customer")
    _add_doc(rag_conn, "kb_K", "second", "second.pdf", "alpha customer")

    result = inf_tools.build_rag_autoinject(
        [{"role": "user", "content": "Explain alpha and bravo using report.pdf"}],
        {**pick, "autoinject": True, "mode": "hybrid"},
    )
    injected = next(m for m in result["messages"] if m.get("role") == "tool")["content"]
    assert injected.index("alpha company") < injected.index("customer")
    assert "bravo customer" in injected and "alpha customer" in injected


def test_named_files_passage_ranked_past_top_k_is_used_over_its_cover(rag_conn, monkeypatch):
    from core.rag import embeddings

    def add(doc_id, filename, texts, vectors):
        store.create_document(
            rag_conn, scope = "kb_K", filename = filename, sha256 = doc_id, document_id = doc_id
        )
        chunks = [
            Chunk(
                text = text,
                token_count = 1,
                page_number = None,
                source_page_index = i,
                chunk_index = i,
                page_char_start = 0,
                page_char_end = len(text),
            )
            for i, text in enumerate(texts)
        ]
        store.add_chunks(rag_conn, "kb_K", doc_id, chunks, vectors)
        store.set_document_status(rag_conn, doc_id, "completed", num_chunks = len(texts))

    add("other", "other.txt", ["COMPETITOR"], [[0.95, 0.312, 0.0, 0.0]])
    add(
        "named",
        "named.pdf",
        ["COVER", "SEMANTIC_PASSAGE"],
        [[0.0, 0.0, 0.0, 1.0], [0.92, 0.0, 0.392, 0.0]],
    )
    monkeypatch.setattr(
        embeddings,
        "encode",
        lambda texts, *, model_name = None, normalize = True: [[1.0, 0.0, 0.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: 4)

    query = "what does named.pdf conclude"
    for mode in ("hybrid", "dense"):
        for floor in (0.70, None):
            result = tool.search_for_autoinject(
                query = query, scope_kb_id = "K", top_k = 1, min_dense_score = floor, mode = mode
            )
            assert result is not None
            assert [source["text"] for source in result[1]] == ["SEMANTIC_PASSAGE"]
        _, sources = tool.search_knowledge_base_with_sources(
            query = query, scope_kb_id = "K", top_k = 1, mode = mode
        )
        assert [source["text"] for source in sources] == ["SEMANTIC_PASSAGE"]


def test_a_longer_filename_still_indexing_keeps_its_shorter_prefix_unnamed(rag_conn):
    _add_doc(rag_conn, "kb_K", "draft", "report.pdf", "draft notes")
    store.create_document(
        rag_conn,
        scope = "kb_K",
        filename = "report.pdf (signed).pdf",
        sha256 = "signed",
        document_id = "signed",
    )
    _add_doc(rag_conn, "kb_K", "other", "other.txt", "signed total alpha")

    _, sources = tool.search_knowledge_base_with_sources(
        query = "signed total in report.pdf (signed).pdf", scope_kb_id = "K", top_k = 1, mode = "lexical"
    )
    assert [source["documentId"] for source in sources] == ["other"]


def test_unfloored_autoinject_reserves_a_named_file_no_passage_matches(rag_conn):
    _add_doc(rag_conn, "kb_K", "report", "report.pdf", "alpha bravo")

    result = tool.search_for_autoinject(
        query = "Summarize report.pdf", scope_kb_id = "K", mode = "lexical", min_dense_score = None
    )
    assert result is not None
    assert [source["documentId"] for source in result[1]] == ["report"]


def test_floored_autoinject_picks_the_named_files_best_passage_below_the_floor(
    rag_conn, monkeypatch
):
    from core.rag import embeddings

    for doc_id, filename, texts, vectors in (
        ("other", "other.txt", ["COMPETITOR"], [[0.95, 0.312, 0.0, 0.0]]),
        ("named", "named.pdf", ["COVER", "ANSWER"], [[0.0, 0.0, 0.0, 1.0], [0.65, 0.0, 0.76, 0.0]]),
    ):
        store.create_document(
            rag_conn, scope = "kb_K", filename = filename, sha256 = doc_id, document_id = doc_id
        )
        chunks = [
            Chunk(
                text = text,
                token_count = 1,
                page_number = None,
                source_page_index = i,
                chunk_index = i,
                page_char_start = 0,
                page_char_end = len(text),
            )
            for i, text in enumerate(texts)
        ]
        store.add_chunks(rag_conn, "kb_K", doc_id, chunks, vectors)
        store.set_document_status(rag_conn, doc_id, "completed", num_chunks = len(texts))
    monkeypatch.setattr(
        embeddings,
        "encode",
        lambda texts, *, model_name = None, normalize = True: [[1.0, 0.0, 0.0, 0.0] for _ in texts],
    )
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: 4)

    result = tool.search_for_autoinject(
        query = "what does named.pdf conclude", scope_kb_id = "K", top_k = 1, mode = "dense"
    )
    assert result is not None
    assert [source["text"] for source in result[1]] == ["ANSWER"]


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


def test_project_comparison_naming_one_file_keeps_both_and_leads_with_it(rag_conn):
    _add_doc(rag_conn, "project_P", "plan", "move plan.pdf", "relocation relocation schedule")
    _add_doc(rag_conn, "project_P", "notice", "notice.pdf", "Equipment moves in October.")

    _, sources = tool.search_knowledge_base_with_sources(
        query = "Compare both project reports on relocation, starting with notice.pdf",
        scope_project_id = "P",
        top_k = 2,
        mode = "lexical",
    )
    assert [s["documentId"] for s in sources] == ["notice", "plan"]


def test_project_comparison_naming_a_file_shared_with_the_kb_keeps_both_project_sources(rag_conn):
    _add_doc(rag_conn, "kb_K", "kb_notice", "notice.pdf", "relocation relocation notice")
    _add_doc(rag_conn, "project_P", "plan", "move plan.pdf", "relocation schedule")
    _add_doc(rag_conn, "project_P", "notice", "notice.pdf", "Equipment moves in October.")

    query = "Compare both project reports on relocation, starting with notice.pdf"
    _, sources = tool.search_knowledge_base_with_sources(
        query = query, scope_kb_id = "K", scope_project_id = "P", top_k = 2, mode = "lexical"
    )
    assert [s["documentId"] for s in sources] == ["notice", "plan"]
    found = tool.search_for_autoinject(
        query = query,
        scope_kb_id = "K",
        scope_project_id = "P",
        top_k = 2,
        mode = "lexical",
        min_dense_score = None,
    )
    assert [s["documentId"] for s in found[1]] == ["notice", "plan"]


def test_project_comparison_naming_a_kb_file_uses_its_pooled_passage(rag_conn, bow_embeddings):
    for doc_id in ("p1", "p2", "p3"):
        _add_doc(rag_conn, "project_P", doc_id, f"{doc_id}.pdf", "unrelated roadmap")
    texts = ["Table of contents.", "customercompany figures"]
    store.create_document(
        rag_conn, scope = "kb_K", filename = "spec.txt", sha256 = "spec", document_id = "spec"
    )
    chunks = [Chunk(t, len(t.split()), None, i, i, 0, len(t)) for i, t in enumerate(texts)]
    store.add_chunks(rag_conn, "kb_K", "spec", chunks, [_embed(t) for t in texts])
    rag_conn.execute("UPDATE documents SET status='completed', num_chunks=2 WHERE id='spec'")
    rag_conn.commit()

    _, sources = tool.search_knowledge_base_with_sources(
        query = "Compare all project sources on company customer in spec.txt",
        scope_kb_id = "K",
        scope_project_id = "P",
        top_k = 3,
        mode = "dense",
    )
    assert sources[0]["documentId"] == "spec"
    assert "customercompany" in sources[0]["text"]


@pytest.mark.parametrize(
    "query", ["Compare both documents", "Summarize each document", "Summarize each file."]
)
def test_comparing_a_small_kb_gives_every_file_a_passage(rag_conn, query):
    texts = [f"vendor agreement document clause {i}. " * 5 for i in range(6)]
    store.create_document(
        rag_conn, scope = "kb_K", filename = "vendor.txt", sha256 = "vendor", document_id = "vendor"
    )
    chunks = [Chunk(t, len(t.split()), None, i, i, 0, len(t)) for i, t in enumerate(texts)]
    store.add_chunks(rag_conn, "kb_K", "vendor", chunks, [_embed(t) for t in texts])
    rag_conn.execute("UPDATE documents SET status='completed', num_chunks=6 WHERE id='vendor'")
    rag_conn.commit()
    _add_doc(rag_conn, "kb_K", "terms", "terms.txt", "Payment is due in 30 days.")
    _add_doc(rag_conn, "project_P", "p1", "roadmap.pdf", "document file roadmap")

    _, sources = tool.search_knowledge_base_with_sources(
        query = query, scope_kb_id = "K", top_k = 4, mode = "lexical"
    )
    assert {s["documentId"] for s in sources} == {"vendor", "terms"}
    found = tool.search_for_autoinject(
        query = query, scope_kb_id = "K", top_k = 4, mode = "lexical", min_dense_score = None
    )
    assert {s["documentId"] for s in found[1]} == {"vendor", "terms"}
    _, sources = tool.search_knowledge_base_with_sources(
        query = query, scope_kb_id = "K", scope_project_id = "P", top_k = 4, mode = "lexical"
    )
    assert "terms" in {s["documentId"] for s in sources}


def test_each_document_in_the_singular_asks_for_every_file():
    from core.rag.document_query import requested_document_set_size

    assert requested_document_set_size("Summarize each document") == 0
    assert requested_document_set_size("Summarize each file", project = True) == 0
    assert requested_document_set_size("Summarize the attached document") is None
    assert requested_document_set_size("Summarize my report") is None
