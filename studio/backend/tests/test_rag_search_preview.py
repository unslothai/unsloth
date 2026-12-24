# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Trying a search on a knowledge base, searching several at once, and indexing a failed file again."""

import time

import pytest
from fastapi import HTTPException

from core.rag import ingestion, reranker, store, tool
from core.rag.chunking import Chunk
from routes import rag as rag_routes
from utils.paths import ensure_dir, rag_uploads_root

AXES = ("falcon", "harbor", "battery", "price")


def _embed(text):
    vector = [float(text.lower().count(word)) for word in AXES] + [0.4]
    norm = sum(x * x for x in vector) ** 0.5
    return [x / norm for x in vector]


@pytest.fixture
def kb(rag_conn, monkeypatch):
    from core.rag import embeddings

    monkeypatch.setattr(reranker, "enabled", lambda: False)
    monkeypatch.setattr(
        embeddings,
        "encode",
        lambda texts, *, model_name = None, normalize = True: [_embed(t) for t in texts],
    )
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: len(AXES) + 1)

    def make(name, **files):
        kb_id = store.create_kb(rag_conn, name = name)
        scope = store.kb_scope(kb_id)
        for file, text in files.items():
            store.create_document(
                rag_conn, scope = scope, filename = file, sha256 = file, document_id = file, kb_id = kb_id
            )
            chunk = Chunk(text, len(text.split()), None, 0, 0, 0, len(text))
            store.add_chunks(rag_conn, scope, file, [chunk], [_embed(text)])
            store.set_document_status(rag_conn, file, "completed", num_chunks = 1)
        rag_conn.commit()
        return kb_id

    return make


def _explain(kb_id, query, **options):
    payload = rag_routes.ExplainSearchRequest(kb_id = kb_id, query = query, **options)
    return rag_routes.explain_search(payload, subject = "t")


SPEAKERS = {
    "a.md": "falcon battery",
    "b.md": "falcon price",
    "c.md": "harbor battery",
    "d.md": "harbor price",
}


def test_a_tried_search_marks_the_passages_chat_would_use(kb):
    found = _explain(kb("Speakers", **SPEAKERS), "falcon battery", chat_top_k = 2)
    assert found["clearsCutoff"] and found["bestMatch"] == pytest.approx(1.0)
    assert [r["filename"] for r in found["results"]][0] == "a.md"
    assert [r["used"] for r in found["results"]] == [True, True, False, False]
    first = found["results"][0]
    assert first["text"] == "falcon battery" and first["keywords"] and first["meaning"] == 1.0


def test_a_tried_search_under_the_cutoff_still_shows_what_a_picked_base_sends(kb):
    found = _explain(kb("Speakers", **SPEAKERS), "falcon", chat_top_k = 1, min_score = 0.99)
    assert not found["clearsCutoff"] and found["bestMatch"] < 0.99
    assert [r["used"] for r in found["results"]].count(True) == 1


def test_small_talk_is_shown_as_using_nothing(kb):
    found = _explain(kb("Speakers", **SPEAKERS), "ok thanks", min_score = 0.99)
    assert found["results"] and not any(r["used"] for r in found["results"])


def test_a_tried_search_needs_a_base_that_exists(kb):
    for ids, status in (({"kb_id": "gone"}, 404), ({}, 400)):
        with pytest.raises(HTTPException) as refused:
            _explain(ids.get("kb_id"), "falcon")
        assert refused.value.status_code == status


def test_several_bases_are_searched_together(kb):
    first, second = kb("One", **{"a.md": "falcon battery"}), kb("Two", **{"d.md": "harbor price"})
    scope = {"kb_id": first, "kb_ids": [first, second, "", None]}
    assert tool.picked_kb_ids(scope) == [first, second]
    assert tool.picked_kb_ids({"kb_ids": "not a list"}) == []

    def files(kb_id):
        _, sources = tool.search_knowledge_base_with_sources(
            query = "falcon battery harbor price", scope_kb_id = kb_id
        )
        return {source["filename"] for source in sources}

    assert files(tool.picked_kb_ids(scope)) == {"a.md", "d.md"}
    assert files(first) == {"a.md"}


def test_the_reranker_orders_what_chat_is_given(kb, monkeypatch):
    kb_id = kb("Speakers", **SPEAKERS)
    asked = []

    def rerank(query, texts, *, share):
        asked.append(query)
        return [float("price" in text) + float("harbor" in text) for text in texts]

    monkeypatch.setattr(reranker, "enabled", lambda: True)
    monkeypatch.setattr(reranker, "rerank", rerank)

    def names(found):
        return [source["filename"] for source in found[1]]

    search = {"scope_kb_id": kb_id, "top_k": 2}
    assert names(tool.search_for_autoinject(query = "falcon battery", **search))[0] == "d.md"
    assert (
        names(tool.search_knowledge_base_with_sources(query = "falcon battery", **search))[0]
        == "d.md"
    )
    tool.search_for_autoinject(query = "and its battery?", context = ["falcon?"], **search)
    assert asked[-2:] == ["and its battery?", "falcon?\nand its battery?"]

    asked.clear()
    assert tool.search_for_autoinject(query = "hello there", min_dense_score = 0.9, **search) is None
    assert asked == []

    monkeypatch.setattr(reranker, "rerank", lambda query, texts, *, share: None)
    assert names(tool.search_for_autoinject(query = "falcon battery", **search))[0] == "a.md"


def test_the_reranker_reads_a_follow_up_with_and_without_what_came_before(kb, monkeypatch):
    kb_id = kb("Speakers", **SPEAKERS)
    monkeypatch.setattr(reranker, "enabled", lambda: True)

    # Like the real one, which lets a name in the earlier question outvote the one just asked about.
    def rerank(query, texts, *, share):
        assert share == 0.5
        first = "falcon" if "falcon" in query else "harbor"
        return [2.0 * (first in text) + ("price" in query and "price" in text) for text in texts]

    monkeypatch.setattr(reranker, "rerank", rerank)
    monkeypatch.setattr(tool.retrieval, "retrieve_documents", _all_hits)

    def best(query):
        found = tool.search_for_autoinject(
            query = query, context = ["falcon battery"], scope_kb_id = kb_id, min_dense_score = None
        )
        return found[1][0]["filename"]

    assert best("harbor price") == "d.md"

    monkeypatch.setattr(
        reranker,
        "rerank",
        lambda q, texts, *, share: [1.0 * ("falcon" in q and "falcon" in t) for t in texts],
    )
    assert best("the price?").startswith(("a", "b"))


def _all_hits(conn, scope, query, **_options):
    ids = [row["id"] for row in conn.execute("SELECT id FROM chunks ORDER BY id DESC")]
    return [tool.retrieval.Hit(chunk_id, 0.0, dense_score = 0.5) for chunk_id in ids]


def _index(kb_id, path):
    document_id, job_id = ingestion.start_ingestion(
        store.kb_scope(kb_id), kb_id, None, path.name, str(path)
    )
    return document_id, _finish(job_id)


def _finish(job_id):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status = ingestion.get_job_status(job_id)
        if status and status["status"] in ("completed", "failed"):
            return status["status"]
        time.sleep(0.02)
    raise AssertionError("indexing did not finish")


def _retry(document_id):
    return rag_routes.retry_document(document_id, rag_routes.RetryDocumentRequest(), subject = "t")


def test_a_failed_file_is_indexed_again_from_the_copy_studio_kept(
    rag_conn, stub_embeddings, monkeypatch
):
    from core.rag import embeddings

    kb_id = store.create_kb(rag_conn, name = "kb")
    path = ensure_dir(rag_uploads_root()) / "notes.md"
    path.write_text("Falcon battery lasts ten hours.")
    encode = embeddings.encode

    def down(*args, **kwargs):
        raise RuntimeError("the search model did not start")

    monkeypatch.setattr(embeddings, "encode", down)
    failed, status = _index(kb_id, path)
    assert status == "failed"

    monkeypatch.setattr(embeddings, "encode", encode)
    started = _retry(failed)
    assert started["filename"] == "notes.md" and _finish(started["jobId"]) == "completed"
    documents = store.list_documents(rag_conn, store.kb_scope(kb_id))
    assert [(d["filename"], d["status"]) for d in documents] == [("notes.md", "completed")]
    assert path.is_file()

    with pytest.raises(HTTPException) as refused:
        _retry(started["documentId"])
    assert refused.value.status_code == 409


def test_a_failed_file_whose_copy_is_gone_asks_for_a_new_upload(rag_conn):
    kb_id = store.create_kb(rag_conn, name = "kb")
    store.create_document(
        rag_conn,
        scope = store.kb_scope(kb_id),
        filename = "x.pdf",
        sha256 = "x",
        document_id = "x",
        kb_id = kb_id,
        stored_path = "/nowhere/x.pdf",
    )
    store.set_document_status(rag_conn, "x", "failed", error = "boom")
    rag_conn.commit()
    with pytest.raises(HTTPException) as refused:
        _retry("x")
    assert refused.value.status_code == 410
    with pytest.raises(HTTPException) as refused:
        _retry("unknown")
    assert refused.value.status_code == 404


def test_the_language_check_answers_for_a_base(rag_conn):
    kb_id = store.create_kb(rag_conn, name = "kb")
    checked = rag_routes.language_check(kb_id = kb_id, project_id = None, subject = "t")
    assert checked["needsMultilingualModel"] is False and checked["suggestedModel"]
