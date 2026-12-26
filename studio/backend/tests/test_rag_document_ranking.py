# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""How uploaded documents are ranked, cut off and searched for a follow-up question."""

import json
import math
import time

import pytest
from fastapi import HTTPException

from core.inference import tools
from core.rag import document_query, embeddings, ingestion, reranker, retrieval, store, tool
from core.rag.chunking import Chunk
from routes import rag as rag_routes
from utils.paths import ensure_dir, rag_uploads_root

AXES = ("falcon", "harbor", "battery", "guarantee", "price")


def _unit(vector):
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def _embed(text):
    return _unit([float(text.lower().count(word)) for word in AXES] + [0.4])


@pytest.fixture
def add(rag_conn, monkeypatch):
    monkeypatch.setattr(reranker, "enabled", lambda: False)
    monkeypatch.setattr(
        embeddings,
        "encode",
        lambda texts, *, model_name = None, normalize = True: [_embed(t) for t in texts],
    )
    monkeypatch.setattr(embeddings, "dim", lambda model_name = None: len(AXES) + 1)

    def _add(
        scope,
        name,
        text,
        vector = None,
    ):
        store.create_document(rag_conn, scope = scope, filename = name, sha256 = name, document_id = name)
        chunk = Chunk(text, len(text.split()), None, 0, 0, 0, len(text))
        store.add_chunks(rag_conn, scope, name, [chunk], [vector or _embed(text)])
        store.set_document_status(rag_conn, name, "completed", num_chunks = 1)

    return _add


def _names(found):
    return [source["filename"] for source in found[1]]


def test_passages_just_under_the_cutoff_stay_beside_one_above_it(add):
    query = "price"
    for name, score in (("basic", 0.79), ("team", 0.69), ("enterprise", 0.63)):
        vector = [math.sqrt(1 - score * score), 0, 0, 0, 0, 0]
        vector = [v + score * q for v, q in zip(vector, _axis("price"))]
        add("kb_K", name, f"{name} plan", vector)
    found = tool.search_for_autoinject(query = query, scope_kb_id = "K", top_k = 4)
    assert set(_names(found)) == {"basic", "team", "enterprise"}


def test_keyword_hits_are_still_used_while_the_search_model_downloads(add, monkeypatch):
    from core.inference import tools

    add("kb_K", "plans", "price of the basic plan")

    def pending(*_args, **_kwargs):
        raise embeddings.EmbeddingModelDownloadRequiredError("still downloading")

    monkeypatch.setattr(retrieval, "retrieve_dense", pending)
    built = tools.build_rag_autoinject(
        [{"role": "user", "content": "price of the basic plan"}], {"kb_id": "K"}
    )
    assert "price of the basic plan" in built["messages"][1]["content"]


def _axis(word):
    return [1.0 if axis == word else 0.0 for axis in AXES] + [0.0]


def test_words_that_only_phrase_the_question_do_not_rank(add, rag_conn):
    add("kb_K", "junk", "how do you do and how does it do what you do")
    add("kb_K", "right", "price")
    hits = retrieval.retrieve_documents(
        rag_conn, "kb_K", "how do you do it, what is the price?", mode = "lexical"
    )
    assert [h.chunk_id for h in hits] == ["right:0"]


def _speakers(add, scope):
    for name in ("falcon", "harbor"):
        for part in ("battery", "guarantee"):
            add(scope, f"{name}-{part}", f"{name} {part}")


FIRST = {"role": "user", "content": "falcon battery"}


@pytest.mark.parametrize("scope", [{"kb_id": "K"}, {"project_id": "K"}])
@pytest.mark.parametrize("mode", ["hybrid", "dense", "lexical"])
def test_follow_up_finds_the_thing_the_earlier_question_named(add, scope, mode):
    _speakers(add, "kb_K" if "kb_id" in scope else "project_K")
    chat = [FIRST, {"role": "user", "content": "and its guarantee?"}]
    built = tools.build_rag_autoinject(
        chat, {**scope, "autoinject": True, "mode": mode, "default_top_k": 1}
    )
    assert built is not None
    assert "falcon guarantee" in json.dumps(built["messages"])


@pytest.mark.parametrize("asked, found", [("price", "prices"), ("thanks, that is all", None)])
def test_a_new_topic_or_thanks_is_not_pulled_back_to_the_old_one(add, asked, found):
    _speakers(add, "project_P")
    add("project_P", "prices", "price")
    chat = [FIRST, {"role": "user", "content": asked}]
    built = tools.build_rag_autoinject(
        chat, {"project_id": "P", "autoinject": True, "default_top_k": 1}
    )
    assert (built is None) if found is None else (found in json.dumps(built["messages"]))


def test_several_bases_are_searched_together(add):
    add("kb_A", "a.md", "falcon")
    add("kb_B", "b.md", "falcon")
    picked = document_query.picked_kb_ids({"kb_id": "A", "kb_ids": ["A", "B", None]})
    assert picked == ["A", "B"]
    assert set(_names(tool.search_for_autoinject(query = "falcon", scope_kb_id = picked))) == {
        "a.md",
        "b.md",
    }


def test_the_reranker_reads_a_follow_up_with_and_without_what_came_before(add, monkeypatch):
    _speakers(add, "kb_K")

    def rerank(query, texts, *, share):
        return [float(text.split()[0] in query) for text in texts]

    monkeypatch.setattr(reranker, "enabled", lambda: True)
    monkeypatch.setattr(reranker, "rerank", rerank)

    def best(query):
        found = tool.search_for_autoinject(
            query = query, context = ["falcon battery"], scope_kb_id = "K", min_dense_score = None
        )
        return _names(found)[0]

    assert best("harbor").startswith("harbor")
    assert best("its guarantee?").startswith("falcon")


@pytest.mark.parametrize(
    "asked, cutoff, clears, used",
    [("falcon battery", 0.7, True, 2), ("falcon", 0.99, False, 2), ("ok thanks", 0.99, False, 0)],
)
def test_a_tried_search_marks_the_passages_chat_would_use(
    add, rag_conn, asked, cutoff, clears, used
):
    kb_id = store.create_kb(rag_conn, name = "kb")
    _speakers(add, store.kb_scope(kb_id))
    payload = rag_routes.ExplainSearchRequest(
        kb_id = kb_id, query = asked, chat_top_k = 2, min_score = cutoff
    )
    found = rag_routes.explain_search(payload, subject = "t")
    assert found["clearsCutoff"] is clears
    assert sum(result["used"] for result in found["results"]) == used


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
    kb_id = store.create_kb(rag_conn, name = "kb")
    path = ensure_dir(rag_uploads_root()) / "notes.md"
    path.write_text("Falcon battery lasts ten hours.")
    encode = embeddings.encode

    def down(*args, **kwargs):
        raise RuntimeError("the search model did not start")

    monkeypatch.setattr(embeddings, "encode", down)
    failed, job = ingestion.start_ingestion(
        store.kb_scope(kb_id), kb_id, None, path.name, str(path)
    )
    assert _finish(job) == "failed"

    monkeypatch.setattr(embeddings, "encode", encode)
    started = _retry(failed)
    assert started["filename"] == "notes.md" and _finish(started["jobId"]) == "completed"
    documents = store.list_documents(rag_conn, store.kb_scope(kb_id))
    assert [(d["filename"], d["status"]) for d in documents] == [("notes.md", "completed")]
    with pytest.raises(HTTPException) as refused:
        _retry(started["documentId"])
    assert refused.value.status_code == 409


def test_removing_a_failed_second_read_leaves_the_file_of_the_first(
    rag_conn, stub_embeddings, monkeypatch
):
    kb_id = store.create_kb(rag_conn, name = "kb")
    path = ensure_dir(rag_uploads_root()) / "notes.md"
    path.write_text("Falcon battery lasts ten hours.")
    first, job = ingestion.start_ingestion(store.kb_scope(kb_id), kb_id, None, path.name, str(path))
    assert _finish(job) == "completed"

    def down(*args, **kwargs):
        raise RuntimeError("the search model did not start")

    monkeypatch.setattr(ingestion, "can_reread", lambda *_: True)
    monkeypatch.setattr(embeddings, "encode", down)
    second = _retry(first)
    assert _finish(second["jobId"]) == "failed"
    rag_routes.delete_document(second["documentId"], subject = "t")
    assert store.get_document(rag_conn, first)["status"] == "completed"
    assert path.is_file()
