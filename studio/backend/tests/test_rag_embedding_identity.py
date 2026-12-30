# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import math

import pytest

from core.rag import config, embeddings, ingestion, retrieval, store, vec_cache
from core.rag.chunking import Chunk
from storage import rag_db

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# A model may be a local path, and on Windows that carries the separator.
WINDOWS_MODEL = r"C:\models\bge-small-en-v1.5"

_VOCAB = ["alpha", "bravo", "charlie", "delta"]


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding = "utf-8")
    return str(path)


def _ingest(tmp_path, scope, name, text):
    document_id, _ = ingestion.start_ingestion(
        scope = scope,
        kb_id = None,
        thread_id = None,
        filename = name,
        stored_path = _write(tmp_path, name, text),
        model_name = MODEL,
        background = False,
    )
    return document_id


def test_index_written_by_llama_is_stale_for_a_sentence_transformers_query(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: True)
    scope = store.kb_scope("K1")
    _ingest(tmp_path, scope, "doc.txt", "alpha bravo charlie")

    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: False)
    conn = rag_db.get_connection()
    try:
        assert retrieval.retrieve_dense(conn, scope, "alpha bravo", k = 5, model_name = MODEL) == []
    finally:
        conn.close()


def test_index_written_by_sentence_transformers_is_stale_for_a_llama_query(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: False)
    scope = store.kb_scope("K2")
    _ingest(tmp_path, scope, "doc.txt", "alpha bravo charlie")

    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: True)
    conn = rag_db.get_connection()
    try:
        assert retrieval.retrieve_dense(conn, scope, "alpha bravo", k = 5, model_name = MODEL) == []
    finally:
        conn.close()


def test_the_same_backend_still_answers_its_own_index(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: True)
    scope = store.kb_scope("K3")
    _ingest(tmp_path, scope, "doc.txt", "alpha bravo charlie")
    conn = rag_db.get_connection()
    try:
        assert retrieval.retrieve_dense(conn, scope, "alpha bravo", k = 5, model_name = MODEL)
    finally:
        conn.close()


def test_re_uploading_after_a_backend_change_reindexes_instead_of_deduping(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: True)
    scope = store.kb_scope("K4")
    first = _ingest(tmp_path, scope, "doc.txt", "alpha bravo charlie")

    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: False)
    second = _ingest(tmp_path, scope, "doc.txt", "alpha bravo charlie")
    assert second != first
    conn = rag_db.get_connection()
    try:
        assert retrieval.retrieve_dense(conn, scope, "alpha bravo", k = 5, model_name = MODEL)
    finally:
        conn.close()


def test_re_resolved_backend_reindexes_before_the_stale_backend_is_rebuilt(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    choice = {"backend": "sentence-transformers"}
    monkeypatch.setattr(config, "EMBED_BACKEND", "auto")
    monkeypatch.setattr(
        embeddings,
        "_resolve_auto_for_model",
        lambda model_name = None: choice["backend"],
    )
    monkeypatch.setattr(embeddings, "_forced_backends", {})
    monkeypatch.setattr(embeddings, "_backend", embeddings._SentenceTransformersBackend())
    monkeypatch.setattr(
        embeddings,
        "_backend_key",
        embeddings._backend_cache_key("auto", "sentence-transformers"),
    )
    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: False)

    scope = store.kb_scope("K4-resolved")
    first = _ingest(tmp_path, scope, "doc.txt", "alpha bravo charlie")

    choice["backend"] = "llama-server"
    second = _ingest(tmp_path, scope, "doc.txt", "alpha bravo charlie")

    assert second != first
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, second)["embedding_model"].startswith("llama-server:")
    finally:
        conn.close()


def test_ingestion_records_the_backend_that_took_over_mid_job(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: False)
    swapped = {"done": False}
    real_encode = embeddings.encode

    def encode_then_swap(texts, **kwargs):
        swapped["done"] = True
        monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: True)
        return real_encode(texts, **kwargs)

    monkeypatch.setattr(embeddings, "encode", encode_then_swap)
    scope = store.kb_scope("K5")
    document_id = _ingest(tmp_path, scope, "doc.txt", "alpha bravo charlie")
    assert swapped["done"]
    conn = rag_db.get_connection()
    try:
        stored = store.get_document(conn, document_id)["embedding_model"]
    finally:
        conn.close()
    assert stored.startswith("llama-server:")


def test_legacy_rows_keep_answering_and_are_reported(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    """Untagged legacy rows may come from either backend, so they keep answering and are counted."""
    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: False)
    scope = store.kb_scope("K6")
    document_id = _ingest(tmp_path, scope, "doc.txt", "alpha bravo charlie")
    conn = rag_db.get_connection()
    try:
        store.set_document_embedding_model(conn, document_id, MODEL)
        assert store.count_untagged_documents(conn) == 1
        assert retrieval.retrieve_dense(conn, scope, "alpha bravo", k = 5, model_name = MODEL)
        monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: True)
        assert retrieval.retrieve_dense(conn, scope, "alpha bravo", k = 5, model_name = MODEL)
    finally:
        conn.close()


def test_null_rows_are_still_assumed_current(rag_home, stub_embeddings, monkeypatch, tmp_path):
    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: False)
    scope = store.kb_scope("K7")
    document_id = _ingest(tmp_path, scope, "doc.txt", "alpha bravo charlie")
    conn = rag_db.get_connection()
    try:
        conn.execute("UPDATE documents SET embedding_model=NULL WHERE id=?", (document_id,))
        conn.commit()
        assert store.count_untagged_documents(conn) == 0
        assert retrieval.retrieve_dense(conn, scope, "alpha bravo", k = 5, model_name = MODEL)
    finally:
        conn.close()


def test_identity_distinguishes_the_backends_and_the_gguf_repo(monkeypatch):
    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: False)
    as_st = embeddings.embedding_identity(MODEL)
    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: True)
    as_llama = embeddings.embedding_identity(MODEL)
    assert as_st != as_llama
    assert config.embedding_identity_model(as_st) == MODEL
    assert config.embedding_identity_model(as_llama) == MODEL
    monkeypatch.setattr(config, "EMBED_GGUF_REPO", "LLukas22/all-MiniLM-L6-v2-GGUF")
    monkeypatch.setenv("RAG_EMBED_GGUF_REPO", "LLukas22/all-MiniLM-L6-v2-GGUF")
    assert embeddings.embedding_identity(MODEL) != as_llama


def test_llama_identity_uses_the_resolved_stored_repo(monkeypatch):
    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: True)
    monkeypatch.setattr(embeddings, "_llama_pooling", lambda *_a, **_k: None)
    monkeypatch.setattr(
        config,
        "effective_gguf_repo_for_embedding_model",
        lambda model: "publisher/off-convention-GGUF",
    )
    assert embeddings.embedding_identity(MODEL) == config.embedding_identity(
        "llama-server",
        MODEL,
        gguf_repo = "publisher/off-convention-GGUF",
    )


def test_identity_for_a_pinned_model_ignores_the_live_setting(monkeypatch):
    embeddings._reset_backend()
    reads = []

    def _live_model():
        reads.append(True)
        return "org/whatever-settings-says-now"

    monkeypatch.setattr(config, "effective_embedding_model", _live_model)
    monkeypatch.setattr(embeddings, "_resolve_auto", lambda: "sentence-transformers")

    first = embeddings.embedding_identity(MODEL)
    second = embeddings.embedding_identity(MODEL)

    assert first == second == config.embedding_identity("sentence-transformers", MODEL)
    assert reads == [], "a pinned model must not re-read the live setting"


def test_untagged_values_match_on_the_model_name_alone():
    tagged = config.embedding_identity("sentence-transformers", MODEL)
    assert config.embedding_identity_matches(None, tagged) is True
    assert config.embedding_identity_matches(MODEL, tagged) is True
    assert config.embedding_identity_matches("other/model", tagged) is False
    assert config.embedding_identity_matches(tagged, tagged) is True
    assert (
        config.embedding_identity_matches(
            config.embedding_identity("llama-server", MODEL, gguf_repo = "r"), tagged
        )
        is False
    )


def _vector(text):
    v = [float(text.lower().count(w)) for w in _VOCAB]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _put(conn, scope, document_id, texts, embedding_model):
    chunks = [
        Chunk(
            text = t,
            token_count = len(t.split()),
            page_number = None,
            source_page_index = 0,
            chunk_index = i,
            page_char_start = 0,
            page_char_end = len(t),
        )
        for i, t in enumerate(texts)
    ]
    store.create_document(
        conn,
        scope = scope,
        filename = f"{document_id}.txt",
        sha256 = document_id,
        status = "completed",
        document_id = document_id,
        embedding_model = embedding_model,
    )
    store.add_chunks(conn, scope, document_id, chunks, [_vector(t) for t in texts])


def test_a_local_model_path_survives_the_identity_round_trip():
    """A Windows path has a colon, which must not split the identity."""
    st = config.embedding_identity("sentence-transformers", WINDOWS_MODEL)
    llama = config.embedding_identity(
        "llama-server", WINDOWS_MODEL, gguf_repo = WINDOWS_MODEL + "-GGUF"
    )
    assert st != llama
    assert config.embedding_identity_model(st) == WINDOWS_MODEL
    assert config.embedding_identity_model(llama) == WINDOWS_MODEL
    assert config.embedding_identity_matches(WINDOWS_MODEL, st) is True
    assert config.embedding_identity_matches(r"C:\models\other", st) is False


def test_a_local_path_model_keeps_answering_its_legacy_rows(rag_conn):
    _put(rag_conn, "kb_w", "d1", ["alpha bravo"], WINDOWS_MODEL)
    hits = store.search_dense(
        rag_conn,
        "kb_w",
        _vector("alpha bravo"),
        5,
        embedding_model = config.embedding_identity("sentence-transformers", WINDOWS_MODEL),
    )
    assert [cid for cid, _ in hits] == ["d1:0"]


def test_stale_backend_chunks_do_not_starve_the_current_backend(rag_conn):
    stale = config.embedding_identity("llama-server", MODEL, gguf_repo = "r")
    current = config.embedding_identity("sentence-transformers", MODEL)
    for i in range(40):
        _put(rag_conn, "kb_s", f"old{i}", ["alpha"], stale)
    _put(rag_conn, "kb_s", "new", ["alpha bravo"], current)
    hits = store.search_dense(rag_conn, "kb_s", _vector("alpha"), 5, embedding_model = current)
    assert [cid for cid, _ in hits] == ["new:0"]


@pytest.mark.parametrize("cache", ["off", "exact", "ann"])
def test_stale_chunks_cannot_exhaust_the_dense_candidate_limit(rag_conn, monkeypatch, cache):
    monkeypatch.setenv("RAG_VEC_CACHE", "0" if cache == "off" else "1")
    monkeypatch.setenv("RAG_VEC_ANN", "1" if cache == "ann" else "0")
    monkeypatch.setenv("RAG_VEC_ANN_MIN_ROWS", "50")
    if cache == "ann":
        pytest.importorskip("usearch")
        monkeypatch.setattr(vec_cache, "_ANN_MAX_FETCH", 16)
    stale = config.embedding_identity("llama-server", MODEL, gguf_repo = "r")
    current = config.embedding_identity("sentence-transformers", MODEL)
    _put(rag_conn, "kb_limit", "old", ["alpha"] * (4100 if cache == "off" else 64), stale)
    _put(rag_conn, "kb_limit", "new", ["alpha bravo"], current)
    _put(rag_conn, "kb_limit", "legacy", ["alpha bravo bravo"], MODEL)
    _put(rag_conn, "kb_limit", "unknown", ["alpha bravo bravo bravo"], None)
    _put(rag_conn, "other_scope", "other", ["alpha"], current)
    query = _vector("alpha")
    if cache != "off":
        store.search_dense(rag_conn, "kb_limit", query, 3)
        assert vec_cache.drain()
        assert vec_cache._ann if cache == "ann" else vec_cache._entries
    hits = store.search_dense(rag_conn, "kb_limit", query, 3, embedding_model = current)
    assert [cid for cid, _ in hits] == ["new:0", "legacy:0", "unknown:0"]


def test_the_compatible_rescan_keeps_ann_hits_past_its_own_cap(rag_conn, monkeypatch):
    pytest.importorskip("usearch")
    monkeypatch.setenv("RAG_VEC_CACHE", "1")
    monkeypatch.setenv("RAG_VEC_ANN", "1")
    monkeypatch.setenv("RAG_VEC_ANN_MIN_ROWS", "50")
    monkeypatch.setattr(vec_cache, "_ANN_MAX_FETCH", 32)
    monkeypatch.setattr(store, "_MAX_DENSE_FETCH", 2)
    stale = config.embedding_identity("llama-server", MODEL, gguf_repo = "r")
    current = config.embedding_identity("sentence-transformers", MODEL)
    _put(rag_conn, "kb_ann", "new", ["alpha"] * 6, current)
    _put(rag_conn, "kb_ann", "old", ["alpha bravo"] * 58, stale)
    query = _vector("alpha")
    store.search_dense(rag_conn, "kb_ann", query, 8)
    assert vec_cache.drain()
    assert vec_cache._ann
    hits = store.search_dense(rag_conn, "kb_ann", query, 8, embedding_model = current)
    assert sorted(cid for cid, _ in hits) == [f"new:{i}" for i in range(6)]


def test_a_scope_the_exact_cache_covers_skips_the_compatible_rescan(rag_conn, monkeypatch):
    monkeypatch.setenv("RAG_VEC_CACHE", "1")
    monkeypatch.setenv("RAG_VEC_ANN", "0")
    stale = config.embedding_identity("llama-server", MODEL, gguf_repo = "r")
    current = config.embedding_identity("sentence-transformers", MODEL)
    _put(rag_conn, "kb_full", "old", ["alpha"] * 64, stale)
    _put(rag_conn, "kb_full", "new", ["alpha bravo"], current)
    query = _vector("alpha")
    store.search_dense(rag_conn, "kb_full", query, 5)
    assert vec_cache.drain()
    assert vec_cache._entries

    def rescan(*_args):
        raise AssertionError("the cache already returned every row")

    monkeypatch.setattr(store, "_search_compatible_dense", rescan)
    hits = store.search_dense(rag_conn, "kb_full", query, 5, embedding_model = current)
    assert [cid for cid, _ in hits] == ["new:0"]


def test_the_identity_comes_from_the_encode_not_from_the_process_after_it(rag_conn, monkeypatch):
    _put(
        rag_conn,
        "kb_r",
        "d1",
        ["alpha bravo"],
        config.embedding_identity("sentence-transformers", MODEL),
    )

    class _SwapsMidEncode:
        def encode(
            self,
            texts,
            *,
            model_name = None,
            normalize = True,
        ):
            vectors = [_vector(t) for t in texts]
            monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: True)
            return vectors

    monkeypatch.setattr(embeddings, "_backend", _SwapsMidEncode())
    monkeypatch.setattr(embeddings, "_backend_key", embeddings._current_backend_key())
    hits = retrieval.retrieve_dense(rag_conn, "kb_r", "alpha bravo", k = 5, model_name = MODEL)
    assert [h.chunk_id for h in hits] == ["d1:0"]


def test_a_swap_between_batches_re_embeds_the_document(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: False)
    monkeypatch.setattr(ingestion, "_EMBED_BATCH", 1)
    monkeypatch.setattr(config, "CHUNK_TOKENS", 3)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 0)
    passes = {"n": 0}
    real_pass = ingestion._embed_pass

    def swap_during_the_first_pass(
        texts,
        model_name,
        on_progress = None,
    ):
        passes["n"] += 1
        if passes["n"] == 1:
            calls = {"n": 0}
            real_encode = embeddings.encode_with_identity

            def swap_after_one_batch(batch, **kwargs):
                calls["n"] += 1
                out = real_encode(batch, **kwargs)
                if calls["n"] == 1:
                    monkeypatch.setattr(
                        embeddings, "active_backend_is_llama", lambda *_a, **_k: True
                    )
                return out

            monkeypatch.setattr(embeddings, "encode_with_identity", swap_after_one_batch)
        return real_pass(texts, model_name, on_progress)

    monkeypatch.setattr(ingestion, "_embed_pass", swap_during_the_first_pass)
    scope = store.kb_scope("K8")
    document_id = _ingest(tmp_path, scope, "doc.txt", "alpha bravo charlie delta echo foxtrot")
    assert passes["n"] == 2
    conn = rag_db.get_connection()
    try:
        assert store.get_document(conn, document_id)["embedding_model"].startswith("llama-server:")
    finally:
        conn.close()


def test_widening_survives_a_scope_larger_than_one_parameter_batch(rag_conn):
    stale = config.embedding_identity("llama-server", MODEL, gguf_repo = "r")
    current = config.embedding_identity("sentence-transformers", MODEL)
    _put(rag_conn, "kb_b", "old", ["alpha"] * 2000, stale)
    _put(rag_conn, "kb_b", "new", ["alpha bravo"], current)
    hits = store.search_dense(rag_conn, "kb_b", _vector("alpha"), 5, embedding_model = current)
    assert [cid for cid, _ in hits] == ["new:0"]


def test_a_saturated_scope_keeps_widening_after_another_scope_is_full(rag_conn):
    stale = config.embedding_identity("llama-server", MODEL, gguf_repo = "r")
    current = config.embedding_identity("sentence-transformers", MODEL)
    _put(rag_conn, "thread_t", "weak", ["alpha bravo charlie delta"] * 5, current)
    _put(rag_conn, "kb_p", "old", ["alpha"] * 20, stale)
    _put(rag_conn, "kb_p", "new", ["alpha bravo"], current)
    hits = store.search_dense(
        rag_conn, ["kb_p", "thread_t"], _vector("alpha"), 5, embedding_model = current
    )
    assert hits[0][0] == "new:0"


def test_the_web_ranker_labels_a_page_with_the_backend_that_encoded_it(rag_home, monkeypatch):
    from core.rag import web_rank

    monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: False)
    monkeypatch.setattr(
        embeddings, "token_counter", lambda model_name = None: lambda t: max(1, len(t.split()))
    )
    monkeypatch.setattr(embeddings, "max_tokens", lambda model_name = None: None)

    class _SwapsMidEncode:
        def encode(
            self,
            texts,
            *,
            model_name = None,
            normalize = True,
        ):
            vectors = [_vector(t) for t in texts]
            monkeypatch.setattr(embeddings, "active_backend_is_llama", lambda *_a, **_k: True)
            return vectors

    monkeypatch.setattr(embeddings, "_backend", _SwapsMidEncode())
    monkeypatch.setattr(embeddings, "_backend_key", embeddings._current_backend_key())

    labels: list[str | None] = []
    real_create = store.create_document

    def record(conn, **kwargs):
        labels.append(kwargs.get("embedding_model"))
        return real_create(conn, **kwargs)

    monkeypatch.setattr(web_rank.store, "create_document", record)
    web_rank.retrieve_web_chunks(
        [{"text": "alpha bravo charlie", "title": "page", "url": "https://a"}],
        "alpha",
        top_n = 3,
        min_score = 0.0,
        model_name = MODEL,
    )
    assert labels == [config.embedding_identity("sentence-transformers", MODEL)]


def test_resolving_the_embedder_does_not_hold_the_write_lock(
    rag_home, stub_embeddings, monkeypatch, tmp_path
):
    """Resolving the embedder can take seconds and rag.db busy_timeout is 5s."""
    import sqlite3

    from utils.paths import rag_db_path

    probes: list[tuple[bool, str]] = []
    real_identity = embeddings.embedding_identity

    def probing_identity(model_name = None):
        other = sqlite3.connect(str(rag_db_path()))
        try:
            other.execute("PRAGMA busy_timeout = 100")
            other.execute("BEGIN IMMEDIATE")
            other.rollback()
            probes.append((True, ""))
        except sqlite3.OperationalError as exc:
            probes.append((False, str(exc)))
        finally:
            other.close()
        return real_identity(model_name)

    monkeypatch.setattr(embeddings, "embedding_identity", probing_identity)
    _ingest(tmp_path, store.kb_scope("K1"), "doc.txt", "alpha bravo charlie")

    assert probes, "embedding_identity was never called"
    assert all(ok for ok, _ in probes), [err for ok, err in probes if not ok]


def test_local_embedding_usage_with_limits_off(monkeypatch):
    from core.inference import usage_cap
    from storage import api_usage_db

    entries = []
    monkeypatch.setattr(usage_cap, "enabled", lambda: False)
    monkeypatch.setattr(api_usage_db, "enqueue_api_usage", entries.append)
    monkeypatch.setattr(embeddings, "encode", lambda texts, **kwargs: [[1.0]] * len(texts))
    monkeypatch.setattr(embeddings, "embedding_identity", lambda model: model)
    texts = ["first paragraph", "second paragraph"]
    embeddings.encode_with_identity(texts, model_name = MODEL, prompt_tokens = 31)
    embeddings.encode_with_identity(texts, model_name = MODEL)
    embeddings.encode_with_identity([], model_name = MODEL)
    embeddings.encode_with_identity(texts, model_name = "connection:test/model")
    token = api_usage_db.request_is_counted.set(True)
    try:
        embeddings.encode_with_identity(texts, model_name = MODEL)
    finally:
        api_usage_db.request_is_counted.reset(token)
    estimate, _ = usage_cap._estimate_input({"prompt": texts})
    assert [(e.model, e.endpoint, e.total_tokens) for e in entries] == [
        (MODEL, "/v1/embeddings", 31),
        (MODEL, "/v1/embeddings", estimate),
    ]


def test_embeddings_route_records_its_token_count_with_limits_off(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from core.inference import usage_cap
    from routes import inference
    from storage import api_usage_db

    entries = []
    monkeypatch.setattr(usage_cap, "enabled", lambda: False)
    monkeypatch.setattr(api_usage_db, "enqueue_api_usage", entries.append)
    monkeypatch.setattr(embeddings, "encode", lambda texts, **kwargs: [[1.0]] * len(texts))
    monkeypatch.setattr(embeddings, "embedding_identity", lambda model: model)
    monkeypatch.setattr(embeddings, "max_tokens", lambda model: None)
    monkeypatch.setattr(embeddings, "token_counter", lambda model: lambda text: 31)

    async def still_here():
        return False

    request = SimpleNamespace(
        scope = {"type": "http", "path": "/v1/embeddings"},
        state = SimpleNamespace(skip_api_monitor = True),
        is_disconnected = still_here,
    )
    body = {"input": ["first paragraph", "second paragraph"]}
    asyncio.run(inference._studio_embeddings(request, body, "me", MODEL))
    assert [(e.model, e.total_tokens) for e in entries] == [(MODEL, 62)]


def test_local_image_embedding_is_recorded(monkeypatch):
    from core.inference import usage_cap
    from storage import api_usage_db

    from .test_rag_media_sources import _fake_backend

    entries = []
    monkeypatch.setattr(usage_cap, "enabled", lambda: False)
    monkeypatch.setattr(api_usage_db, "enqueue_api_usage", entries.append)
    backend, _, _ = _fake_backend(monkeypatch, mmproj = "p.gguf")
    monkeypatch.setattr(backend, "_watch_projector", lambda: None)
    monkeypatch.setattr(embeddings, "_get_backend", lambda model: backend)
    monkeypatch.setattr(embeddings, "_backend_choice", lambda *args: "llama-server")
    try:
        embeddings.encode_media_with_identity([b"a", b"b"], model_name = MODEL)
    finally:
        backend._shutdown()
    estimate, _ = usage_cap._estimate_input({"prompt": [b"a", b"b"]})
    assert [(e.model, e.endpoint, e.total_tokens) for e in entries] == [
        (MODEL, "/v1/embeddings", estimate)
    ]
