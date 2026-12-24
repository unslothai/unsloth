# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Lexical (FTS5) and dense (vec0 cosine) retrieval, fused by rank (RRF) or, for documents, by weighted
score; dense_score is kept so callers can apply a similarity floor."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import config, embeddings, reembed, store

logger = logging.getLogger(__name__)

_query_vectors: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "rag_query_vectors", default = None
)


@contextlib.contextmanager
def query_vector_memo():
    """Within the block, each (model, query) is encoded once; a nested entry shares the outer memo."""
    if _query_vectors.get() is not None:
        yield
        return
    token = _query_vectors.set({})
    try:
        yield
    finally:
        _query_vectors.reset(token)


@dataclass
class Hit:
    chunk_id: str
    score: float
    lexical_score: float | None = None
    dense_score: float | None = None


def retrieve_lexical(
    conn: sqlite3.Connection,
    scope: str | list[str],
    query: str,
    k: int | None = None,
    *,
    match_query: str | None = None,
    newest_first: bool = False,
    oldest_first: bool = False,
) -> list[Hit]:
    k = k or config.TOP_K_LEXICAL
    return [
        Hit(cid, s, lexical_score = s)
        for cid, s in store.search_lexical(
            conn,
            scope,
            query,
            k,
            match_query = match_query,
            newest_first = newest_first,
            oldest_first = oldest_first,
        )
    ]


def _query_vector(query: str, model: str):
    memo = _query_vectors.get()
    key = (model, query)
    if memo is not None and key in memo:
        return memo[key]
    # Take identity from the encode, not the process: a concurrent ST failure may have swapped it.
    vectors, identity = embeddings.encode_with_identity([query], model_name = model, normalize = True)
    if memo is not None:
        memo[key] = (vectors[0], identity)
    return vectors[0], identity


def retrieve_dense(
    conn: sqlite3.Connection,
    scope: str | list[str],
    query: str,
    k: int | None = None,
    *,
    model_name: str | None = None,
    context: Sequence[str] = (),
) -> list[Hit]:
    """``context`` leans the query vector toward earlier questions, so scores are against the blend."""
    k = k or config.TOP_K_DENSE
    effective = model_name or config.effective_embedding_model()
    vec, identity = _query_vector(query, effective)
    if context:
        vec = np.asarray(vec, dtype = np.float32)
        for earlier in context:
            other, other_identity = _query_vector(earlier, effective)
            if other_identity == identity:
                vec = vec + config.CONTEXT_WEIGHT * np.asarray(other, dtype = np.float32)
        vec = vec / (float(np.linalg.norm(vec)) or 1.0)
    _warn_once_on_untagged(conn)
    try:
        reembed.start_after_backend_change(identity)
    except Exception:  # noqa: BLE001 - re-embedding must never break retrieval
        logger.warning("could not start re-embedding after an embedder change", exc_info = True)
    return [
        Hit(cid, s, dense_score = s)
        for cid, s in store.search_dense(conn, scope, vec, k, embedding_model = identity)
    ]


_untagged_warned = False


def _warn_once_on_untagged(conn: sqlite3.Connection) -> None:
    """Warns once that untagged documents are served as current; reports rather than re-embeds unasked."""
    global _untagged_warned
    if _untagged_warned:
        return
    _untagged_warned = True
    try:
        stale = store.count_untagged_documents(conn)
    except Exception:  # noqa: BLE001 - a diagnostic must never break retrieval
        return
    if stale:
        logger.warning(
            "%d document(s) were indexed before the embedder was recorded; they are "
            "searched as if current. Re-upload them if dense results look wrong.",
            stale,
        )


def _rrf(
    rankings: list[list[Hit]],
    rrf_k: int,
    top_k: int,
    min_score: float = 0.0,
) -> list[Hit]:
    fused: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking):
            fused[hit.chunk_id] = fused.get(hit.chunk_id, 0.0) + 1.0 / (rrf_k + rank + 1)
            cur = best.get(hit.chunk_id)
            if cur is None:
                best[hit.chunk_id] = Hit(hit.chunk_id, 0.0, hit.lexical_score, hit.dense_score)
            else:
                cur.lexical_score = (
                    cur.lexical_score if cur.lexical_score is not None else hit.lexical_score
                )
                cur.dense_score = (
                    cur.dense_score if cur.dense_score is not None else hit.dense_score
                )
    out: list[Hit] = []
    for cid, s in sorted(fused.items(), key = lambda kv: kv[1], reverse = True):
        h = best[cid]
        h.score = s
        out.append(h)
    return filter_min_score(out, min_score)[:top_k]


def spread(scores: Sequence[float]) -> list[float]:
    """Each score as its place between the worst (0) and the best (1)."""
    low, high = min(scores, default = 0.0), max(scores, default = 0.0)
    return [(s - low) / (high - low) if high > low else 1.0 for s in scores]


def _spread(hits: list[Hit], key: str) -> dict[str, float]:
    return dict(zip([h.chunk_id for h in hits], spread([float(getattr(h, key)) for h in hits])))


def _weighted(
    lexical: list[Hit],
    dense: list[Hit],
    dense_weight: float,
    top_k: int,
    min_score: float = 0.0,
) -> list[Hit]:
    """Unlike RRF this keeps how far ahead a hit is, so a clear best match in one leg outranks passages that
    merely appear in both."""
    if not dense or not lexical:
        dense_weight = 1.0 if dense else 0.0
    by_meaning, by_word = _spread(dense, "dense_score"), _spread(lexical, "lexical_score")
    dense_scores = {h.chunk_id: h.dense_score for h in dense}
    lexical_scores = {h.chunk_id: h.lexical_score for h in lexical}
    out = [
        Hit(
            cid,
            dense_weight * by_meaning.get(cid, 0.0) + (1.0 - dense_weight) * by_word.get(cid, 0.0),
            lexical_scores.get(cid),
            dense_scores.get(cid),
        )
        for cid in dict.fromkeys([*dense_scores, *lexical_scores])
    ]
    out.sort(key = lambda h: h.score, reverse = True)
    return filter_min_score(out, min_score)[:top_k]


def _with_context(conn, scope, lexical: list[Hit], context: Sequence[str], k: int) -> list[Hit]:
    """The lexical leg with each earlier question's matches added at ``CONTEXT_WORD_WEIGHT``."""
    scores = {h.chunk_id: h.lexical_score or 0.0 for h in lexical}
    for earlier in context:
        for h in retrieve_lexical(
            conn, scope, earlier, k, match_query = store.content_match_query(earlier)
        ):
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + config.CONTEXT_WORD_WEIGHT * (
                h.lexical_score or 0.0
            )
    ranked = sorted(scores.items(), key = lambda kv: kv[1], reverse = True)
    return [Hit(cid, s, lexical_score = s) for cid, s in ranked]


def retrieve_documents(
    conn: sqlite3.Connection,
    scope: str | list[str],
    query: str,
    *,
    k: int | None = None,
    model_name: str | None = None,
    mode: str = "hybrid",
    min_score: float = 0.0,
    context: Sequence[str] = (),
) -> list[Hit]:
    """``retrieve_hybrid`` as uploaded documents are searched: question words ignored, legs fused by score, and
    ``context`` (earlier questions) settling which of several equal matches a follow-up means."""
    return retrieve_hybrid(
        conn,
        scope,
        query,
        k = k,
        model_name = model_name,
        mode = mode,
        lexical_query = store.content_match_query(query),
        min_score = min_score,
        dense_weight = config.DENSE_WEIGHT,
        context = context,
    )


def retrieve_hybrid(
    conn: sqlite3.Connection,
    scope: str | list[str],
    query: str,
    *,
    k: int | None = None,
    model_name: str | None = None,
    mode: str = "hybrid",
    lexical_query: str | None = None,
    lexical_k: int | None = None,
    dense_k: int | None = None,
    min_score: float = 0.0,
    dense_weight: float | None = None,
    context: Sequence[str] = (),
) -> list[Hit]:
    """lexical_query changes only the FTS5 leg; the dense leg always encodes the natural-language query.
    dense_weight fuses by weighted score instead of RRF.
    lexical_k / dense_k size the legs (default TOP_K_LEXICAL / TOP_K_DENSE): fused output never exceeds their sum."""
    k = k if k is not None else config.TOP_K_HYBRID
    k = int(k)  # tool-call / scope top_k may arrive as a float; LIMIT + slice need int
    if mode == "lexical":
        lexical = retrieve_lexical(conn, scope, query, k, match_query = lexical_query)
        return _with_context(conn, scope, lexical, context, k)[:k] if context else lexical
    if mode == "dense":
        return retrieve_dense(conn, scope, query, k, model_name = model_name, context = context)
    lexical_k = lexical_k or config.TOP_K_LEXICAL
    lexical = retrieve_lexical(conn, scope, query, lexical_k, match_query = lexical_query)
    if context:
        lexical = _with_context(conn, scope, lexical, context, lexical_k)
    try:
        dense = retrieve_dense(
            conn,
            scope,
            query,
            dense_k or config.TOP_K_DENSE,
            model_name = model_name,
            context = context,
        )
    except embeddings.EmbeddingModelDownloadRequiredError as exc:
        logger.info("hybrid search is keyword-only until the embedder is ready: %s", exc)
        dense = []
    if dense_weight is not None:
        return _weighted(lexical, dense, dense_weight, k, min_score)
    return _rrf([lexical, dense], config.RRF_K, k, min_score)


def filter_min_score(hits: list[Hit], min_score: float) -> list[Hit]:
    """Cosine floor; gates only hits with a dense_score (lexical-only pass)."""
    if min_score <= 0:
        return hits
    return [h for h in hits if h.dense_score is None or h.dense_score >= min_score]
