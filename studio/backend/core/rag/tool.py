# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""search_knowledge_base LLM tool: KB scope wins, else project and thread scopes combine."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Callable, Optional
from xml.sax.saxutils import quoteattr

from storage import rag_db

from . import config, embeddings, retrieval, store
from .document_query import requested_document_set_size
from .sheet_rows import with_column_names
from .store import (
    all_chunks_for_scope,
    conversation_archive_scope,
    kb_scope,
    opening_chunks,
    project_scope,
    scope_token_estimate,
    thread_scope,
)

SEARCH_KNOWLEDGE_BASE_TOOL = {
    "type": "function",
    "function": {
        "name": "search_knowledge_base",
        "description": (
            "Search the user's uploaded documents and knowledge bases for relevant passages."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language search query.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Max chunks to return.",
                },
            },
            "required": ["query"],
        },
    },
}


def _kb_scopes(kb_id: str | Sequence[str] | None) -> list[str]:
    ids = [kb_id] if isinstance(kb_id, str) else (kb_id or [])
    return [kb_scope(i) for i in ids if i]


def _thread_scopes(thread_id: str | Sequence[str] | None) -> list[str]:
    ids = [thread_id] if isinstance(thread_id, str) else (thread_id or [])
    return [thread_scope(i) for i in ids]


def _resolve_scope(
    scope_kb_id: str | Sequence[str] | None,
    scope_thread_id: str | Sequence[str] | None,
    scope_project_id: str | None = None,
    scope_conversation_id: str | None = None,
) -> str | list[str] | None:
    """A KB pick replaces thread scope but keeps project (issue 9485); the archive is exclusive."""
    if scope_conversation_id:
        return conversation_archive_scope(scope_conversation_id)
    scopes = _kb_scopes(scope_kb_id)
    if scope_project_id:
        scopes.append(project_scope(scope_project_id))
    if not scope_kb_id:
        scopes.extend(_thread_scopes(scope_thread_id))
    if not scopes:
        return None
    return scopes[0] if len(scopes) == 1 else scopes


# Tags only: "size < chunk" and "<chunk-list>" stay as they are.
_BLOCKS = "(?:chunk|recalled_conversation|carried_forward)"
_QUOTE_TAG = re.compile(
    rf"<(?=\s*/\s*{_BLOCKS}(?![\w:-])|{_BLOCKS}(?:\s*/?>|\s+[\w:-]+\s*=))", re.IGNORECASE
)


def _quoted(text) -> str:
    """Defuses block tags so quoted text cannot end its own quote."""
    return _QUOTE_TAG.sub("‹", text or "")


def _format(rows, hits) -> tuple[str, list[dict]]:
    if not hits:
        return "No matching chunks were found in the knowledge base.", []
    blocks: list[str] = []
    sources: list[dict] = []
    for i, h in enumerate(hits, 1):
        r = rows.get(h.chunk_id)
        filename = (r["filename"] if r else None) or "unknown"
        page = r["page_number"] if r else None
        text = r["text"] if r else ""
        src = quoteattr(filename)
        page_attr = f" page={quoteattr(str(page))}" if page else ""
        blocks.append(f'<chunk id="{i}" source={src}{page_attr}>\n{_quoted(text)}\n</chunk>')
        sources.append(
            {
                "citationId": i,
                "chunkId": h.chunk_id,
                "documentId": r["document_id"] if r else None,
                "filename": filename,
                "page": page,
                "sourcePage": _row_value(r, "source_page_index") if r else None,
                "start": _row_value(r, "page_char_start") if r else None,
                "end": _row_value(r, "page_char_end") if r else None,
                "text": text,
                "score": round(float(h.score), 4) if h.score is not None else None,
            }
        )
    return "\n\n".join(blocks), sources


CONVERSATION_RECALL_HEADER = (
    "These are earlier turns of THIS conversation, quoted verbatim and listed oldest "
    "first. The turn number is each one's position in the conversation; they are not "
    "consecutive. Where two turns state different things about the same subject, the one "
    "with the HIGHER turn number was said later and supersedes the earlier one."
)


def format_conversation_recall(
    rows,
    hits,
    *,
    trim_overlap = False,
    changed_by: Optional[dict] = None,
) -> tuple[str, list[dict]]:
    if not hits:
        return "No matching turns were found in this conversation.", []
    sources: list[dict] = []
    for i, h in enumerate(hits, 1):
        r = rows.get(h.chunk_id)
        filename = (r["filename"] if r else None) or "unknown"
        text = r["text"] if r else ""
        ordinal = _row_value(r, "archive_ordinal")
        sources.append(
            {
                "citationId": i,
                "chunkId": h.chunk_id,
                "documentId": r["document_id"] if r else None,
                "filename": filename,
                "page": None,
                "text": text,
                "turn": int(ordinal) + 1 if ordinal is not None else None,
                # createdAt breaks _conversation_order ties: pre-ordinal turns are None; ordinals aren't UNIQUE.
                "chunkIndex": _row_value(r, "chunk_index"),
                "createdAt": _row_value(r, "created_at"),
                # Insertion order is the final tie-breaker: coarse clocks give equal timestamps.
                "documentRowid": _row_value(r, "document_rowid"),
                "score": round(float(h.score), 4) if h.score is not None else None,
            }
        )
    text = render_conversation_sources(
        sources, rows = rows if trim_overlap else None, changed_by = changed_by
    )
    return text, sources


def _conversation_overlap(previous, current) -> int:
    """Only remove shared archive offsets. The user may have repeated the same words."""
    if previous is None or current is None:
        return 0
    page = _row_value(previous, "source_page_index")
    index = _row_value(previous, "chunk_index")
    start = _row_value(previous, "page_char_start")
    end = _row_value(previous, "page_char_end")
    next_start = _row_value(current, "page_char_start")
    next_end = _row_value(current, "page_char_end")
    if (
        not previous["document_id"]
        or previous["document_id"] != current["document_id"]
        or not isinstance(page, int)
        or page < 0
        or page != _row_value(current, "source_page_index")
        or not all(isinstance(i, int) for i in (index, start, end, next_start, next_end))
        or index < 0
        or _row_value(current, "chunk_index") != index + 1
        or not 0 <= start < next_start < end < next_end
        or end - start != len(previous["text"])
        or next_end - next_start != len(current["text"])
    ):
        return 0
    overlap = end - next_start
    text = current["text"]
    if not (text[overlap].isspace() or text[overlap - 1].isspace()):
        return 0
    return overlap if previous["text"].endswith(text[:overlap]) else 0


def _may_change(turn, later: list) -> str:
    if turn is None or not later:
        return ""
    if len(later) == 1:
        return f"\nTurn {later[0]} was said later and may change turn {turn}."
    named = f"{', '.join(map(str, later[:-1]))} and {later[-1]}"
    return f"\nTurns {named} were said later and may change turn {turn}."


def render_conversation_sources(
    sources: list[dict],
    *,
    rows = None,
    changed_by: Optional[dict] = None,
) -> str:
    """Trim only the model's copy after final selection. Citations retain the complete chunks.

    ``changed_by`` names the later passages that may change one: a correction seldom names its subject."""
    turns = {s.get("chunkId"): s.get("turn") for s in sources}
    blocks: list[str] = []
    previous = None
    for i, s in enumerate(sources, 1):
        s["citationId"] = i
        turn = s.get("turn")
        text = s.get("text") or ""
        if rows:
            current = rows.get(s["chunkId"])
            text = text[_conversation_overlap(previous, current) :]
            previous = current
        turn_attr = f" turn={quoteattr(str(turn))}" if turn is not None else ""
        later = {turns.get(chunk_id) for chunk_id in (changed_by or {}).get(s.get("chunkId"), ())}
        blocks.append(
            f'<chunk id="{i}" source={quoteattr(s.get("filename") or "unknown")}'
            f'{turn_attr}>\n{_quoted(text)}\n</chunk>{_may_change(turn, sorted(later - {None, turn}))}'
        )
    body = "\n\n".join(blocks)
    return f"{CONVERSATION_RECALL_HEADER}\n\n{body}" if len(sources) >= 2 else body


def _row_value(row, key: str):
    if row is None:
        return None
    try:
        return row[key]
    except (IndexError, KeyError):
        return None


def render_sources(sources: list[dict]) -> str:
    """Renumbers citationId by position so separately built source lists share one numbering."""
    blocks: list[str] = []
    for i, s in enumerate(sources, 1):
        s["citationId"] = i
        src = quoteattr(s.get("filename") or "unknown")
        page = s.get("page")
        page_attr = f" page={quoteattr(str(page))}" if page else ""
        blocks.append(
            f'<chunk id="{i}" source={src}{page_attr}>\n{_quoted(s.get("text"))}\n</chunk>'
        )
    return "\n\n".join(blocks)


_LINE_END = re.compile(r"[^\S\n]*\n")


def _indexed_texts(chunk_ids: list[str]) -> dict[str, str]:
    if not chunk_ids:
        return {}
    try:
        conn = rag_db.get_connection()
        try:
            return {i: row["text"] for i, row in store.chunks_by_id(conn, chunk_ids).items()}
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 - without them the passages are sent as they are
        return {}


def render_autoinject_passages(text: str, sources: list[dict]) -> str:
    """Remove shared lines in page order, preserving retrieval order and full citations."""
    pages: dict[tuple[str, int], list[int]] = {}
    for i, source in enumerate(sources):
        document, page = source.get("documentId"), source.get("sourcePage")
        start, end = source.get("start"), source.get("end")
        # Openings lack offsets.
        if (
            isinstance(document, str)
            and document
            and all(type(n) is int for n in (page, start, end))
            and page >= 0
            and 0 <= start < end
            and isinstance(source.get("text"), str)
        ):
            pages.setdefault((document, page), []).append(i)

    groups = [indices for indices in pages.values() if len(indices) > 1]
    raw = {i: sources[i]["text"] for indices in groups for i in indices}
    length = {i: sources[i]["end"] - sources[i]["start"] for i in raw}
    # Column names added to table rows change a passage, not its offsets.
    changed = {i: sources[i].get("chunkId") for i in raw if len(raw[i]) != length[i]}
    indexed = _indexed_texts([chunk_id for chunk_id in changed.values() if chunk_id])
    raw.update((i, indexed.get(chunk_id, "")) for i, chunk_id in changed.items())

    trimmed = {}
    for indices in groups:
        indices = sorted(
            (i for i in indices if len(raw[i]) == length[i]), key = lambda i: sources[i]["start"]
        )
        for i, j in zip(indices, indices[1:]):
            previous, current = sources[i], sources[j]
            if not previous["start"] < current["start"] < previous["end"] < current["end"]:
                continue
            overlap = previous["end"] - current["start"]
            body, lines = raw[j], current["text"].split("\n")
            line_end = _LINE_END.match(body, overlap)
            heading = len(lines) - body.count("\n") - 1
            if not line_end or heading < 0 or not raw[i].endswith("\n" + body[:overlap]):
                continue
            rest = heading + body.count("\n", 0, line_end.end())
            if previous["text"].endswith("\n" + "\n".join(lines[heading:rest]).rstrip()):
                kept = "\n".join(lines[rest:]).lstrip("\r\n")
                trimmed[j] = "\n".join([*lines[:heading], kept])
    if not trimmed:
        return text
    model_sources = [dict(source) for source in sources]
    for i, body in trimmed.items():
        model_sources[i]["text"] = body
    return render_sources(model_sources)


def _row_token_count(row) -> int:
    """Estimate when the count is missing or zero, so a malformed chunk cannot bypass the budget."""
    tc = row["token_count"]
    if tc:
        return int(tc)
    return max(1, len(row["text"] or "") // 4)


def _whole_document_token_count(row) -> int:
    token_count = _row_value(row, "whole_document_token_count")
    return max(0, int(token_count)) if token_count is not None else _row_token_count(row)


# Rankings are prefix-stable, so without a named file the pool's first k are the plain top k.
def _candidate_pool(mode: str, k: int) -> int:
    if mode == "hybrid":
        return max(k, config.TOP_K_LEXICAL + config.TOP_K_DENSE)
    if mode == "dense":
        return max(k, config.TOP_K_DENSE)
    return k


def _prioritize_named_documents(
    conn,
    scope,
    query,
    hits,
    limit,
    pool = (),
    covered = (),
):
    if limit <= 0:
        return hits
    folded = query.casefold()
    mentions = []
    for current_scope in [scope] if isinstance(scope, str) else scope:
        for document in store.list_documents(conn, current_scope):
            path = (document["filename"] or "").casefold()
            for filename in {path, path.rsplit("/", 1)[-1]}:
                if not filename or filename not in folded:
                    continue
                pattern = r"(?<![\w.-])" + re.escape(filename) + r"(?![\w-]|\.\w)"
                for mention in re.finditer(pattern, folded):
                    mentions.append((mention.start(), mention.end(), document))
    if not mentions:
        return hits[:limit]
    # Below-floor pool hits still beat a lexical guess or cover chunk for a named file.
    admitted = {hit.chunk_id for hit in hits}
    candidates = [*hits, *(hit for hit in pool if hit.chunk_id not in admitted)]
    rows = store_rows(conn, candidates)
    ranks = {}
    for rank, hit in enumerate(candidates):
        ranks.setdefault(_row_value(rows.get(hit.chunk_id), "document_id"), rank)
    # A name inside a longer mentioned name was not named itself.
    mentions.sort(
        key = lambda mention: (
            mention[0],
            mention[0] - mention[1],
            mention[2]["id"] not in covered,
            ranks.get(mention[2]["id"], len(candidates)),
        )
    )
    matches, copies, named, span = [], [], set(), (-1, -1)
    for start, end, document in mentions:
        if start < span[1] and (start, end) != span:
            continue
        if document["id"] not in named:
            named.add(document["id"])
            # Same-named files in other scopes wait until every distinct mention has a slot.
            (copies if (start, end) == span else matches).append(document)
        span = (start, end)
    # A copy would evict a project source the comparison reserved.
    if not covered:
        matches += copies
    preferred = []
    for document in matches:
        # Unindexed files keep their span above, so shorter names inside theirs stay unnamed.
        if document["status"] != "completed" or not document["num_chunks"]:
            continue
        document_id = document["id"]
        chosen = next(
            (
                hit
                for hit in candidates
                if _row_value(rows.get(hit.chunk_id), "document_id") == document_id
            ),
            None,
        )
        if chosen is None:
            ranked = store.search_lexical(
                conn,
                document["scope"],
                re.sub(
                    rf"(?:{re.escape(document['filename'])}|"
                    rf"{re.escape(document['filename'].rsplit('/', 1)[-1])})",
                    " ",
                    query,
                    flags = re.IGNORECASE,
                ),
                1,
                document_id = document_id,
            )
            if ranked:
                chunk_id, score = ranked[0]
            else:
                opening = opening_chunks(conn, document["scope"], 1, document_id, max_chunks = 1)
                if not opening:
                    continue
                chunk_id, score = opening[0]["id"], 0.0
            if not store.chunks_by_id(conn, [chunk_id]):
                continue
            chosen = retrieval.Hit(chunk_id, score)
        preferred.append(chosen)
        if len(preferred) == limit:
            break
    seen = {hit.chunk_id for hit in preferred}
    return (preferred + [hit for hit in hits if hit.chunk_id not in seen])[:limit]


def _documents_for_overview(conn, query, kb_id, project_id, limit):
    if limit < 2:
        return []
    picks = [project_scope(project_id)] if project_id else []
    for scopes, project in ((picks, True), (_kb_scopes(kb_id), False)):
        if not scopes:
            continue
        requested_size = requested_document_set_size(query, project = project)
        if requested_size is None:
            continue
        documents = [
            document
            for scope in scopes
            for document in store.list_documents(conn, scope)
            if document["status"] == "completed" and document["num_chunks"]
        ]
        if 1 < len(documents) <= limit and requested_size in (0, len(documents)):
            return documents
    return []


def _cover_documents(conn, documents, candidates, ranked, limit):
    missing = {document["id"]: document for document in documents}
    rows = store_rows(conn, candidates)
    selected = []
    for hit in candidates:
        row = rows.get(hit.chunk_id)
        if row is not None and missing.pop(row["document_id"], None) is not None:
            selected.append(hit)
    for document in missing.values():
        opening = opening_chunks(conn, document["scope"], 1, document["id"], max_chunks = 1)
        if opening and store.chunks_by_id(conn, [opening[0]["id"]]):
            selected.append(retrieval.Hit(opening[0]["id"], 0.0))
    selected_ids = {hit.chunk_id for hit in selected}
    return (selected + [hit for hit in ranked if hit.chunk_id not in selected_ids])[:limit]


_RERANKED_PASSAGES = 20
_RERANK_CONTEXT_WEIGHT = 0.3


def _reranked(
    conn,
    query,
    hits: list,
    context: Sequence[str] = (),
) -> list:
    from . import reranker  # needs numpy, which may be missing

    if len(hits) < 2 or not reranker.enabled():
        return hits
    head, tail = hits[:_RERANKED_PASSAGES], hits[_RERANKED_PASSAGES:]
    rows = store_rows(conn, head)
    texts = [_row_value(rows.get(h.chunk_id), "text") or "" for h in head]
    # Scored both ways: alone a follow-up lacks its subject, after earlier questions a new subject loses to theirs.
    asked = [query, "\n".join([*reversed(context), query])] if context else [query]
    passes = []
    for question in asked:
        scored = reranker.rerank(question, texts, share = 1 / len(asked))
        if scored is None:  # a second pass would wait out the time limit again
            return hits
        passes.append(scored)
    scores = [
        sum(weight * s for weight, s in zip((1.0, _RERANK_CONTEXT_WEIGHT), each))
        for each in zip(*map(retrieval.spread, passes))
    ]
    order = sorted(range(len(head)), key = lambda i: scores[i], reverse = True)
    return [head[i] for i in order] + tail


def search_knowledge_base_with_sources(
    *,
    query: str,
    scope_kb_id: str | Sequence[str] | None = None,
    scope_thread_id: str | Sequence[str] | None = None,
    scope_project_id: str | None = None,
    scope_conversation_id: str | None = None,
    top_k: int | None = None,
    min_score: float = 0.0,
    model_name: str | None = None,
    mode: str = "hybrid",
) -> tuple[str, list[dict]]:
    if not query or not query.strip():
        return "Error: query is empty.", []
    scope = _resolve_scope(scope_kb_id, scope_thread_id, scope_project_id, scope_conversation_id)
    if scope is None:
        return "No documents are attached to this chat.", []

    limit = int(top_k or config.TOP_K_HYBRID)
    pool = limit if scope_conversation_id else _candidate_pool(mode, limit)
    conn = rag_db.get_connection()
    try:
        documents = (
            []
            if scope_conversation_id
            else _documents_for_overview(conn, query, scope_kb_id, scope_project_id, limit)
        )
        if documents:
            pool = max(pool, config.TOP_K_LEXICAL + config.TOP_K_DENSE)
        search = (
            retrieval.retrieve_hybrid if scope_conversation_id else retrieval.retrieve_documents
        )
        hits = search(
            conn,
            scope,
            query,
            k = pool,
            model_name = model_name,
            mode = mode,
            min_score = min_score,
        )
        if not scope_conversation_id:
            hits = _reranked(conn, query, hits)
        ranked = retrieval.filter_min_score(hits, min_score)
        hits = _cover_documents(conn, documents, hits, ranked, limit) if documents else ranked
        if not scope_conversation_id:
            hits = _prioritize_named_documents(
                conn, scope, query, hits, limit, ranked, {d["id"] for d in documents}
            )
        rows = with_column_names(conn, store_rows(conn, hits), query)
    finally:
        conn.close()
    return _format(rows, hits)


def store_rows(conn, hits):
    return store.chunks_by_id(conn, [h.chunk_id for h in hits])


def _clears_floor(conn, scope, query, hits, floor, model_name, context) -> bool:
    scores = [h.dense_score for h in hits if h.dense_score is not None]
    if hits and (context or not scores):
        # Scores against a blended query, or none at all in keyword mode, need the plain question's own.
        try:
            probe = retrieval.retrieve_dense(conn, scope, query, 1, model_name = model_name)
        except embeddings.EmbeddingModelDownloadRequiredError:
            return False  # the caller's search without a floor can still use the keyword hits
        scores = [h.dense_score for h in probe if h.dense_score is not None]
    return bool(scores) and max(scores) >= floor


def search_for_autoinject(
    *,
    query: str,
    scope_kb_id: str | Sequence[str] | None = None,
    scope_thread_id: str | Sequence[str] | None = None,
    scope_project_id: str | None = None,
    top_k: int | None = None,
    min_dense_score: float | None = 0.70,
    model_name: str | None = None,
    mode: str = "hybrid",
    name_thread_documents: bool = True,
    context: Sequence[str] = (),
    column_names: bool = True,
) -> tuple[str, list[dict]] | None:
    """None, meaning inject nothing, unless a hit clears min_dense_score. The floor must not filter hits: that
    dropped parts of an answer."""
    if not query or not query.strip():
        return None
    scope = _resolve_scope(scope_kb_id, scope_thread_id, scope_project_id)
    if scope is None:
        return None
    k = int(top_k or config.TOP_K_HYBRID)
    conn = rag_db.get_connection()
    try:
        documents = _documents_for_overview(conn, query, scope_kb_id, scope_project_id, k)
        pool = _candidate_pool(mode, k)
        hits = retrieval.retrieve_documents(
            conn,
            scope,
            query,
            k = max(pool, config.TOP_K_LEXICAL + config.TOP_K_DENSE) if documents else pool,
            model_name = model_name,
            mode = mode,
            context = context,
        )
        admitted = []
        if min_dense_score is None or _clears_floor(
            conn, scope, query, hits, min_dense_score, model_name, context
        ):
            admitted = hits = _reranked(conn, query, hits, context)
        if documents:
            admitted = _cover_documents(conn, documents, hits, admitted[:k], k)
        strong = admitted[:k]
        if strong or min_dense_score is None:
            # Below the floor, callers' unfloored fallback searches reserve the named file themselves.
            named_scopes = [scope] if isinstance(scope, str) else scope
            if not name_thread_documents and scope_thread_id:
                threads = _thread_scopes(scope_thread_id)
                named_scopes = [s for s in named_scopes if s not in threads]
            strong = _prioritize_named_documents(
                conn, named_scopes, query, admitted, k, hits, {d["id"] for d in documents}
            )
        if not strong:
            return None
        rows = store_rows(conn, strong)
        if column_names:
            rows = with_column_names(conn, rows, query)
    finally:
        conn.close()
    text, sources = _format(rows, strong)
    return (text, sources) if sources else None


def explain_search(
    *,
    query: str,
    top_k: int,
    used_k: int,
    min_dense_score: float,
    scope_kb_id: str | None = None,
    scope_project_id: str | None = None,
    mode: str = "hybrid",
) -> dict:
    from core.inference.instruction_pin import is_thin_query

    scope = _resolve_scope(scope_kb_id, None, scope_project_id)
    if scope is None or not query.strip():
        return {"results": [], "bestMatch": None, "clearsCutoff": False}

    def used(floor):
        found = search_for_autoinject(
            query = query,
            scope_kb_id = scope_kb_id,
            scope_project_id = scope_project_id,
            top_k = used_k,
            min_dense_score = floor,
            mode = mode,
        )
        return [source["chunkId"] for source in found[1]] if found else []

    with retrieval.query_vector_memo():
        chosen = used(min_dense_score)
        clears = bool(chosen)
        if not chosen and scope_kb_id and not is_thin_query(query):
            chosen = used(None)
        conn = rag_db.get_connection()
        try:
            found = retrieval.retrieve_documents(
                conn, scope, query, k = _candidate_pool(mode, top_k), mode = mode
            )
            hits = {h.chunk_id: h for h in _reranked(conn, query, found)}
            ids = list(dict.fromkeys([*chosen, *hits]))[: max(top_k, len(chosen))]
            rows = store.chunks_by_id(conn, ids)
        finally:
            conn.close()
    results = [
        {
            "chunkId": chunk_id,
            "documentId": rows[chunk_id]["document_id"],
            "filename": rows[chunk_id]["filename"],
            "page": rows[chunk_id]["page_number"],
            "text": rows[chunk_id]["text"],
            "meaning": hits[chunk_id].dense_score if chunk_id in hits else None,
            "keywords": chunk_id in hits and bool(hits[chunk_id].lexical_score),
            "used": chunk_id in chosen,
        }
        for chunk_id in ids
        if chunk_id in rows
    ]
    meanings = [h.dense_score for h in hits.values() if h.dense_score is not None]
    return {"results": results, "bestMatch": max(meanings, default = None), "clearsCutoff": clears}


def _drop_chunk_overlap(text: str, start: int | None, prev_end: int | None) -> str:
    if not isinstance(start, int) or not isinstance(prev_end, int) or start >= prev_end:
        return text
    return text[min(prev_end - start, len(text)) :].lstrip("\r\n")


def _sources_in_order(rows) -> list[dict]:
    sources: list[dict] = []
    prev_page, prev_end = None, None
    for i, r in enumerate(rows, 1):
        page = (r["document_id"], r["source_page_index"])
        text = r["text"] or ""
        trimmed = (
            _drop_chunk_overlap(text, r["page_char_start"], prev_end) if page == prev_page else text
        )
        sources.append(
            {
                "citationId": i,
                "chunkId": r["id"],
                "documentId": r["document_id"],
                "filename": r["filename"] or "unknown",
                "page": r["page_number"],
                "text": trimmed,
                "score": None,
            }
        )
        prev_page, prev_end = page, r["page_char_end"]
    return sources


def document_opening(*, scope_thread_id: str | Sequence[str], document_id: str) -> list[dict]:
    conn = rag_db.get_connection()
    try:
        rows = []
        for scope in _thread_scopes(scope_thread_id):
            rows = rows or opening_chunks(conn, scope, config.CHUNK_TOKENS, document_id)
    finally:
        conn.close()
    return _sources_in_order(rows)


def whole_document_context(
    *,
    scope_thread_id: str | Sequence[str] | None = None,
    max_tokens: int,
    count_tokens: Callable[[str], float] | None = None,
) -> tuple[str, list[dict]] | None:
    """Renders thread attachments only (KB and project stay search-only); None if there are none or over max_tokens."""
    if not scope_thread_id:
        return None
    # A non-positive budget disables whole-document injection, not the limit.
    if max_tokens <= 0:
        return None
    scope = _thread_scopes(scope_thread_id)
    conn = rag_db.get_connection()
    try:
        # Stored counts are the embedder's and may run high, so a real count gets the last word.
        limit = max_tokens if count_tokens is None else 2 * max_tokens
        if scope_token_estimate(conn, scope) > limit:
            return None
        rows = all_chunks_for_scope(conn, scope)
    finally:
        conn.close()
    if not rows:
        return None
    if count_tokens is None and sum(_whole_document_token_count(r) for r in rows) > max_tokens:
        return None

    sources = _sources_in_order(rows)
    rendered = render_sources(sources)
    cost = max(1, len(rendered) // 4) if count_tokens is None else count_tokens(rendered)
    if cost > max_tokens:
        return None
    return rendered, sources


def search_knowledge_base(
    *,
    query: str,
    scope_kb_id: str | Sequence[str] | None = None,
    scope_thread_id: str | Sequence[str] | None = None,
    scope_project_id: str | None = None,
    top_k: int | None = None,
    min_score: float = 0.0,
    model_name: str | None = None,
) -> str:
    text, _sources = search_knowledge_base_with_sources(
        query = query,
        scope_kb_id = scope_kb_id,
        scope_thread_id = scope_thread_id,
        scope_project_id = scope_project_id,
        top_k = top_k,
        min_score = min_score,
        model_name = model_name,
    )
    return text
