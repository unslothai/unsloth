# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unified SQLite store (chunks, FTS5, sqlite-vec); caller-opened conn; add_chunks appends
incrementally; scope kb_<id>/thread_<id> is the vec0 partition key."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import struct
import sys
import threading
import unicodedata
import uuid
from collections import OrderedDict
from datetime import datetime, timezone

from loggers import get_logger
from storage import rag_db

from . import config, vec_cache

logger = get_logger(__name__)


def kb_scope(kb_id: str) -> str:
    return f"kb_{kb_id}"


def thread_scope(thread_id: str) -> str:
    return f"thread_{thread_id}"


def project_scope(project_id: str) -> str:
    return f"project_{project_id}"


CONVERSATION_ARCHIVE_PREFIX = "convarchive_"


def conversation_archive_scope(thread_id: str) -> str:
    """Not thread_scope: under THREAD_WHOLE_DOC it renders whole into every request, re-injecting turns."""
    return f"{CONVERSATION_ARCHIVE_PREFIX}{thread_id}"


def _scopes(scope) -> list[str]:
    """Search helpers accept one scope or several (e.g. project + thread)."""
    return [scope] if isinstance(scope, str) else list(scope)


def _f32(vector) -> bytes:
    """Pack a vector into float32 bytes for vec0."""
    np = sys.modules.get("numpy")
    if (
        np is not None
        and type(vector) is np.ndarray
        and vector.ndim == 1
        and vector.dtype == np.float32
        and vector.dtype.isnative
        and not np.isnan(vector).any()
    ):
        # float32 -> float -> 'f' is exact, so the buffer is the packed bytes; NaN keeps the struct path.
        return vector.tobytes()
    return struct.pack(f"{len(vector)}f", *(float(x) for x in vector))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Combining marks stay inside the word; FTS5 reads the quoted word as its fragments in order. Unspaced scripts
# (Thai, Lao, Myanmar, Khmer, Tai, Javanese, Balinese) and kana voicing marks stay split: CJK becomes bigrams.
_UNSPACED_OR_SELECTOR = re.compile(
    "[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u1980-\u19df\u1a00-\u1aaf\u1b00-\u1b7f\ua980-\ua9ff"
    "\uaa60-\uaadf\ufe00-\ufe0f]"
)

_CJK_RUN = re.compile(f"([{rag_db.CJK}]+)")


def _class(chars) -> str:
    # Ranges, not ~2000 literals: sre scans a literal list per non-word character.
    runs = []
    for c in sorted(map(ord, chars)):
        if runs and runs[-1][1] == c - 1:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    return "".join(re.escape(chr(a)) + ("-" + re.escape(chr(b)) if b > a else "") for a, b in runs)


_MARKS = [
    c
    for c in map(chr, range(0x20000))
    if unicodedata.category(c) in ("Mn", "Mc")
    and not _UNSPACED_OR_SELECTOR.match(c)
    and not _CJK_RUN.match(c)
]
_TOKEN = re.compile(f"\\w[\\w{_class(_MARKS)}]*", re.UNICODE)
_NON_LATIN_MARK = re.compile("[%s]" % _class(c for c in _MARKS if not "\u0300" <= c <= "\u036f"))
# NFC leaves these decomposed (e.g. nukta letters), so an index may hold either spelling.
_EXCLUDED = {
    unicodedata.normalize("NFD", c): c
    for c in map(chr, range(0x20000))
    if len(unicodedata.normalize("NFC", c)) > 1
}
_EXCLUDED_RE = re.compile("|".join(sorted(map(re.escape, _EXCLUDED), key = len, reverse = True)))
_FRAGMENT = re.compile(r"[^\W_]+")
# Quotes mark a word being named rather than used; non-greedy and single-line so an unclosed quote spans nothing.
_QUOTED = re.compile(r"\"([^\"\n]+)\"|\u201c([^\u201d\n]+)\u201d|'([^'\n]+)'|`([^`\n]+)`")


def _spellings(word: str) -> list[str]:
    if word.isascii():
        return [word]
    nfd = unicodedata.normalize("NFD", word)
    if not _NON_LATIN_MARK.search(nfd):
        return [word]
    composed = _EXCLUDED_RE.sub(lambda m: _EXCLUDED[m.group()], nfd)
    # unicode61 splits at marks, so spellings with one fragment sequence are one phrase; a repeat doubles its bm25.
    # Its Unicode 6.1 tables keep newer astral marks inside tokens, so those words keep every spelling.
    by_fragments = {}
    for s in (word, unicodedata.normalize("NFC", word), nfd, composed):
        by_fragments.setdefault(tuple(_FRAGMENT.findall(s)) if max(s) <= "\uffff" else s, s)
    return list(by_fragments.values())


def _terms(token: str) -> list[str]:
    terms = []
    for i, part in enumerate(_CJK_RUN.split(token)):
        if i % 2:
            terms.extend(" ".join(part[j : j + 2]) for j in range(max(1, len(part) - 1)))
        elif part:
            terms.extend(_spellings(part))
    return terms


def _or_terms(tokens) -> str:
    # Dedupe CJK phrases only: a repeated plain word keeps its bm25 weight.
    seen = set()
    return " OR ".join(
        f'"{t}"'
        for token in tokens
        for t in _terms(token)
        if " " not in t or not (t in seen or seen.add(t))
    )


def _match_query(query: str) -> str:
    """User text -> safe FTS5 OR-of-quoted-terms query; quoting defuses FTS5
    operators. "" (no tokens) means no lexical results."""
    return _or_terms(_TOKEN.findall(query.lower()))


# Fixed list for reproducibility; 'no'/'not' deliberately excluded (they carry meaning).
_ARCHIVE_STOPWORDS = frozenset(
    """
a about all am an and any are as at be been being but by can could did do does doing
for from get give had has have how i if in into is it its just let me my now of
on or please should so tell that the their them then there these they this those to us
was we were what when where which who why will with would you your
""".split()
)

# A digit alone marks an identifier, since a purely numeric subject has no other shape.
_HAS_DIGIT = re.compile(r"\d", re.UNICODE)
_HAS_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)


def _is_identifier(token: str, raw_tokens: frozenset[str]) -> bool:
    """Capitals need contrast: in an all-caps line every word passes, so raw_tokens is passed empty."""
    if "_" in token:
        return True
    if _HAS_DIGIT.search(token):
        # A bare number needs LENGTH to be a name, else "answer in 2 sentences" filters the archive on "2".
        return bool(_HAS_LETTER.search(token)) or len(token) >= 3
    return len(token) >= 3 and token.upper() != token and token.upper() in raw_tokens


def conversation_match_queries(query: str) -> list[str]:
    """Identifier tokens are required first (ORed), then content words, as BM25 rewards incidental words."""
    tokens = list(dict.fromkeys(_TOKEN.findall(query.lower())))
    if not tokens:
        return []
    # All-caps queries disable the capitals rule: every word would pass it.
    raw_tokens = frozenset() if query == query.upper() else frozenset(_TOKEN.findall(query))
    identifiers = [t for t in tokens if _is_identifier(t, raw_tokens)]
    # Quoted words are the subject even if stopwords; quoted tokens stay out of identifiers.
    quoted = frozenset(
        token
        for match in _QUOTED.findall(query.lower())
        for token in _TOKEN.findall("".join(match))
    )
    content = [t for t in tokens if t not in _ARCHIVE_STOPWORDS or t in quoted] or tokens
    permissive = _or_terms(content)
    if not identifiers:
        return [permissive]
    focused = " OR ".join(
        '"' + " ".join(rag_db.fts_text(s).split()) + '"' for t in identifiers for s in _spellings(t)
    )
    return [focused] if focused == permissive else [focused, permissive]


def lexical_matching_ids(conn: sqlite3.Connection, chunk_ids, expression: str) -> set:
    """Membership, not ranking: asks the index which candidates match, so top-k cannot truncate ties."""
    ids = list(dict.fromkeys(chunk_ids))
    if not ids or not expression:
        return set()
    found: set = set()
    # Chunked to stay under SQLITE_MAX_VARIABLE_NUMBER, which is 999 on older builds.
    for start in range(0, len(ids), 500):
        batch = ids[start : start + 500]
        placeholders = ",".join("?" * len(batch))
        rows = conn.execute(
            f"SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? "
            f"AND chunk_id IN ({placeholders})",
            [expression, *batch],
        ).fetchall()
        found.update(row[0] for row in rows)
    return found


def create_kb(
    conn: sqlite3.Connection,
    *,
    name: str,
    description: str | None = None,
    embedding_model: str | None = None,
    kb_id: str | None = None,
) -> str:
    kb_id = kb_id or str(uuid.uuid4())
    conn.execute(
        "INSERT INTO knowledge_bases(id, name, description, embedding_model, created_at) "
        "VALUES(?,?,?,?,?)",
        (kb_id, name, description, embedding_model, _now()),
    )
    conn.commit()
    return kb_id


def list_kbs(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT * FROM knowledge_bases ORDER BY created_at").fetchall()
    return [dict(r) for r in rows]


def get_kb(conn: sqlite3.Connection, kb_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM knowledge_bases WHERE id=?", (kb_id,)).fetchone()
    return dict(row) if row else None


def delete_kb(
    conn: sqlite3.Connection,
    kb_id: str,
    *,
    commit: bool = True,
    delete_documents: bool = True,
) -> None:
    """Delete a knowledge base, optionally retaining documents for durable cleanup."""
    try:
        if commit:
            conn.execute("BEGIN IMMEDIATE")
        scope = kb_scope(kb_id)
        if delete_documents:
            doc_ids = [
                r["id"]
                for r in conn.execute("SELECT id FROM documents WHERE scope=?", (scope,)).fetchall()
            ]
            for doc_id in doc_ids:
                delete_document(conn, doc_id, commit = False)
        conn.execute("DELETE FROM knowledge_bases WHERE id=?", (kb_id,))
        if commit:
            conn.commit()
    except Exception:
        if commit:
            conn.rollback()
        raise


def create_document(
    conn: sqlite3.Connection,
    *,
    scope: str,
    filename: str,
    sha256: str,
    kb_id: str | None = None,
    thread_id: str | None = None,
    project_id: str | None = None,
    status: str = "pending",
    stored_path: str | None = None,
    document_id: str | None = None,
    embedding_model: str | None = None,
    linked_folder_id: str | None = None,
    linked_relative_path: str | None = None,
    archive_messages: int | None = None,
    archive_ordinal: int | None = None,
    created_at: str | None = None,
    rowid: int | None = None,
    commit: bool = True,
) -> str:
    """On a rewrite, carry created_at and rowid over so archived turns keep their place."""
    document_id = document_id or str(uuid.uuid4())
    conn.execute(
        "INSERT INTO documents(rowid, id, scope, kb_id, thread_id, project_id, filename, sha256, "
        "status, stored_path, created_at, embedding_model, linked_folder_id, "
        "linked_relative_path, archive_messages, archive_ordinal) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            rowid,
            document_id,
            scope,
            kb_id,
            thread_id,
            project_id,
            filename,
            sha256,
            status,
            stored_path,
            created_at or _now(),
            embedding_model,
            linked_folder_id,
            linked_relative_path,
            archive_messages,
            archive_ordinal,
        ),
    )
    if commit:
        conn.commit()
    return document_id


def set_document_status(
    conn: sqlite3.Connection,
    document_id: str,
    status: str,
    *,
    num_chunks: int | None = None,
    error: str | None = None,
) -> None:
    conn.execute(
        "UPDATE documents SET status=?, num_chunks=COALESCE(?, num_chunks), error=? WHERE id=?",
        (status, num_chunks, error, document_id),
    )
    conn.commit()


def set_document_embedding_model(
    conn: sqlite3.Connection, document_id: str, embedding_model: str
) -> None:
    """Record which embedder actually produced this document's vectors. Written after
    the encode, because the process can swap backends part way through a job. Same value is skipped:
    the rag_vec_epoch trigger fires on any SET and would drop the warm vec cache."""
    conn.execute(
        "UPDATE documents SET embedding_model=? WHERE id=? AND embedding_model IS NOT ?",
        (embedding_model, document_id, embedding_model),
    )
    conn.commit()


def list_documents(conn: sqlite3.Connection, scope: str) -> list[dict]:
    rows = conn.execute(
        "SELECT id, scope, kb_id, thread_id, project_id, filename, sha256, status, error, "
        "num_chunks, created_at, linked_folder_id "
        "FROM documents d WHERE scope=? AND NOT EXISTS "
        "(SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope) "
        "ORDER BY created_at DESC",
        (scope,),
    ).fetchall()
    return [dict(r) for r in rows]


def list_all_documents(conn: sqlite3.Connection) -> list[dict]:
    """Lists uploaded documents across scopes; archived turns are excluded, since no user uploaded them."""
    rows = conn.execute(
        "SELECT id, scope, kb_id, thread_id, project_id, filename, sha256, status, error, "
        "num_chunks, stored_path, created_at, linked_folder_id "
        "FROM documents d WHERE NOT EXISTS "
        "(SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope) "
        "AND d.scope NOT LIKE 'convarchive#_%' ESCAPE '#' "
        "ORDER BY created_at DESC"
    ).fetchall()
    return [dict(r) for r in rows]


def next_archive_ordinal(conn: sqlite3.Connection, scope: str) -> int:
    """A counter, not created_at, since one compaction writes its turns microseconds apart."""
    row = conn.execute(
        "SELECT COALESCE(MAX(archive_ordinal), -1) + 1 AS n FROM documents WHERE scope=?",
        (scope,),
    ).fetchone()
    return int(row["n"]) if row else 0


def get_document(conn: sqlite3.Connection, document_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
    return dict(row) if row else None


def document_rewrite_identity(conn: sqlite3.Connection, document_id: str) -> dict | None:
    """What a re-embed needs of the row it replaces; SELECT * would omit rowid."""
    row = conn.execute(
        "SELECT rowid, archive_ordinal, created_at, embedding_model FROM documents WHERE id=?",
        (document_id,),
    ).fetchone()
    return dict(row) if row else None


def get_visible_document(conn: sqlite3.Connection, document_id: str) -> dict | None:
    """Return a document only while its owning scope is available to readers."""
    row = conn.execute(
        "SELECT d.* FROM documents d WHERE d.id=? AND NOT EXISTS "
        "(SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope)",
        (document_id,),
    ).fetchone()
    return dict(row) if row else None


def document_by_hash(conn: sqlite3.Connection, scope: str, sha256: str) -> str | None:
    row = conn.execute(
        "SELECT id FROM documents WHERE scope=? AND sha256=? AND status!='failed' "
        "AND linked_folder_id IS NULL "
        "ORDER BY created_at DESC LIMIT 1",
        (scope, sha256),
    ).fetchone()
    return row["id"] if row else None


def reusable_document_by_hash(
    conn: sqlite3.Connection, scope: str, sha256: str, ext: str, identity: str
) -> dict | None:
    """rowid DESC uses idx_documents_hash (no sort over every copy) and is newest-first."""
    for row in conn.execute(
        "SELECT * FROM documents WHERE scope=? AND sha256=? AND status='completed' "
        "AND num_chunks > 0 AND NOT EXISTS "
        "(SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=documents.scope) "
        "ORDER BY rowid DESC",
        (scope, sha256),
    ):
        doc = dict(row)
        if os.path.splitext(doc["filename"])[1].lower() != ext:
            continue
        if not config.embedding_identity_matches(doc.get("embedding_model"), identity):
            continue
        return doc
    return None


def documents_by_hash(conn: sqlite3.Connection, scope: str, sha256: str) -> list[dict]:
    """Every live copy in the scope, oldest first, so the nth copy matches the nth transcript occurrence."""
    rows = conn.execute(
        "SELECT id, archive_ordinal, embedding_model, created_at FROM documents "
        "WHERE scope=? AND sha256=? AND status!='failed' AND linked_folder_id IS NULL "
        "ORDER BY COALESCE(archive_ordinal, -1), created_at",
        (scope, sha256),
    ).fetchall()
    return [dict(row) for row in rows]


def set_archive_ordinal(conn: sqlite3.Connection, document_id: str, ordinal: int) -> None:
    """Re-stamp one document's position. Used to migrate rows numbered by archive time."""
    conn.execute("UPDATE documents SET archive_ordinal=? WHERE id=?", (int(ordinal), document_id))


def failed_documents_by_hash(conn: sqlite3.Connection, scope: str, sha256: str) -> list[dict]:
    rows = conn.execute(
        "SELECT id, stored_path FROM documents WHERE scope=? AND sha256=? AND status='failed' "
        "AND linked_folder_id IS NULL",
        (scope, sha256),
    ).fetchall()
    return [dict(r) for r in rows]


def _insert_chunk(
    conn: sqlite3.Connection, scope: str, document_id: str, chunk, regions_json
) -> int:
    """Writes one chunks row and its FTS5 row; returns the chunks rowid."""
    chunk_id = f"{document_id}:{chunk.chunk_index}"
    cur = conn.execute(
        "INSERT OR REPLACE INTO chunks("
        "id, document_id, scope, chunk_index, text, page_number, "
        "source_page_index, page_char_start, page_char_end, token_count, "
        "whole_document_token_count, kind, pdf_regions_json) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            chunk_id,
            document_id,
            scope,
            chunk.chunk_index,
            chunk.text,
            chunk.page_number,
            chunk.source_page_index,
            getattr(chunk, "page_char_start", None),
            getattr(chunk, "page_char_end", None),
            chunk.token_count,
            getattr(chunk, "whole_document_token_count", None),
            getattr(chunk, "kind", "text"),
            regions_json,
        ),
    )
    conn.execute(
        "INSERT INTO chunks_fts(text, chunk_id, scope) VALUES(?,?,?)",
        (rag_db.fts_text(chunk.text), chunk_id, scope),
    )
    return cur.lastrowid


def add_chunks(
    conn: sqlite3.Connection,
    scope: str,
    document_id: str,
    chunks,
    vectors,
    regions = None,
    *,
    model_name: str | None = None,
) -> None:
    """Incrementally index one document's chunks into chunks + FTS5 + vec0.
    ``vectors`` parallels ``chunks``; optional ``regions`` (also parallel) holds
    per-chunk PDF highlight rects, stored as JSON. ``model_name`` made ``vectors``; see ``vectors_refused``."""
    if len(vectors) != len(chunks):
        # zip() below would silently drop the unpaired chunks from all three indexes.
        raise ValueError(
            f"{len(chunks)} chunks but {len(vectors)} vectors for document {document_id}"
        )
    if not conn.in_transaction:
        # The width check and the write must share one lock, or another writer resizes in between.
        conn.execute("BEGIN IMMEDIATE")
    if len(vectors) and vectors_refused(
        conn, len(vectors[0]), model_name, _vector_identity(conn, document_id)
    ):
        logger.warning(
            "Not writing %s vectors for document %s: the embedding model changed while it was "
            "indexing. Re-embed documents to restore its dense search.",
            model_name,
            document_id,
        )
        add_lexical_chunks(conn, scope, document_id, chunks, regions)
        rag_db.mark_vectors_dropped(conn, document_id)
        conn.commit()
        return
    if len(vectors):
        rag_db.ensure_vec(conn, len(vectors[0]), document_id)
    epoch_before = vec_cache.read_epoch(conn, scope) if vec_cache.enabled() else None
    vec_rowids: list[int] = []
    chunk_rowids: list[int] = []
    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        chunk_id = f"{document_id}:{chunk.chunk_index}"
        chunk_regions = regions[i] if regions and i < len(regions) else None
        chunk_rowids.append(
            _insert_chunk(
                conn,
                scope,
                document_id,
                chunk,
                json.dumps(chunk_regions) if chunk_regions else None,
            )
        )
        vec_rowids.append(
            conn.execute(
                "INSERT INTO chunks_vec(scope, chunk_id, embedding) VALUES(?,?,?)",
                (scope, chunk_id, _f32(vector)),
            ).lastrowid
        )
    epoch_after = appended = None
    if epoch_before is not None:
        epoch_after = vec_cache.read_epoch(conn, scope)
        appended = conn.execute(
            "SELECT count(*) FROM chunks WHERE scope=? AND rowid > ?", (scope, epoch_before[2])
        ).fetchone()[0]
    # Another writer's width change may have marked this document while it was encoding.
    rag_db.restore_dropped_identity(conn, document_id)
    conn.commit()
    _remember_vec_rowids(conn, document_id, vec_rowids)
    if epoch_after is not None:
        vec_cache.note_append(
            _db_file(conn),
            scope,
            epoch_before,
            epoch_after,
            appended,
            vec_rowids,
            [f"{document_id}:{chunk.chunk_index}" for chunk in chunks[: len(vec_rowids)]],
            vectors[: len(vec_rowids)],
            chunk_rowids = chunk_rowids,
        )


def _vector_identity(conn: sqlite3.Connection, document_id: str) -> str | None:
    """The identity ``document_id``'s vectors were encoded under, without another writer's drop mark."""
    row = conn.execute(
        "SELECT embedding_model FROM documents WHERE id=?", (document_id,)
    ).fetchone()
    identity = row["embedding_model"] if row else None
    return identity.removeprefix(rag_db.VECTORS_DROPPED) if identity else None


def vectors_refused(
    conn: sqlite3.Connection, dim: int, model_name: str | None, identity: str | None
) -> bool:
    """True when writing would resize ``chunks_vec`` (dropping every other document's vectors) for a model, or
    connection server, that is no longer selected, or when the setting cannot be read. Call under the write lock."""
    if model_name is None:
        return False
    existing = rag_db.vec_table_dim(conn)
    if existing is None or existing == int(dim):
        return False
    try:
        # Uncached: the switch may have been saved moments ago, or by another process.
        if config.effective_embedding_model(fresh = True) != model_name:
            return True
        return bool(identity) and _connection_moved(model_name, identity)
    except Exception:  # noqa: BLE001 - unverified: text-only is recoverable, a wrong resize is not
        logger.warning("Could not read the selected embedding model", exc_info = True)
        return True


def add_lexical_chunks(
    conn: sqlite3.Connection,
    scope: str,
    document_id: str,
    chunks,
    regions = None,
) -> None:
    """chunks + FTS5 rows only, no vec0 row: keyword search finds them, dense search never does. Uncommitted."""
    for i, chunk in enumerate(chunks):
        chunk_regions = regions[i] if regions and i < len(regions) else None
        _insert_chunk(
            conn, scope, document_id, chunk, json.dumps(chunk_regions) if chunk_regions else None
        )


def _connection_moved(model_name: str, identity: str) -> bool:
    if not config.is_connection_model(model_name):
        return False
    from .embed_connection import connection_identity
    return connection_identity(model_name) != identity


class VectorRowidSnapshot:
    """One scope's complete rowid map. Only a current snapshot can prove absence."""

    def __init__(self, conn: sqlite3.Connection, scope: str):
        self.scope = scope
        self.database = _db_file(conn)
        # Read first: a writer racing the enumeration must invalidate this snapshot.
        self.epoch = vec_cache.read_epoch(conn, scope)
        self.by_document = vec_rowids_by_document(conn, scope)

    def refresh_epoch(self, conn: sqlite3.Connection, document_id: str) -> tuple | None:
        """Only an invalidated map missing this document needs a new proof of absence."""
        if self.epoch is None and document_id not in self.by_document:
            return vec_cache.read_epoch(conn, self.scope)
        return None

    def current(self, conn: sqlite3.Connection, scope: str) -> bool:
        return (
            self.epoch is not None
            and self.scope == scope
            and self.database != ""
            and self.database == _db_file(conn)
            and self.epoch == vec_cache.read_epoch(conn, scope)
        )


def replace_document_vectors(
    conn: sqlite3.Connection,
    document_id: str,
    stale_model: str | None,
    chunk_ids: list[str],
    vectors,
    identity: str,
    model_name: str,
    known_rowids: dict[str, list[int]] | VectorRowidSnapshot | None = None,
) -> bool:
    """Swap a document's vectors in place and stamp ``identity``, keeping its id and chunk ids.

    Writes only while the row is still the one that was encoded: present, still under
    ``stale_model``, with the same chunks, and ``model_name`` still the configured model on the same
    connection server. A delete, a re-upload, another re-embed, a model switch or a connection moved
    to another server in between wins, and False is returned.

    A plain rowid map supplies hints only. A full snapshot can also rule out old vectors
    while its epoch still matches under the write lock."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        row = conn.execute(
            "SELECT scope, embedding_model FROM documents WHERE id=?", (document_id,)
        ).fetchone()
        current = [
            r["id"]
            for r in conn.execute(
                "SELECT id FROM chunks WHERE document_id=? ORDER BY chunk_index", (document_id,)
            )
        ]
        if (
            row is None
            or row["embedding_model"] != stale_model
            or current != list(chunk_ids)
            or len(vectors) != len(current)
            or not current
            # Uncached, under the write lock: old-width vectors would drop every row the new model wrote.
            or config.effective_embedding_model(fresh = True) != model_name
            or _connection_moved(model_name, identity)
        ):
            conn.rollback()
            return False
        scope = row["scope"]
        rag_db.ensure_vec(conn, len(vectors[0]), document_id)
        snapshot = None
        if isinstance(known_rowids, VectorRowidSnapshot):
            if known_rowids.current(conn, scope):
                snapshot = known_rowids
            else:
                known_rowids.epoch = None
            known_rowids = known_rowids.by_document
        if (stale_model and stale_model.startswith(rag_db.VECTORS_DROPPED)) or (
            snapshot is not None and document_id not in snapshot.by_document
        ):
            stale_rowids = []
        else:
            stale_rowids = _verified_vec_rowids(
                conn, scope, current, (known_rowids or {}).get(document_id)
            )
        if stale_rowids is None:
            # One partition scan for the document's rows ('; sorts right after ':').
            stale_rowids = [
                r["rowid"]
                for r in conn.execute(
                    "SELECT rowid FROM chunks_vec WHERE scope=? AND chunk_id > ? AND chunk_id < ?",
                    (scope, f"{document_id}:", f"{document_id};"),
                )
            ]
        _delete_vec_rowids(conn, stale_rowids)
        rowids = [
            conn.execute(
                "INSERT INTO chunks_vec(scope, chunk_id, embedding) VALUES(?,?,?)",
                (scope, chunk_id, _f32(vector)),
            ).lastrowid
            for chunk_id, vector in zip(current, vectors)
        ]
        conn.execute("UPDATE documents SET embedding_model=? WHERE id=?", (identity, document_id))
        # Capture our own epoch bump under the lock, publish only after commit. Never
        # advance across another writer's changes to the rest of the partition.
        next_epoch = vec_cache.read_epoch(conn, scope) if snapshot is not None else None
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    _remember_vec_rowids(conn, document_id, rowids)
    if known_rowids is not None:
        known_rowids[document_id] = rowids
    if snapshot is not None:
        snapshot.epoch = next_epoch
    return True


def vec_rowids_by_document(conn: sqlite3.Connection, scope: str) -> dict[str, list[int]]:
    """Every document's chunks_vec rowids in ``scope``, from one partition scan."""
    by_document: dict[str, list[int]] = {}
    if not rag_db.vec_table_exists(conn):
        return by_document
    for r in conn.execute("SELECT rowid, chunk_id FROM chunks_vec WHERE scope=?", (scope,)):
        by_document.setdefault(r["chunk_id"].rpartition(":")[0], []).append(r["rowid"])
    return by_document


def _verified_vec_rowids(conn, scope: str, chunk_ids: list[str], rowids) -> list[int] | None:
    """``rowids`` if they are exactly the vectors of ``chunk_ids`` in ``scope``, else None."""
    if not rowids or len(rowids) != len(chunk_ids):
        return None
    rows = []
    for start in range(0, len(rowids), _ID_BATCH):
        batch = rowids[start : start + _ID_BATCH]
        rows += conn.execute(
            f"SELECT scope, chunk_id FROM chunks_vec WHERE rowid IN ({','.join('?' * len(batch))})",
            batch,
        ).fetchall()
    found = sorted(r["chunk_id"] for r in rows if r["scope"] == scope)
    return list(rowids) if found == sorted(chunk_ids) else None


def _delete_vec_rowids(conn: sqlite3.Connection, rowids: list[int]) -> None:
    for start in range(0, len(rowids), _ID_BATCH):
        batch = rowids[start : start + _ID_BATCH]
        conn.execute(f"DELETE FROM chunks_vec WHERE rowid IN ({','.join('?' * len(batch))})", batch)


def delete_document(
    conn: sqlite3.Connection,
    document_id: str,
    *,
    commit: bool = True,
) -> None:
    """Remove a document and all its chunks (+ fts + vec rows)."""
    delete_documents(conn, [document_id], commit = commit)


def fts_rowids_by_document(conn: sqlite3.Connection, scope: str) -> dict[str, list[int]]:
    by_document: dict[str, list[int]] = {}
    if not rag_db.fts_scope_index_exists(conn):
        return by_document
    for r in conn.execute(
        f"SELECT id, c1 FROM chunks_fts_content INDEXED BY {rag_db.FTS_SCOPE_INDEX} WHERE c2=?",
        (scope,),
    ):
        by_document.setdefault(r["c1"].rpartition(":")[0], []).append(r["id"])
    return by_document


def delete_document_by_rowids(
    conn: sqlite3.Connection,
    document_id: str,
    fts_rowids: list[int] | None,
    vec_rowids: list[int] | None = None,
) -> None:
    """Uncommitted ``delete_document``; the rowids may be stale, current ones spare the full scan."""
    row = conn.execute(
        "SELECT scope, COALESCE(embedding_model, '') AS model FROM documents WHERE id=?",
        (document_id,),
    ).fetchone()
    ids = [
        r["id"] for r in conn.execute("SELECT id FROM chunks WHERE document_id=?", (document_id,))
    ]
    # The prefix is written only where no vectors are left.
    vec = row is None or not row["model"].startswith(rag_db.VECTORS_DROPPED)
    if not vec:
        vec_rowids = []
    elif row is None or not vec_rowids:
        vec_rowids = None
    else:
        vec_rowids = _verified_vec_rowids(conn, row["scope"], ids, vec_rowids)
    if vec_rowids is not None and fts_rowids and len(fts_rowids) == len(ids):
        gone = 0
        for start in range(0, len(ids), _ID_BATCH):
            batch = fts_rowids[start : start + _ID_BATCH]
            gone += conn.execute(
                f"DELETE FROM chunks_fts WHERE rowid IN ({','.join('?' * len(batch))}) "
                "AND chunk_id IN (SELECT id FROM chunks WHERE document_id=?)",
                (*batch, document_id),
            ).rowcount
        if gone == len(ids):
            _delete_vec_rowids(conn, vec_rowids)
            conn.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
    # Scans only if chunks are left.
    delete_documents(conn, [document_id], commit = False, vec = vec)


def delete_documents(
    conn: sqlite3.Connection,
    document_ids,
    *,
    commit: bool = True,
    vec: bool = True,
) -> None:
    ids = list(document_ids)
    rag_db._delete_documents_chunks(conn, ids, vec = vec)
    for batch, marks in rag_db._id_batches(ids):
        conn.execute(f"DELETE FROM documents WHERE id IN ({marks})", batch)
    if commit:
        conn.commit()


def _copy_chunk_rows(
    conn: sqlite3.Connection, source_id: str, target_id: str, scope: str
) -> dict[str, str]:
    """Uncommitted chunk + FTS copy; returns source -> target ids (chunks_vec has no FK)."""
    chunk_ids: dict[str, str] = {}
    for r in conn.execute(
        "SELECT id, chunk_index FROM chunks WHERE document_id=?", (source_id,)
    ).fetchall():
        chunk_ids[r["id"]] = f"{target_id}:{r['chunk_index']}"
    conn.execute(
        "INSERT INTO chunks("
        "id, document_id, scope, chunk_index, text, page_number, "
        "source_page_index, page_char_start, page_char_end, token_count, "
        "whole_document_token_count, kind, pdf_regions_json) "
        "SELECT ? || ':' || chunk_index, ?, ?, chunk_index, text, page_number, "
        "source_page_index, page_char_start, page_char_end, token_count, "
        "whole_document_token_count, kind, pdf_regions_json "
        "FROM chunks WHERE document_id=?",
        (target_id, target_id, scope, source_id),
    )
    conn.executemany(
        "INSERT INTO chunks_fts(text, chunk_id, scope) VALUES(?,?,?)",
        [
            (rag_db.fts_text(r["text"]), r["id"], r["scope"])
            for r in conn.execute(
                "SELECT text, id, scope FROM chunks WHERE document_id=?", (target_id,)
            ).fetchall()
        ],
    )
    return chunk_ids


# vec0 does not index chunk_id; cache rowids we wrote, verified on read.
_VEC_ROWIDS_MAX = 256
_vec_rowids: OrderedDict[tuple[str, str], list[int]] = OrderedDict()
_vec_rowids_lock = threading.Lock()


def _db_file(conn: sqlite3.Connection) -> str:
    return conn.execute("PRAGMA database_list").fetchone()[2]


def _remember_vec_rowids(conn: sqlite3.Connection, document_id: str, rowids: list[int]) -> None:
    key = (_db_file(conn), document_id)
    with _vec_rowids_lock:
        _vec_rowids[key] = rowids
        _vec_rowids.move_to_end(key)
        while len(_vec_rowids) > _VEC_ROWIDS_MAX:
            _vec_rowids.popitem(last = False)


def _donor_vectors_by_rowid(conn: sqlite3.Connection, source: dict, chunk_ids) -> list | None:
    with _vec_rowids_lock:
        rowids = _vec_rowids.get((_db_file(conn), source["id"]))
    if not rowids or len(rowids) != len(chunk_ids):
        return None
    rows = []
    for start in range(0, len(rowids), 500):
        batch = rowids[start : start + 500]
        rows += conn.execute(
            f"SELECT scope, chunk_id, embedding FROM chunks_vec "
            f"WHERE rowid IN ({','.join('?' * len(batch))})",
            batch,
        ).fetchall()
    found = {r["chunk_id"] for r in rows if r["scope"] == source["scope"]}
    return rows if len(rows) == len(found) and found == set(chunk_ids) else None


def _donor_vectors(conn: sqlite3.Connection, source: dict, chunk_ids) -> list:
    rows = _donor_vectors_by_rowid(conn, source, chunk_ids)
    if rows is not None:
        return rows
    # One pass over the partition: chunk ids are "<document id>:<index>" and ';' sorts right after ':'.
    rows = conn.execute(
        "SELECT scope, chunk_id, embedding FROM chunks_vec "
        "WHERE scope=? AND chunk_id > ? AND chunk_id < ?",
        (source["scope"], f"{source['id']}:", f"{source['id']};"),
    ).fetchall()
    return [r for r in rows if r["chunk_id"] in chunk_ids]


def prefetch_donor_vectors(conn: sqlite3.Connection, source: dict) -> list | None:
    """Read ``source``'s vector rows outside any write transaction, for copy_document_index."""
    if not rag_db.vec_table_exists(conn):
        return None
    ids = [
        r["id"] for r in conn.execute("SELECT id FROM chunks WHERE document_id=?", (source["id"],))
    ]
    return _donor_vectors(conn, source, ids)


def copy_document_index(
    conn: sqlite3.Connection,
    source: dict,
    target_id: str,
    scope: str,
    prefetched: list | None = None,
) -> int:
    """Uncommitted chunk + FTS + vector copy; returns vector rows copied (0 without chunks_vec).
    ``prefetched`` (prefetch_donor_vectors) is used only if it still covers exactly the donor's chunks."""
    chunk_ids = _copy_chunk_rows(conn, source["id"], target_id, scope)
    if not rag_db.vec_table_exists(conn):
        return 0
    rows = prefetched
    if (
        rows is None
        or len(rows) != len(chunk_ids)
        or {r["chunk_id"] for r in rows} != chunk_ids.keys()
        # chunks_vec may have been recreated at another width since the prefetch.
        or (rows and len(rows[0]["embedding"]) != 4 * (rag_db.vec_table_dim(conn) or 0))
    ):
        rows = _donor_vectors(conn, source, chunk_ids)
    rowids = [
        conn.execute(
            "INSERT INTO chunks_vec(scope, chunk_id, embedding) VALUES(?,?,?)",
            (scope, chunk_ids[r["chunk_id"]], r["embedding"]),
        ).lastrowid
        for r in rows
    ]
    _remember_vec_rowids(conn, target_id, rowids)
    return len(rows)


def copy_documents(
    conn: sqlite3.Connection,
    documents: list[tuple[dict, str | None]],
    scope: str,
    *,
    thread_id: str,
) -> dict[str, str]:
    """Copy completed documents, paired with their file copies, into ``scope`` without
    committing. Returns the source-to-copy document id map."""
    document_ids: dict[str, str] = {}
    chunk_ids: dict[str, str] = {}
    for source, stored_path in documents:
        document_id = create_document(
            conn,
            scope = scope,
            filename = source["filename"],
            sha256 = source["sha256"],
            thread_id = thread_id,
            status = source["status"],
            stored_path = stored_path,
            embedding_model = source["embedding_model"],
            created_at = source["created_at"],
            commit = False,
        )
        document_ids[source["id"]] = document_id
        conn.execute(
            "UPDATE documents SET num_chunks=? WHERE id=?", (source["num_chunks"], document_id)
        )
        chunk_ids.update(_copy_chunk_rows(conn, source["id"], document_id, scope))
    if chunk_ids and rag_db.vec_table_exists(conn):
        # vec0 scans the whole partition for any chunk filter, so read each source scope once.
        for source_scope in {source["scope"] for source, _ in documents}:
            conn.executemany(
                "INSERT INTO chunks_vec(scope, chunk_id, embedding) VALUES(?,?,?)",
                [
                    (scope, chunk_ids[r["chunk_id"]], r["embedding"])
                    for r in conn.execute(
                        "SELECT chunk_id, embedding FROM chunks_vec WHERE scope=?",
                        (source_scope,),
                    ).fetchall()
                    if r["chunk_id"] in chunk_ids
                ],
            )
    return document_ids


def linked_folder_rows_exist(conn: sqlite3.Connection) -> bool:
    """Purged tombstones do not count, or every knowledge base delete would end the fast path."""
    return bool(
        conn.execute(
            "SELECT EXISTS(SELECT 1 FROM linked_folders) "
            "OR EXISTS(SELECT 1 FROM linked_folder_retired_scopes WHERE purged_at IS NULL) "
            "OR EXISTS(SELECT 1 FROM documents WHERE linked_folder_id IS NOT NULL)"
        ).fetchone()[0]
    )


def _lexical_scope_filter(conn: sqlite3.Connection, scopes: list[str], placeholders: str):
    """scope IN (...) on this snapshot as (SQL, params); (None, None) when no scope has a row."""
    if not rag_db.fts_scope_index_exists(conn):
        return f"chunks_fts.scope IN ({placeholders})", scopes
    lo = hi = None
    for scope in scopes:
        first, last = conn.execute(
            "SELECT (SELECT min(id) FROM chunks_fts_content WHERE c2=?), "
            "(SELECT max(id) FROM chunks_fts_content WHERE c2=?)",
            (scope, scope),
        ).fetchone()
        if first is not None:
            lo = first if lo is None else min(lo, first)
            hi = last if hi is None else max(hi, last)
    if lo is None:
        return None, None
    if len(scopes) > 1:
        # The index probe costs one seek per scope per match; past one scope the content read is cheaper.
        return f"chunks_fts.rowid BETWEEN ? AND ? AND chunks_fts.scope IN ({placeholders})", [
            lo,
            hi,
            *scopes,
        ]
    return (
        f"chunks_fts.rowid BETWEEN ? AND ? AND EXISTS (SELECT 1 FROM chunks_fts_content x "
        f"INDEXED BY {rag_db.FTS_SCOPE_INDEX} WHERE x.c2=? AND x.id=chunks_fts.rowid)"
    ), [lo, hi, *scopes]


def search_lexical(
    conn: sqlite3.Connection,
    scope,
    query: str,
    k: int,
    *,
    match_query: str | None = None,
    document_id: str | None = None,
    newest_first: bool = False,
    oldest_first: bool = False,
):
    """Ties newest-first; must match conversation_archive._conversation_order exactly (LIMIT k)."""
    mq = match_query if match_query is not None else _match_query(query)
    if not mq:
        return []
    scopes = _scopes(scope)
    if not scopes:
        return []
    placeholders = ",".join("?" * len(scopes))
    # One snapshot for gate and read: a scope retired between them cannot add rows to unfiltered results.
    own_read_txn = not conn.in_transaction
    # Read-only, but it has to end: an open snapshot blocks WAL checkpointing.
    if own_read_txn:
        conn.execute("BEGIN")
    try:
        scope_filter, scope_params = _lexical_scope_filter(conn, scopes, placeholders)
        if scope_filter is None:
            return []
        if document_id is not None:
            scope_filter += (
                " AND chunks_fts.chunk_id IN (SELECT id FROM chunks WHERE document_id=?)"
            )
            scope_params = [*scope_params, document_id]
        # Subqueries run before LIMIT; skip them unless a folder is linked (linked_folder_rows_exist).
        if oldest_first:
            # Mirrors _conversation_order; uses document rowid since re-embeds rewrite chunk rows.
            sql = (
                f"SELECT chunks_fts.chunk_id, bm25(chunks_fts) AS s FROM chunks_fts "
                f"JOIN chunks c ON c.id=chunks_fts.chunk_id "
                f"JOIN documents d ON d.id=c.document_id "
                f"WHERE chunks_fts MATCH ? AND {scope_filter} "
                f"ORDER BY s, d.archive_ordinal IS NOT NULL, d.archive_ordinal ASC, "
                f"d.created_at ASC, d.rowid ASC, c.chunk_index ASC LIMIT ?"
            )
        elif newest_first:
            # The mirror of the clause above, so the two halves cut the run at opposite ends.
            sql = (
                f"SELECT chunks_fts.chunk_id, bm25(chunks_fts) AS s FROM chunks_fts "
                f"JOIN chunks c ON c.id=chunks_fts.chunk_id "
                f"JOIN documents d ON d.id=c.document_id "
                f"WHERE chunks_fts MATCH ? AND {scope_filter} "
                f"ORDER BY s, d.archive_ordinal IS NULL, d.archive_ordinal DESC, "
                f"d.created_at DESC, d.rowid DESC, c.chunk_index DESC LIMIT ?"
            )
        elif linked_folder_rows_exist(conn):
            sql = (
                f"SELECT chunks_fts.chunk_id, bm25(chunks_fts) AS s FROM chunks_fts "
                f"JOIN chunks c ON c.id=chunks_fts.chunk_id "
                f"JOIN documents d ON d.id=c.document_id "
                f"WHERE chunks_fts MATCH ? AND {scope_filter} "
                f"AND NOT EXISTS "
                f"(SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope) "
                f"AND (d.linked_folder_id IS NULL OR EXISTS "
                f"(SELECT 1 FROM linked_folder_files ff WHERE ff.document_id=d.id)) "
                f"ORDER BY s LIMIT ?"
            )
        else:
            sql = (
                f"SELECT chunks_fts.chunk_id, bm25(chunks_fts) AS s FROM chunks_fts "
                f"WHERE chunks_fts MATCH ? AND {scope_filter} "
                f"ORDER BY s LIMIT ?"
            )
        rows = conn.execute(sql, (mq, *scope_params, k)).fetchall()
    finally:
        if own_read_txn:
            conn.commit()
    # bm25() is negative (more negative = better); flip to higher-is-better.
    return [(r["chunk_id"], -r["s"]) for r in rows]


def search_dense(
    conn: sqlite3.Connection,
    scope,
    vector,
    k: int,
    *,
    embedding_model: str | None = None,
):
    """Cosine KNN over vec0 for one scope or several. Returns
    [(chunk_id, 1 - distance)]. vec0 KNN constrains its partition key by
    equality, so multi-scope runs one query per scope and merges by score.
    ``embedding_model`` is the querying embedder's identity (backend plus model, see
    ``embeddings.embedding_identity``); it drops hits from documents indexed by a
    different embedder of the same width, whose vectors live in another space. Rows
    written before identities carried a backend match on the model name alone, and
    NULL-model legacy documents are assumed current, matching the ingestion dedupe
    rule."""
    # One snapshot for the KNN and the identity filter, as in search_lexical: a re-embed swap committed
    # between them would pass an old-space distance under the new identity.
    own_read_txn = not conn.in_transaction
    if own_read_txn:
        conn.execute("BEGIN")
    try:
        return _search_dense(conn, scope, vector, k, embedding_model)
    finally:
        if own_read_txn:
            conn.commit()


def _search_dense(conn: sqlite3.Connection, scope, vector, k: int, embedding_model: str | None):
    if not rag_db.vec_table_exists(conn):
        return []
    dim = rag_db.vec_table_dim(conn)
    if dim is not None and dim != len(vector):
        # The stale table cannot answer new-model queries: vec0 errors on the MATCH.
        return []
    # The pre-tag spelling of the same request, kept acceptable so an existing index keeps answering after an upgrade.
    untagged = config.embedding_identity_model(embedding_model) or embedding_model
    # dict.fromkeys dedupes scopes: a repeated scope would double its fetch and hits in the merge.
    scopes = list(
        dict.fromkeys(
            s
            for s in _scopes(scope)
            if not conn.execute(
                "SELECT 1 FROM linked_folder_retired_scopes WHERE scope=?", (s,)
            ).fetchone()
        )
    )
    # Widen per scope until k same-model hits survive: vec0 partitions by scope equality.
    kept: dict[str, list[tuple[str, float]]] = {}
    fetches = dict.fromkeys(scopes, max(k * 3, k + 10))
    pending = list(scopes)
    query = _f32(vector) if pending else b""
    db_file = _db_file(conn) if pending and vec_cache.enabled() else None
    while pending:
        widen: list[str] = []
        for s in pending:
            fetch = fetches[s]
            rows, cap, complete = _knn(conn, db_file, s, vector, query, fetch)
            kept[s] = _drop_incompatible(
                conn,
                # A NaN vector written by an fp16 embedder reads back as a NULL distance: skip it, or the
                # subtraction raises and the whole retrieval fails.
                [(cid, 1.0 - d) for cid, d in rows if d is not None and math.isfinite(d)],
                embedding_model,
                untagged,
            )
            if len(kept[s]) < k and len(rows) >= fetch and not complete:
                if fetch < cap:
                    fetches[s] = min(fetch * 4, cap)
                    widen.append(s)
                else:
                    # Merge, not replace: an ANN pass can hold more hits than vec0's fallback cap.
                    merged = dict(kept[s])
                    merged.update(
                        _search_compatible_dense(conn, s, query, embedding_model, untagged)
                    )
                    kept[s] = list(merged.items())
        pending = widen
    out = [hit for s in scopes for hit in kept[s]]
    out.sort(key = lambda t: t[1], reverse = True)
    return out[:k]


# 4096 is vec0's own ceiling; raising this errors the query.
_MAX_DENSE_FETCH = 4096


def _knn(conn, db_file, scope: str, vector, query: bytes, fetch: int):
    """(chunk_id, distance) rows, the largest fetch worth asking for (the cache's row count, or vec0's cap), and
    whether the rows already cover the whole scope."""
    if db_file is not None:
        hit = vec_cache.search(conn, db_file, scope, vector, fetch)
        if hit is not None:
            return hit
    # SQLite < 3.41 does not pass LIMIT to vec0's KNN planner; bind k explicitly.
    rows = conn.execute(
        "SELECT chunk_id, distance FROM chunks_vec "
        "WHERE scope=? AND embedding MATCH ? AND k=? ORDER BY distance",
        (scope, query, min(fetch, _MAX_DENSE_FETCH)),
    ).fetchall()
    return [(r["chunk_id"], r["distance"]) for r in rows], _MAX_DENSE_FETCH, False


# One id per bound parameter, kept under the oldest SQLITE_MAX_VARIABLE_NUMBER.
_ID_BATCH = 900

_COMPATIBLE_CHUNKS = (
    "NOT EXISTS (SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope) "
    "AND (d.linked_folder_id IS NULL OR EXISTS "
    "(SELECT 1 FROM linked_folder_files ff WHERE ff.document_id=d.id)) "
    "AND (? IS NULL OR d.embedding_model IS NULL OR d.embedding_model=? "
    "OR d.embedding_model=?)"
)


def _search_compatible_dense(conn, scope, query, embedding_model, untagged):
    # Prefilter on rowid, not chunk_id: vec0 matches a TEXT metadata IN list per row x per value.
    rows = conn.execute(
        "SELECT chunk_id, distance FROM chunks_vec "
        "WHERE scope=? AND embedding MATCH ? AND k=? AND rowid IN ("
        "SELECT v.rowid FROM chunks_vec v WHERE v.scope=? AND v.chunk_id IN ("
        "SELECT c.id FROM chunks c JOIN documents d ON d.id=c.document_id "
        f"WHERE c.scope=? AND {_COMPATIBLE_CHUNKS})) ORDER BY distance",
        (scope, query, _MAX_DENSE_FETCH, scope, scope, embedding_model, embedding_model, untagged),
    ).fetchall()
    return [
        (r["chunk_id"], 1.0 - r["distance"])
        for r in rows
        if r["distance"] is not None and math.isfinite(r["distance"])
    ]


def _drop_incompatible(
    conn: sqlite3.Connection,
    candidates: list[tuple[str, float]],
    embedding_model: str | None,
    untagged: str | None,
) -> list[tuple[str, float]]:
    """Keep the KNN candidates whose document is still live and whose vectors this
    query can be compared against."""
    valid: set[str] = set()
    ids = [cid for cid, _ in candidates]
    for start in range(0, len(ids), _ID_BATCH):
        batch = ids[start : start + _ID_BATCH]
        placeholders = ",".join("?" * len(batch))
        valid.update(
            r["id"]
            for r in conn.execute(
                f"SELECT c.id FROM chunks c JOIN documents d ON d.id=c.document_id "
                f"WHERE c.id IN ({placeholders}) AND {_COMPATIBLE_CHUNKS}",
                (*batch, embedding_model, embedding_model, untagged),
            ).fetchall()
        )
    return [t for t in candidates if t[0] in valid]


def count_untagged_documents(conn: sqlite3.Connection) -> int:
    """Counts documents whose embedding_model predates backend tagging; they are still served as-is."""
    tags = " ".join(f"AND embedding_model NOT LIKE '{t}:%'" for t in config.EMBEDDING_IDENTITY_TAGS)
    row = conn.execute(
        f"SELECT COUNT(*) AS n FROM documents WHERE embedding_model IS NOT NULL {tags} "
        "AND embedding_model NOT LIKE ?",
        (rag_db.VECTORS_DROPPED + "%",),
    ).fetchone()
    return int(row["n"]) if row else 0


def chunks_by_id(conn: sqlite3.Connection, ids) -> dict:
    """Hydrate chunk rows (joined with document filename), keyed by id."""
    if not ids:
        return {}
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(
        f"SELECT c.id, c.text, c.document_id, c.chunk_index, c.page_number, "
        f"c.source_page_index, c.page_char_start, c.page_char_end, "
        f"d.filename, d.archive_ordinal, d.created_at, "
        f"d.rowid AS document_rowid "
        f"FROM chunks c JOIN documents d ON d.id=c.document_id "
        f"WHERE c.id IN ({placeholders}) AND NOT EXISTS "
        f"(SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope) "
        f"AND (d.linked_folder_id IS NULL OR EXISTS "
        f"(SELECT 1 FROM linked_folder_files ff WHERE ff.document_id=d.id))",
        list(ids),
    ).fetchall()
    return {r["id"]: r for r in rows}


def all_chunks_for_scope(conn: sqlite3.Connection, scope) -> list[dict]:
    """Every completed-document chunk for a scope, ordered document-then-index and
    joined with the document filename. Backs whole-document context injection, so
    it does no retrieval or embedding."""
    scopes = _scopes(scope)
    if not scopes:
        return []
    placeholders = ",".join("?" * len(scopes))
    rows = conn.execute(
        f"SELECT c.id, c.text, c.document_id, c.chunk_index, c.page_number, "
        f"c.source_page_index, c.page_char_start, c.page_char_end, c.token_count, "
        f"c.whole_document_token_count, "
        f"d.filename, d.created_at "
        f"FROM chunks c JOIN documents d ON d.id=c.document_id "
        f"WHERE c.scope IN ({placeholders}) AND d.status='completed' "
        f"AND NOT EXISTS "
        f"(SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope) "
        f"AND (d.linked_folder_id IS NULL OR EXISTS "
        f"(SELECT 1 FROM linked_folder_files ff WHERE ff.document_id=d.id)) "
        f"ORDER BY d.created_at, c.document_id, c.chunk_index",
        list(scopes),
    ).fetchall()
    return [dict(r) for r in rows]


def opening_chunks(
    conn: sqlite3.Connection,
    scope: str,
    min_tokens: int,
    document_id: str,
    max_chunks: int = 3,
) -> list[dict]:
    doc = conn.execute(
        "SELECT id, filename FROM documents d WHERE scope=? AND id=? AND status='completed' "
        "AND num_chunks > 0 AND NOT EXISTS "
        "(SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope)",
        (scope, document_id),
    ).fetchone()
    if doc is None:
        return []
    rows, total = [], 0
    for r in conn.execute(
        "SELECT id, text, document_id, chunk_index, page_number, source_page_index, "
        "page_char_start, page_char_end, token_count "
        # Chunks never span pages, so a sparse deck would otherwise pull in a chunk per page.
        "FROM chunks WHERE document_id=? ORDER BY chunk_index LIMIT ?",
        (doc["id"], max_chunks),
    ):
        rows.append({**dict(r), "filename": doc["filename"]})
        total += r["token_count"] or max(1, len(r["text"] or "") // 4)
        if total >= min_tokens:
            break
    return rows


def scope_token_estimate(conn: sqlite3.Connection, scope) -> int:
    """Upper-bound token total for a scope's completed chunks without hydrating text.
    Mirrors ``all_chunks_for_scope`` + whole-document token budgeting (unique stored
    count, else full stored count, else length/4), so the budget can be checked before loading text."""
    scopes = _scopes(scope)
    if not scopes:
        return 0
    placeholders = ",".join("?" * len(scopes))
    row = conn.execute(
        f"SELECT COALESCE(SUM(CASE "
        f"WHEN c.whole_document_token_count IS NOT NULL "
        f"THEN MAX(0, c.whole_document_token_count) "
        f"WHEN c.token_count > 0 THEN c.token_count "
        f"ELSE MAX(1, length(COALESCE(c.text, '')) / 4) END), 0) AS total "
        f"FROM chunks c JOIN documents d ON d.id=c.document_id "
        f"WHERE c.scope IN ({placeholders}) AND d.status='completed' "
        f"AND NOT EXISTS "
        f"(SELECT 1 FROM linked_folder_retired_scopes r WHERE r.scope=d.scope) "
        f"AND (d.linked_folder_id IS NULL OR EXISTS "
        f"(SELECT 1 FROM linked_folder_files ff WHERE ff.document_id=d.id))",
        list(scopes),
    ).fetchone()
    return int(row["total"] or 0)
