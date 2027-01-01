# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-thread index of evicted turns; transcript untouched; never reset; no-op on failure."""

from __future__ import annotations

import bisect
import contextvars
import dataclasses
import functools
import hashlib
import heapq
import itertools
import logging
import json
import math
import os
import re
import threading
import time
from array import array
from collections import Counter, OrderedDict
from contextlib import contextmanager
from typing import Callable, Optional

from core.inference.mcp_images import without_image_names, without_image_notes
from core.inference.message_content import is_injected, with_attachments
from storage import rag_db

from . import config, embeddings, retrieval, store, tool, vec_cache
from .chunking import chunk_pages
from .page_text import KANA_OR_HAN
from .parsers import Page

logger = logging.getLogger(__name__)

_ARCHIVE_EMBED_BATCH = 64
_ARCHIVE_EMBED_MAX_CHUNKS_DEFAULT = 256
# With more turns to write than this a question leaves all vectors to the gap worker; else it embeds this long.
_QUESTION_MAX_TURNS = 64
_QUESTION_EMBED_S = 0.5
_QUESTION_BATCH = 8
_STORE_EVERY = 64
# Remote embedders only, billed by request; a local one gets single chunks so generation waits less.
_PREWARM_BATCH = 16
# Before a chat's first compaction, an embedder this slow for a chunk, twice in a row, is left alone.
_EARLY_MAX_CHUNK_S = 0.3
_PREWARM_MAX_CHUNKS = 2048
_VECTOR_CACHE_MAX = 8192
_NOTED_MAX = 8
_PAUSE_JOIN_S = 10.0
# An early note waits this long into a gap: a quick tool call is not an idle gap.
_EARLY_SETTLE_S = 2.0
# Rest after an embedder timeout, doubling until a batch succeeds.
_REST_S = 15 * 60.0
_REST_MAX_S = 4 * 3600.0

# Skip system roles: an archived prompt quoted back would read as user-authored text.
_SKIP_ROLES = frozenset({"system", "developer"})

# A probe carrying this marker can only be a PREFIX of the live text.
_TRUNCATION_MARKER = " ..."
_MAX_TOOL_RESULT_CHARS = 4000
_MAX_TOOL_ARGS_CHARS = 1000
_CUT_THOUGHT_DOCUMENT = "earlier turn (thinking)"
# Over-fetch so abandoned-branch turns cannot starve live hits.
_BRANCH_FILTER_OVERFETCH = 4
_BRANCH_FILTER_MAX_CANDIDATES = 256

# Bumped after every archive write in this process; recall sessions then drop their memos.
_write_generation = 0
_write_generation_lock = threading.Lock()


def _writes(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        global _write_generation
        try:
            return fn(*args, **kwargs)
        finally:
            with _write_generation_lock:
                _write_generation += 1

    return wrapper


class _RecallSession:
    __slots__ = ("generation", "lexical", "matching", "transcripts", "by_words", "focused", "later")

    def __init__(self):
        self.generation = _write_generation
        self.lexical: dict = {}
        self.matching: dict = {}
        self.transcripts: dict = {}
        self.by_words: dict = {}
        self.focused: dict = {}
        self.later: dict = {}

    def current(self) -> "_RecallSession":
        if self.generation != _write_generation:
            self.__init__()
        return self


_session: contextvars.ContextVar[Optional[_RecallSession]] = contextvars.ContextVar(
    "rag_recall_session", default = None
)


@contextmanager
def recall_session():
    if _session.get() is not None:
        yield
        return
    token = _session.set(_RecallSession())
    try:
        yield
    finally:
        _session.reset(token)


def _active_session() -> Optional[_RecallSession]:
    session = _session.get()
    return session.current() if session is not None else None


class _TranscriptIndex:
    __slots__ = ("texts", "joined", "offsets", "found")

    def __init__(self, texts: list[str]):
        self.texts = texts
        self.joined = "\0".join(texts)
        self.offsets = []
        at = 0
        for text in texts:
            self.offsets.append(at)
            at += len(text) + 1
        self.found: dict = {}

    def containing(self, probe: str) -> list[int]:
        hit = self.found.get(probe)
        if hit is not None:
            return hit
        if "\0" in probe:
            hit = [i for i, text in enumerate(self.texts) if probe in text]
        else:
            hit = []
            at = self.joined.find(probe)
            while at >= 0:
                index = bisect.bisect_right(self.offsets, at) - 1
                hit.append(index)
                if index + 1 >= len(self.offsets):
                    break
                at = self.joined.find(probe, self.offsets[index + 1])
        self.found[probe] = hit
        return hit


def _text_of(content, *, include_tool_calls: bool = False) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                continue
            # Reasoning parts also carry a "text" field; indexing them would store thinking the wire never sent.
            if part.get("type") in ("reasoning", "thinking"):
                continue
            if part.get("type") in ("text", "input_text") or "text" in part:
                parts.append(str(part.get("text") or ""))
            elif include_tool_calls and part.get("type") == "tool-call":
                for value in (part.get("toolName"), part.get("args"), part.get("result")):
                    if value in (None, "", {}, []):
                        continue
                    parts.append(value if isinstance(value, str) else json.dumps(value))
        return "\n".join(p for p in parts if p)
    return "" if content is None else str(content)


def _dropped_answer_copy(message: dict) -> str:
    """The thought of a reasoning-only reply whose answer copy was emptied for replay."""
    if message.get("role") != "assistant" or message.get("tool_calls"):
        return ""
    if message.get("content") not in ("", None):
        return ""
    reasoning = message.get("reasoning_content")
    return reasoning if isinstance(reasoning, str) else ""


def _probe_text(message: dict) -> str:
    """Must match render_turn's order: text after a tool call flushes pending calls first."""
    chunks: list[str] = []
    calls: list[str] = []
    texts: list[str] = []
    results: list[str] = []

    def flush() -> None:
        chunks.extend(part for part in calls + texts + results if part)
        calls.clear()
        texts.clear()
        results.clear()

    def rendered(value) -> list[str]:
        if isinstance(value, str):
            return [value]
        try:
            spaced = json.dumps(value, ensure_ascii = False)
            compact = json.dumps(value, ensure_ascii = False, separators = (",", ":"))
        except Exception:
            return [str(value)]
        return [spaced] if spaced == compact else [spaced, compact]

    content = message.get("content")
    if isinstance(content, str) and content and not message.get("tool_calls"):
        return content
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "tool-call":
                for value in (part.get("toolName"), part.get("args")):
                    if value not in (None, "", {}, []):
                        calls.extend(rendered(value))
                result = part.get("result")
                if result not in (None, "", {}, []):
                    results.extend(rendered(result))
            elif part.get("type") == "reasoning":
                # The wire copy has no reasoning part, so including it would never match.
                continue
            elif part.get("type") in ("text", "input_text") or "text" in part:
                if calls:
                    flush()
                texts.append(str(part.get("text") or ""))
    else:
        texts.append(_text_of(content))
    for call in message.get("tool_calls") or []:
        function = (call or {}).get("function") or {}
        for value in (function.get("name"), function.get("arguments")):
            if value:
                calls.append(str(value))
    flush()
    return "\n".join(chunks) or _dropped_answer_copy(message)


def render_turn(group: list[dict]) -> str:
    """One document per evicted turn group."""
    return _render_turn(group)[0]


def _is_direct_web_read(raw_args) -> bool:
    from core.inference.tools import _resolve_web_search_args
    try:
        arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except ValueError:
        return False
    return bool(_resolve_web_search_args(arguments)[1])


def _render_turn(group: list[dict]) -> tuple[str, str | None]:
    lines: list[str] = []
    url_reads: set[str] = set()
    clipped: dict[int, str] = {}
    for message in group:
        role = str(message.get("role") or "")
        if role in _SKIP_ROLES:
            continue
        text = _text_of(message.get("content")).strip()
        calls = message.get("tool_calls") or []
        if not text:
            text = _dropped_answer_copy(message).strip()
        if calls:
            for call in calls:
                function = (call or {}).get("function") or {}
                name = str(function.get("name") or "tool")
                raw_args = function.get("arguments")
                call_id = (call or {}).get("id")
                if name == "web_search" and call_id and _is_direct_web_read(raw_args):
                    url_reads.add(call_id)
                arguments = str(raw_args or "").strip()
                if len(arguments) > _MAX_TOOL_ARGS_CHARS:
                    arguments = arguments[:_MAX_TOOL_ARGS_CHARS] + _TRUNCATION_MARKER
                lines.append(
                    f"assistant called {name}: {arguments}"
                    if arguments
                    else f"assistant called {name}"
                )
            if text:
                lines.append(f"{role or 'assistant'}: {text}")
            continue
        if not text:
            continue
        if role == "tool":
            # A direct web read is kept whole: the tool already capped it.
            if len(text) > _MAX_TOOL_RESULT_CHARS:
                prefix = text[:_MAX_TOOL_RESULT_CHARS] + _TRUNCATION_MARKER
                if message.get("tool_call_id") in url_reads:
                    # Older builds clipped it; that copy's hash lets the full one replace it.
                    clipped[len(lines)] = f"tool result: {prefix}"
                else:
                    text = prefix
            lines.append(f"tool result: {text}")
        else:
            lines.append(f"{role or 'message'}: {text}")
    full = "\n".join(lines).strip()
    legacy = "\n".join(clipped.get(index, line) for index, line in enumerate(lines)).strip()
    # A read ending in the marker can clip to itself; retiring that copy would drop the new one.
    if not clipped or legacy == full:
        return full, None
    return full, hashlib.sha256(legacy.encode("utf-8", "ignore")).hexdigest()


def _retire_clipped_web_read(
    conn, scope: str, digest: str, legacy_hash: str | None, seats: list[int]
) -> bool:
    """Retire truncated copies only at a seat a full copy of the turn already holds."""
    if legacy_hash is None or not seats:
        return False
    held = {copy.get("archive_ordinal") for copy in store.documents_by_hash(conn, scope, digest)}
    stale = [
        copy["id"]
        for copy in store.documents_by_hash(conn, scope, legacy_hash)
        if copy.get("archive_ordinal") in held.intersection(seats)
    ]
    if stale:
        store.delete_documents(conn, stale, commit = False)
    return bool(stale)


def _archivable(group: list[dict]) -> list[dict]:
    """Drops only injected messages: a real reply can share their group."""
    if any(str(message.get("role") or "") in _SKIP_ROLES for message in group):
        return []
    kept = [message for message in group if not is_injected(message)]
    return _without_retrieval(kept)


def _retrieval_names() -> frozenset:
    try:
        from core.inference.tool_call_parser import RAG_SEARCH_TOOLS
        return frozenset(RAG_SEARCH_TOOLS)
    except Exception:  # fall back to the name this module owns
        return frozenset({"search_conversation", "search_knowledge_base"})


def _without_retrieval(group: list[dict]) -> list[dict]:
    """Drop only retrieval parts: the reply after a search must still be archived."""
    names = _retrieval_names()
    dropped_ids = set()
    out = []
    for message in group:
        calls = message.get("tool_calls") or []
        if calls:
            keep_calls = []
            for call in calls:
                function = (call or {}).get("function") or {}
                if str(function.get("name") or "") in names:
                    dropped_ids.add(str((call or {}).get("id") or ""))
                else:
                    keep_calls.append(call)
            if len(keep_calls) != len(calls):
                if not keep_calls and not _text_of(message.get("content")).strip():
                    continue
                message = {**message, "tool_calls": keep_calls}
        if str(message.get("role") or "") == "tool":
            if str(message.get("tool_call_id") or "") in dropped_ids:
                continue
        message = _without_folded_retrieval(message, dropped_ids)
        if message is None:
            continue
        out.append(message)
    return out


def _without_folded_retrieval(message: dict, dropped_ids: set):
    """Cuts only the retrieval result, so the question around it survives."""
    if str(message.get("role") or "") != "user":
        return message
    content = message.get("content")
    if isinstance(content, str):
        kept = _text_without_folded_retrieval(content, dropped_ids)
        if kept is None:
            return None
        return {**message, "content": kept}
    if not isinstance(content, list):
        return message
    parts = []
    for part in content:
        text = part.get("text") if isinstance(part, dict) and part.get("type") == "text" else None
        if not isinstance(text, str):
            parts.append(part)
            continue
        kept = _text_without_folded_retrieval(text, dropped_ids)
        if kept is None:
            continue
        parts.append({**part, "text": kept})
    if not parts:
        return None
    return {**message, "content": parts}


def _text_without_folded_retrieval(text: str, dropped_ids: set):
    if '"tool_response"' not in text:
        return text
    kept = []
    for segment in text.split("\n\n"):
        try:
            payload = json.loads(segment)
        except (ValueError, TypeError):
            kept.append(segment)
            continue
        response = payload.get("tool_response") if isinstance(payload, dict) else None
        if not isinstance(response, dict):
            kept.append(segment)
            continue
        call_id = str(response.get("tool_call_id") or "")
        if call_id and call_id in dropped_ids:
            continue
        kept.append(segment)
    if not kept:
        return None
    return "\n\n".join(kept)


def enabled() -> bool:
    """rag_available(), not RAG_AVAILABLE: the vec0 native library can be missing."""
    return bool(config.CONVERSATION_ARCHIVE) and bool(rag_db.rag_available())


def can_archive(thread_id: Optional[str]) -> bool:
    """Saved messages are the only signal: an incognito chat sends a thread_id but is not saved."""
    if not thread_id or not enabled():
        return False
    try:
        from storage import studio_db
        return bool(studio_db.chat_thread_has_messages(thread_id))
    except Exception:
        return False


def _archive_embed_max_chunks() -> int:
    raw = os.environ.get("RAG_ARCHIVE_EMBED_MAX_CHUNKS", "").strip()
    if not raw:
        return _ARCHIVE_EMBED_MAX_CHUNKS_DEFAULT
    try:
        return max(1, int(raw))
    except ValueError:
        return _ARCHIVE_EMBED_MAX_CHUNKS_DEFAULT


def _chunk_key(identity: str, text: str) -> tuple[str, str]:
    return identity, hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()


_vector_cache: "OrderedDict[tuple[str, str], object]" = OrderedDict()
_vector_cache_lock = threading.Lock()


def _cached_vectors(identity: Optional[str], texts: list[str]) -> list:
    if not identity:
        return [None] * len(texts)
    with _vector_cache_lock:
        out = []
        for text in texts:
            key = _chunk_key(identity, text)
            vector = _vector_cache.get(key)
            if vector is not None:
                _vector_cache.move_to_end(key)
            out.append(vector)
        return out


def _remember_vectors(identity: str, texts: list[str], vectors) -> None:
    global _rest_s, _UNREACHABLE
    _rest_s = 0.0
    _UNREACHABLE = False
    with _vector_cache_lock:
        for text, vector in zip(texts, vectors):
            key = _chunk_key(identity, text)
            # An (N, dim) batch row is a view that would keep the whole batch alive.
            copy = getattr(vector, "copy", None)
            _vector_cache[key] = copy() if copy is not None else vector
            _vector_cache.move_to_end(key)
        while len(_vector_cache) > _VECTOR_CACHE_MAX:
            _vector_cache.popitem(last = False)


def _turn_chunks(text: str, chunk_limit: int, count) -> list:
    """Shared with archive_turns so pre-embedded vectors match its chunks."""
    return chunk_pages(
        [Page(text = text, page_number = None, char_count = len(text))],
        max_tokens = chunk_limit,
        overlap = config.CHUNK_OVERLAP,
        count = count,
    )


def _embed_pending_chunks(
    texts: list[str],
    *,
    model_name: str,
    cancel_check: Optional[Callable[[], bool]] = None,
    expected_identity: Optional[str] = None,
    cached: Optional[list] = None,
    max_encode: Optional[int] = None,
    within: Optional[float] = None,
):
    """Partial vectors after `within` seconds, a cancel or a late failure; a failing first batch raises."""
    # The caller's cap came from `cached`; a second lookup could see a later eviction.
    vectors = list(cached) if cached is not None else _cached_vectors(expected_identity, texts)
    identity = expected_identity if any(v is not None for v in vectors) else None
    misses = [i for i, v in enumerate(vectors) if v is None]
    restarted = cancelled = False
    error = None
    k = 0
    small = within is not None and not config.is_connection_model(model_name)
    size = _QUESTION_BATCH if small else _ARCHIVE_EMBED_BATCH
    started = last = time.monotonic()
    while k < len(misses):
        if cancel_check is not None and cancel_check():
            cancelled = True
            break
        now = time.monotonic()
        # The next batch takes about as long as the last one.
        if within is not None and k and now - started + (now - last) > within:
            break
        last = now
        idx = misses[k : k + size]
        try:
            out, batch_identity = embeddings.encode_with_identity(
                [texts[i] for i in idx], model_name = model_name, normalize = True
            )
        except Exception as exc:
            # Keep finished batches, or a late timeout makes every request redo the whole pass.
            error = exc
            break
        if identity is not None and batch_identity != identity:
            if restarted:
                break
            # An ST failure swaps to llama-server for good: restart in the new space.
            logger.warning("conversation_archive.embedder_changed_mid_pass; re-embedding")
            vectors, identity, restarted, k = [None] * len(texts), None, True, 0
            # Former cache hits are re-encoded too, so the cap applies again.
            misses = list(range(len(texts) if max_encode is None else min(len(texts), max_encode)))
            continue
        identity = batch_identity
        for i, vector in zip(idx, out):
            vectors[i] = vector
        _remember_vectors(batch_identity, [texts[i] for i in idx], out)
        k += size
    prefix = []
    for vector in vectors:
        if vector is None:
            break
        prefix.append(vector)
    if error is not None and not prefix:
        raise error
    return prefix, identity or embeddings.embedding_identity(model_name), cancelled, error


# Reentrant: an unclosed gated_async_client's finalizer can take it on a thread already holding it.
_gap = threading.RLock()
_inference_depth = 0
_noted_branches: dict = {}
_prewarm_worker: Optional[threading.Thread] = None
_prewarm_stop = threading.Event()
_early_loading = threading.Event()
_gap_missed = False
_rest_s = 0.0
_rest_until = 0.0
_rested_embedder: Optional[tuple] = None
_rest_hung = False


def _embedder_in_use() -> tuple:
    return embeddings._backend, config.effective_embedding_model()


def _resting() -> bool:
    return time.monotonic() < _rest_until and _rested_embedder == _embedder_in_use()


def _rest_embedder(exc: embeddings.EmbedderTimeoutError, model: str) -> None:
    global _rest_s, _rest_until, _rested_embedder, _rest_hung
    embedder = (embeddings._backend, model)
    if embedder != _rested_embedder:
        _rest_s = 0.0
    elif time.monotonic() < _rest_until:
        _rest_hung = _rest_hung or exc.stopped
        return
    _rest_s = min(max(_REST_S, _rest_s * 2), _REST_MAX_S)
    _rested_embedder, _rest_hung = embedder, exc.stopped
    _rest_until = time.monotonic() + _rest_s
    logger.warning("conversation_archive.embedder_resting minutes=%d reason=%s", _rest_s / 60, exc)


def _rest_if_hung(exc: Exception, model: str) -> None:
    if isinstance(exc, embeddings.EmbedderTimeoutError) and exc.stopped:
        _rest_embedder(exc, model)


def note_branch(
    thread_id: Optional[str],
    messages: list[dict],
    cancel_check: Optional[Callable[[], bool]] = None,
    early: bool = False,
    evicted: Optional[tuple] = None,
) -> None:
    """``evicted``: this request's `archive_turns` arguments, for the vectors it leaves out.
    ``early``: nothing evicted yet, so only in a gap that lasts and with a cheap embedder load."""
    if not thread_id or not messages or not enabled():
        return
    from utils.account_context import current_account

    # Captured here: the worker thread would otherwise read the owner's databases.
    account = current_account()
    with _gap:
        # Else a stopped request whose stream never opened keeps its transcript.
        for key, job in list(_noted_branches.items()):
            if job[3] is not None and job[3]():
                _noted_branches.pop(key, None)
        key = (account.account_id, thread_id)
        if early and key in _noted_branches and not _noted_branches[key][4]:
            return
        previous = _noted_branches.pop(key, None)
        if previous and previous[5]:
            # Shared messages: a later step of the same reply, whose prompt has lost these turns.
            same = {id(message) for message in previous[2]}
            if any(id(message) in same for message in messages):
                evicted = ([*previous[5][0], *evicted[0]], *evicted[1:]) if evicted else previous[5]
        while len(_noted_branches) >= _NOTED_MAX:
            _noted_branches.pop(next(iter(_noted_branches), None), None)
        _noted_branches[key] = (
            account,
            thread_id,
            list(messages),
            cancel_check,
            early,
            evicted,
        )


@contextmanager
def _busy(restart: bool):
    global _inference_depth
    with _gap:
        _inference_depth += 1
    _pause_prewarm()
    try:
        yield
    finally:
        with _gap:
            _inference_depth -= 1
        if restart:
            _start_prewarm()


def inference_running():
    """Hold while llama.cpp generates."""
    return _busy(restart = True)


def inference_holders() -> int:
    return _inference_depth


def prewarm_running() -> bool:
    worker = _prewarm_worker
    return worker is not None and worker.is_alive()


def hold_inference() -> Callable[[], None]:
    """Never blocks the event loop; call the returned release exactly once."""
    global _inference_depth
    with _gap:
        _inference_depth += 1
    _prewarm_stop.set()

    def release() -> None:
        global _inference_depth
        with _gap:
            _inference_depth -= 1
        _start_prewarm()

    return release


def _pause_prewarm() -> None:
    """Bounded wait, so a wedged embedder cannot hold generation."""
    _prewarm_stop.set()
    worker = _prewarm_worker
    if worker is not None and worker.is_alive() and worker is not threading.current_thread():
        deadline = time.monotonic() + _PAUSE_JOIN_S
        while worker.is_alive() and time.monotonic() < deadline:
            if _early_loading.is_set():
                return
            worker.join(0.05)
        if worker.is_alive():
            logger.warning("conversation_archive.prewarm_pause_timed_out after=%ss", _PAUSE_JOIN_S)


def _start_prewarm() -> None:
    global _prewarm_worker, _gap_missed
    with _gap:
        if _inference_depth:
            return
        if _prewarm_worker not in (None, threading.current_thread()) and _prewarm_worker.is_alive():
            # A stopped worker may still be loading the embedder: it starts this gap's worker as it ends.
            _gap_missed = _prewarm_stop.is_set()
            return
        _gap_missed = False
        if not _noted_branches:
            return
        jobs = list(_noted_branches.values())
        _noted_branches.clear()
        _prewarm_stop.clear()
        _prewarm_worker = threading.Thread(
            target = _run_prewarm, args = (jobs,), daemon = True, name = "archive-prewarm"
        )
        _prewarm_worker.start()


def _run_prewarm(jobs: list) -> None:
    try:
        _prewarm_jobs(jobs)
    finally:
        with _gap:
            if _gap_missed:
                _start_prewarm()


def _other_work_busy() -> bool:
    """Never constructs a service; an unreadable probe counts as busy."""
    import sys

    try:
        for module, attr, probe in (
            ("core.training.training", "_training_backend", "is_training_active"),
            ("core.training.diffusion_training_service", "_service", "is_active"),
        ):
            service = getattr(sys.modules.get(module), attr, None)
            if service is not None and getattr(service, probe)():
                return True
        residency = sys.modules.get("core.inference.gpu_residency")
        if residency is not None:
            for owner in residency.MEDIA_OWNERS:
                if any(residency._media_busy(owner)):
                    return True
    except Exception:  # fail closed: skipping a warm-up costs nothing
        return True
    return False


def _gap_closed() -> bool:
    return _prewarm_stop.is_set() or _inference_depth > 0 or _other_work_busy()


def _requeue(jobs: list) -> None:
    from utils.account_context import run_as
    with _gap:
        newer = list(_noted_branches.values())
        _noted_branches.clear()
        _noted_branches.update(
            ((job[0].account_id, job[1]), job) for job in jobs if not (job[3] and job[3]())
        )
        # As if the worker had not taken the jobs: a later step keeps the turns removed before it.
        for account, *note in newer:
            run_as(account, note_branch, *note)


def _prewarm_jobs(jobs: list) -> None:
    from utils.account_context import run_as
    for index, (account, thread_id, messages, cancel_check, early, evicted) in enumerate(jobs):
        if early:
            _prewarm_stop.wait(_EARLY_SETTLE_S)
        if _gap_closed():
            _requeue(jobs[index:])
            return
        stopped = cancel_check or (lambda: False)
        if stopped():
            continue
        warm = _prewarm_thread
        if early or evicted:
            warm = functools.partial(warm, early = early, evicted = evicted)
        try:
            run_as(account, warm, thread_id, messages, stopped)
        except Exception:  # a cache warm-up is never worth a log storm
            logger.debug(
                "conversation_archive.prewarm_failed thread_id=%s", thread_id, exc_info = True
            )
        if _gap_closed():
            _requeue(jobs[index:])
            return


def _prewarm_thread(
    thread_id: str,
    messages: list[dict],
    stopped: Callable[[], bool] = lambda: False,
    early: bool = False,
    evicted: Optional[tuple] = None,
) -> None:
    if _resting() or not can_archive(thread_id):
        return
    model = config.effective_embedding_model()
    try:
        if early or not _loaded(model):
            _early_loading.set()
            try:
                # Turns wait for their vectors: with little free memory too, as a question would load it.
                warm = embeddings.warm_if_cheap(
                    model, lambda: _gap_closed() or stopped(), any_memory = not early
                )
            finally:
                _early_loading.clear()
            if not warm and (early or _gap_closed()):
                return
        _prewarm_turns(thread_id, messages, stopped, model, early, evicted)
    except embeddings.EmbedderTimeoutError as exc:
        _rest_embedder(exc, model)
    except Exception:
        if not _loaded(model):
            global _UNREACHABLE
            _UNREACHABLE = True
        raise


def _prewarm_turns(
    thread_id: str,
    messages: list[dict],
    stopped: Callable[[], bool],
    model: str,
    early: bool = False,
    evicted: Optional[tuple] = None,
) -> None:
    from core.inference.context_window import group_turns

    def wanted() -> bool:
        return not (_gap_closed() or stopped()) and can_archive(thread_id)

    if not _embedder_free():
        return
    identity = embeddings.embedding_identity(model)
    scope = store.conversation_archive_scope(thread_id)
    count = _yielding(embeddings.token_counter(model))
    chunk_limit = embeddings.chunk_tokens(model)
    conn = rag_db.get_connection()
    try:
        budget, todo, done, slow, ready = _PREWARM_MAX_CHUNKS, [], 0, 0, 0
        size = 1
        if config.is_connection_model(model):
            size = _ARCHIVE_EMBED_BATCH if evicted else _PREWARM_BATCH

        def embed(least: int) -> None:
            nonlocal todo, done, slow
            while len(todo) >= least and wanted() and _embedder_free():
                batch, todo = todo[:size], todo[size:]
                began = time.monotonic()
                done += _prewarm_batch(model, identity, batch)
                slow = slow + 1 if time.monotonic() - began > _EARLY_MAX_CHUNK_S else 0
                if early and slow == 2:
                    raise _GapClosed

        def keep() -> None:
            if evicted and wanted() and _embedder_free():
                gone, live, branch = evicted
                _archive_turns(
                    thread_id, gone, live, branch, lambda: not wanted(), vectors_only = True
                )

        # First, in the form and order `keep` looks for: a recall block or a dropped tool step changes a turn.
        left = _evicted_groups(evicted[0], evicted[2]) if evicted else ()
        for group in [*left, *group_turns(messages)]:
            if _gap_closed() or stopped() or budget <= 0:
                break
            archivable = _archivable(group)
            text = render_turn(archivable) if archivable else ""
            if not text:
                continue
            digest = hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()
            if _archived_under(conn, scope, digest, identity):
                continue
            texts = [chunk.text for chunk in _turn_chunks(text, chunk_limit, count)]
            misses = [t for t, v in zip(texts, _cached_vectors(identity, texts)) if v is None]
            todo += misses[:budget]
            budget -= len(misses)
            embed(size)
            ready += len(texts)
            if ready >= _STORE_EVERY:
                ready = 0
                keep()
        embed(1)
        keep()
    except _GapClosed:
        pass
    finally:
        conn.close()
    if done:
        logger.info("conversation_archive.prewarmed thread_id=%s chunks=%s", thread_id, done)


class _GapClosed(Exception):
    pass


class _EmbedderResting(Exception):
    pass


class _LeftToTheGap(Exception):
    pass


def _yielding(count: Callable[[str], int]) -> Callable[[str], int]:
    def call(text: str) -> int:
        if not _embedder_free():
            raise _GapClosed
        return count(text)

    return call


def _embedder_busy() -> bool:
    locks = [embeddings._backend_lock, embeddings._lock, embeddings._compute_lock]
    serve = getattr(embeddings._backend, "_serve_lock", None)
    if serve is not None:
        locks.append(serve)
    for lock in locks:
        if not lock.acquire(blocking = False):
            return True
        lock.release()
    return False


def _embedder_free() -> bool:
    """A worker queued on the embedder's locks cannot see a stop."""
    while _embedder_busy():
        if _gap_closed():
            return False
        time.sleep(0.05)
    return not _gap_closed()


def _prewarm_batch(model: str, identity: str, texts: list[str]) -> int:
    vectors, got = embeddings.encode_with_identity(texts, model_name = model, normalize = True)
    if got != identity:
        _prewarm_stop.set()
        return 0
    _remember_vectors(got, texts, vectors)
    return len(texts)


def archive_turns(
    thread_id: str,
    evicted: list[dict],
    live: Optional[list[dict]] = None,
    branch: Optional[list[dict]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    rest_later: bool = False,
    load: bool = False,
) -> int:
    """rest_later: many vectors, or all while the embedder is unloaded (unless ``load``), go to the gap worker.
    Returns how many evicted turns were newly written; idempotent by content hash."""
    if not thread_id or not evicted or not enabled():
        return 0
    if not can_archive(thread_id):
        logger.debug("conversation_archive.skipped_unpersisted_thread thread_id=%s", thread_id)
        return 0
    # Stays marked busy: another slot's stream ending must not restart the gap worker under it.
    with _busy(restart = False):
        return _archive_turns(thread_id, evicted, live, branch, cancel_check, rest_later, load = load)


def _message_key(message: dict) -> str:
    return json.dumps(message, sort_keys = True, default = str)


def _evicted_groups(
    evicted: list[dict],
    branch: Optional[list[dict]],
    superseded: Optional[list] = None,
):
    from core.inference.checkpoint import _RESTATED_RESULT
    from core.inference.context_window import group_turns

    branch = list(branch or ())
    positions = {id(message): index for index, message in enumerate(branch)}

    equal: Optional[dict[str, list[int]]] = None

    def last_equal(message: dict, before: int) -> Optional[int]:
        nonlocal equal
        if equal is None:
            equal = {}
            for position, other in enumerate(branch):
                equal.setdefault(_message_key(other), []).append(position)
        found = equal.get(_message_key(message), [])
        at = bisect.bisect_left(found, before)
        return found[at - 1] if at else None

    for group in group_turns(evicted):
        # A recap's elided exchange: the reset that wrote it already archived the original turn.
        if any(
            message.get("role") == "tool" and message.get("content") == _RESTATED_RESULT
            for message in group
        ):
            continue
        if (
            len(group) == 2
            and group[0].get("role") == "user"
            and group[1].get("role") == "assistant"
        ):
            start, end = (positions.get(id(message)) for message in group)
            if start is None or end is None or end == start + 1:
                end = last_equal(group[1], len(branch) if start is None else start)
                start = None if end is None else last_equal(group[0], end)
                if start is not None and any(
                    message.get("role") not in ("assistant", "tool")
                    for message in branch[start + 1 : end]
                ):
                    start = None
            if start is not None and end is not None and end > start + 1:
                turn = group_turns(branch[start + 1 : end + 1])[-1]
                if superseded is not None:
                    superseded.append((turn, turn[:-1]))
                yield group[:1]
                yield turn
                continue
        yield group


@_writes
def _archive_turns(
    thread_id: str,
    evicted: list[dict],
    live: Optional[list[dict]],
    branch: Optional[list[dict]],
    cancel_check: Optional[Callable[[], bool]],
    rest_later: bool = False,
    vectors_only: bool = False,
    load: bool = False,
) -> int:
    # The branch check needs the span from before _archivable drops messages.
    superseded = []
    groups = [
        (archivable, len(group))
        for group in _evicted_groups(evicted, branch, superseded)
        if (archivable := _archivable(group))
    ]
    if not groups:
        return 0
    try:
        return _archive_groups(
            thread_id, groups, live, branch, cancel_check, rest_later, vectors_only, load
        )
    finally:
        if superseded:
            _retire_superseded(thread_id, superseded, branch or live)


def _digest_of(group: list[dict]) -> Optional[str]:
    archivable = _archivable(group)
    text = _render_turn(archivable)[0] if archivable else ""
    return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest() if text else None


def _retire_superseded(thread_id: str, superseded: list, branch) -> None:
    conn = None
    try:
        # A retry sibling may share the tool exchanges and still need that copy.
        if not _transcript_positions(thread_id, branch)[1]:
            return
        conn = rag_db.get_connection()
        scope = store.conversation_archive_scope(thread_id)
        for turn, prefix in superseded:
            full, partial = _digest_of(turn), _digest_of(prefix)
            if not full or not partial or full == partial:
                continue
            copies = store.documents_by_hash(conn, scope, partial)
            if copies and store.documents_by_hash(conn, scope, full):
                store.delete_document(conn, copies[-1]["id"], commit = False)
        conn.commit()
    except Exception:  # tidying an archive is not worth a chat
        logger.debug("conversation_archive.retire_superseded_failed", exc_info = True)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _archive_groups(
    thread_id: str,
    groups: list,
    live: Optional[list[dict]],
    branch: Optional[list[dict]],
    cancel_check: Optional[Callable[[], bool]],
    rest_later: bool = False,
    vectors_only: bool = False,
    load: bool = False,
) -> int:
    """vectors_only: gives stored turns the ready vectors and stores nothing new."""
    model = config.effective_embedding_model()
    scope = store.conversation_archive_scope(thread_id)
    positions, replace_clipped = _transcript_positions(thread_id, branch or live)
    live_positions = _live_positions(live)
    seat_memo, live_memo = {}, {}
    written = 0
    # Only embedder failures fall back to keywords; a failing store would refuse those too.
    dense_failed = capped = False
    embedded = False
    embed_error = None
    conn = None
    try:
        if cancel_check is not None and cancel_check():
            return 0
        cold = rest_later and not load and not _loaded(model)
        count = None if cold else embeddings.token_counter(model)
        if vectors_only:
            count = _yielding(count)
        chunk_limit = None
        conn = rag_db.get_connection()
        expected_identity = embeddings.embedding_identity(model)

        pending, needs, snapshots = [], [], []
        max_chunks = _archive_embed_max_chunks()
        collected = skipped = 0
        waiting: list = []

        def split(group, span, digest, text, seats, budget, legacy_hash) -> bool:
            """Whether the vectors of this turn are ready."""
            nonlocal chunk_limit, collected
            if _resting():
                raise _EmbedderResting
            if chunk_limit is None:
                chunk_limit = embeddings.chunk_tokens(model)
            chunks = _turn_chunks(text, chunk_limit, count)
            if not chunks:
                return True
            hits = _cached_vectors(expected_identity, [chunk.text for chunk in chunks])
            need = sum(v is None for v in hits)
            if vectors_only and need:
                return False
            pending.append((group, span, digest, chunks, seats, budget, legacy_hash))
            needs.append(need)
            snapshots.append(hits)
            collected += need
            return not need

        for group, span in groups:
            if cancel_check is not None and cancel_check():
                return 0
            text, legacy_hash = _render_turn(group)
            if not text:
                continue
            legacy_hash = legacy_hash if replace_clipped else None
            digest = hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()
            seats = _occurrences(positions, group, seat_memo)
            budget = _write_budget(positions, seats, live_positions, group, live_memo)
            copies = store.documents_by_hash(conn, scope, digest)
            stale = _stale_document(
                conn, scope, digest, expected_identity, occurrences = budget, copies = copies
            )
            if stale is _ARCHIVED:
                # Commit here: this path may return before the write lock.
                _restamp(
                    conn,
                    scope,
                    digest,
                    seats[: max(1, budget)] if seats else seats,
                    copies = copies,
                    commit = True,
                )
                if _retire_clipped_web_read(conn, scope, digest, legacy_hash, seats):
                    conn.commit()
                if any((copy["archive_messages"] or 0) < span for copy in copies):
                    _widen_span(conn, scope, digest, span)
                continue
            if vectors_only and not copies:
                continue
            if collected >= max_chunks or len(waiting) >= _QUESTION_MAX_TURNS:
                skipped += 1
                continue
            entry = (group, span, digest, text, seats, budget, legacy_hash)
            if rest_later:
                waiting.append(entry)
            elif not split(*entry) and vectors_only:
                # The worker goes through the turns in this order.
                break
        if rest_later and (skipped or (cold and waiting)):
            raise _LeftToTheGap
        for entry in waiting:
            if cancel_check is not None and cancel_check():
                return 0
            if collected >= max_chunks:
                raise _LeftToTheGap
            split(*entry)
        if not pending:
            return 0

        if cancel_check is not None and cancel_check():
            logger.info(
                "conversation_archive.embed_cancelled_before_encode thread_id=%s groups=%s",
                thread_id,
                len(pending),
            )
            return 0

        chunk_total = sum(needs)
        if chunk_total > max_chunks or skipped:
            kept, used = [], 0
            for entry, need in zip(pending, needs):
                if kept and used + need > max_chunks:
                    break
                if need > max_chunks and not kept:
                    # An oversized first turn still goes, or it blocks the backlog forever.
                    kept.append(entry)
                    used += need
                    break
                kept.append(entry)
                used += need
            deferred = len(pending) - len(kept) + skipped
            capped = deferred > 0
            logger.info(
                "conversation_archive.embed_capped thread_id=%s groups=%s chunks=%s "
                "cap=%s deferred_groups=%s",
                thread_id,
                len(pending),
                chunk_total,
                max_chunks,
                deferred,
            )
            snapshots = snapshots[: len(kept)]
            pending = kept
            if not pending:
                return 0

        texts = [chunk.text for entry in pending for chunk in entry[3]]
        started = time.monotonic()
        logger.info(
            "conversation_archive.embed_start thread_id=%s groups=%s chunks=%s batch=%s",
            thread_id,
            len(pending),
            len(texts),
            _ARCHIVE_EMBED_BATCH,
        )
        # Identity from the encode; a concurrent embedder swap would mislabel them.
        vectors, identity, cancelled, embed_error = _embed_pending_chunks(
            texts,
            model_name = model,
            cancel_check = cancel_check,
            expected_identity = expected_identity,
            cached = [vector for hits in snapshots for vector in hits],
            max_encode = max(max_chunks, sum(needs[: len(pending)])),
            within = _QUESTION_EMBED_S if rest_later else None,
        )
        logger.info(
            "conversation_archive.embed_done thread_id=%s vectors=%s/%s cancelled=%s elapsed_ms=%s",
            thread_id,
            len(vectors),
            len(texts),
            cancelled,
            int((time.monotonic() - started) * 1000),
        )
        if not vectors:
            return 0
        embedded = True

        complete: list = []
        offset = 0
        for entry in pending:
            n = len(entry[3])
            if offset + n > len(vectors):
                break
            complete.append((entry, vectors[offset : offset + n]))
            offset += n
        if len(complete) < len(pending):
            capped = capped or rest_later
            logger.info(
                "conversation_archive.embed_partial thread_id=%s written_groups=%s/%s",
                thread_id,
                len(complete),
                len(pending),
            )

        fts_rowids = None
        for (group, span, digest, chunks, seats, budget, legacy_hash), group_vectors in complete:
            if vectors_only and cancel_check():
                break
            roles = " + ".join(
                dict.fromkeys(str(message.get("role") or "message") for message in group)
            )
            # Commit after chunks, or a failed chunk write leaves an empty 'completed' row for good.
            _write_lock = False
            try:
                conn.execute("BEGIN IMMEDIATE")
                _write_lock = True
            except Exception:
                logger.debug("conversation_archive.no_write_lock", exc_info = True)
            copies = store.documents_by_hash(conn, scope, digest)
            if vectors_only and not copies:
                # Deleted since it was looked up.
                conn.rollback()
                continue
            stale = _stale_document(conn, scope, digest, identity, occurrences = budget)
            if (
                stale is not None
                and stale is not _ARCHIVED
                and len(group_vectors)
                and store.vectors_refused(conn, len(group_vectors[0]), model, identity)
            ):
                # Its own text-only copies count as archived, or a repeat would replace one, not add.
                stale = _stale_document(
                    conn, scope, digest, rag_db.VECTORS_DROPPED + identity, occurrences = budget
                )
            if stale is _ARCHIVED:
                _restamp(conn, scope, digest, seats, copies = copies)
                if _write_lock:
                    conn.commit()
                # Widen after the commit above, as _widen_span commits on its own.
                _widen_span(conn, scope, digest, span)
                continue
            ordinal = None
            archived_at = None
            archived_rowid = None
            if stale is not None:
                # Keep position, created_at and rowid; NULL stays NULL or the oldest turn sorts last.
                previous = store.document_rewrite_identity(conn, stale) or {}
                ordinal = previous.get("archive_ordinal")
                archived_at = previous.get("created_at")
                archived_rowid = previous.get("rowid")
                if str(previous.get("embedding_model")).startswith(rag_db.VECTORS_DROPPED):
                    if fts_rowids is None:
                        fts_rowids = store.fts_rowids_by_document(conn, scope)
                    store.delete_document_by_rowids(conn, stale, fts_rowids.get(stale))
                else:
                    store.delete_document(conn, stale, commit = False)
            else:
                ordinal = (
                    seats[len(copies)]
                    if seats and len(copies) < len(seats)
                    else _fallback_ordinal(conn, scope, positions)
                )
            document_id = store.create_document(
                conn,
                scope = scope,
                thread_id = thread_id,
                filename = f"earlier turn ({roles})",
                sha256 = digest,
                status = "completed",
                embedding_model = identity,
                archive_messages = span,
                # Written even with ordering off, so toggling it leaves no ordinal holes.
                archive_ordinal = ordinal,
                created_at = archived_at,
                rowid = archived_rowid,
                commit = False,
            )
            try:
                store.add_chunks(conn, scope, document_id, chunks, group_vectors, model_name = model)
                _retire_clipped_web_read(conn, scope, digest, legacy_hash, seats)
            except Exception:
                conn.rollback()
                raise
            # Retire surplus only after the new row exists; a full restamp would renumber a pre-column row.
            _retire_surplus(conn, scope, digest, seats)
            if stale is not None:
                _restamp(conn, scope, digest, seats, skip_null = True)
            conn.commit()
            written += 1
            # Top up only if budget counts evictions, else a turn still in the prompt is copied.
            while (
                stale is not None
                and live_positions is not None
                and len(store.documents_by_hash(conn, scope, digest)) < budget
            ):
                if not _write_copy(
                    conn,
                    scope = scope,
                    thread_id = thread_id,
                    roles = roles,
                    digest = digest,
                    identity = identity,
                    group = group,
                    span = span,
                    chunks = chunks,
                    vectors = group_vectors,
                    seats = seats,
                    legacy_hash = legacy_hash,
                    model_name = model,
                ):
                    break
                _retire_surplus(conn, scope, digest, seats)
                conn.commit()
                written += 1
            if _INGEST_FAILED:
                globals()["_INGEST_FAILED"] = False
        if embed_error is not None:
            raise embed_error
    except embeddings.EmbeddingModelDownloadRequiredError as exc:
        globals()["_INGEST_FAILED"] = True
        dense_failed = True
        _log_embedder_pending(model, exc)
    except _LeftToTheGap:
        capped = True
    except _GapClosed:
        pass
    except _EmbedderResting:
        globals()["_INGEST_FAILED"] = True
        dense_failed = True
    except Exception as exc:
        globals()["_INGEST_FAILED"] = True
        dense_failed = not embedded or exc is embed_error
        _rest_if_hung(exc, model)
        logger.warning("conversation_archive.ingest_failed thread_id=%s", thread_id, exc_info = True)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    if (
        (dense_failed or capped)
        and not vectors_only
        and not (cancel_check is not None and cancel_check())
    ):
        # Without any copy, search_conversation is never offered (#16706).
        written += _archive_turns_lexically(
            thread_id,
            scope,
            groups,
            positions,
            live_positions,
            cancel_check,
            replace_clipped = replace_clipped,
        )

    # Re-check after commit: a concurrent thread delete could strand deleted content.
    if written and not can_archive(thread_id):
        logger.info("conversation_archive.thread_deleted_mid_ingest thread_id=%s", thread_id)
        delete_for_thread(thread_id)
        return 0
    return written


# Matches no embedder, so _stale_document re-embeds the copy once one works.
LEXICAL_ONLY_IDENTITY = rag_db.VECTORS_DROPPED + "none"


def _rough_token_count(text: str) -> int:
    return max(1, len(text or "") // 4)


@_writes
def _archive_turns_lexically(
    thread_id: str,
    scope: str,
    groups: list,
    positions: Optional[list[list[str]]],
    live_positions: Optional[list[list[str]]],
    cancel_check: Optional[Callable[[], bool]],
    *,
    replace_clipped: bool,
) -> int:
    """Keyword-only copies, one per evicted turn occurrence."""
    seat_memo, live_memo = {}, {}
    written = 0
    conn = None
    try:
        conn = rag_db.get_connection()
        for group, span in groups:
            if cancel_check is not None and cancel_check():
                break
            text, legacy_hash = _render_turn(group)
            if not text:
                continue
            legacy_hash = legacy_hash if replace_clipped else None
            digest = hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()
            seats = _occurrences(positions, group, seat_memo)
            budget = _write_budget(positions, seats, live_positions, group, live_memo)
            copies = store.documents_by_hash(conn, scope, digest)
            if len(copies) >= budget:
                _restamp(conn, scope, digest, seats[:budget], copies = copies, commit = True)
                if _retire_clipped_web_read(conn, scope, digest, legacy_hash, seats):
                    conn.commit()
                if any((copy["archive_messages"] or 0) < span for copy in copies):
                    _widen_span(conn, scope, digest, span)
                continue
            chunks = _turn_chunks(text, max(1, int(config.CHUNK_TOKENS)), _rough_token_count)
            if not chunks:
                continue
            roles = " + ".join(
                dict.fromkeys(str(message.get("role") or "message") for message in group)
            )
            _write_lock = False
            try:
                conn.execute("BEGIN IMMEDIATE")
                _write_lock = True
            except Exception:
                logger.debug("conversation_archive.no_write_lock", exc_info = True)
            have = len(store.documents_by_hash(conn, scope, digest))
            if have >= budget:
                if _write_lock:
                    conn.rollback()
                continue
            try:
                for n in range(have, budget):
                    ordinal = seats[n] if n < len(seats) else None
                    document_id = store.create_document(
                        conn,
                        scope = scope,
                        thread_id = thread_id,
                        filename = f"earlier turn ({roles})",
                        sha256 = digest,
                        status = "completed",
                        embedding_model = LEXICAL_ONLY_IDENTITY,
                        archive_messages = span,
                        archive_ordinal = ordinal
                        if ordinal is not None
                        else _fallback_ordinal(conn, scope, positions),
                        commit = False,
                    )
                    store.add_lexical_chunks(conn, scope, document_id, chunks)
                    _retire_clipped_web_read(conn, scope, digest, legacy_hash, seats)
            except Exception:
                conn.rollback()
                raise
            conn.commit()
            written += budget - have
        if written:
            logger.info(
                "conversation_archive.archived_without_vectors thread_id=%s turns=%s",
                thread_id,
                written,
            )
        return written
    except Exception:
        globals()["_INGEST_FAILED"] = True
        logger.warning(
            "conversation_archive.lexical_ingest_failed thread_id=%s", thread_id, exc_info = True
        )
        return written
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


_EMBEDDER_PENDING_LOGGED: set = set()


def _log_embedder_pending(model, exc: Exception) -> None:
    if model in _EMBEDDER_PENDING_LOGGED:
        return
    _EMBEDDER_PENDING_LOGGED.add(model)
    logger.info("conversation_archive.embedder_pending: %s", exc)


# Process-wide: a failed archive write means the embedder or store is failing.
_INGEST_FAILED = False
_UNREACHABLE = False


def _loaded(model: str) -> bool:
    return config.is_connection_model(model) or embeddings.backend_is_loaded(model)


def _download_pending(model: str) -> bool:
    try:
        from utils.embedding_model_settings import get_stored_download_pending
        return bool(get_stored_download_pending(model))
    except Exception:
        return False


def degraded() -> bool:
    return _INGEST_FAILED


def known_degraded() -> bool:
    """No probe: loading the embedder can take seconds."""
    return _INGEST_FAILED or _UNREACHABLE or _resting()


def reachable() -> bool:
    """Asks the embedder only if it is loaded, failed before or is still to be downloaded."""
    global _UNREACHABLE
    _UNREACHABLE = not _can_encode_and_store()
    return not _UNREACHABLE


def _can_encode_and_store() -> bool:
    if not enabled() or _resting():
        return False
    conn = None
    model = config.effective_embedding_model()
    try:
        conn = rag_db.get_connection()
        # Check WRITABLE with a real statement, rolled back: BEGIN IMMEDIATE alone passes when read-only.
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS _archive_write_probe(x)")
        finally:
            conn.rollback()
        if _loaded(model) or _UNREACHABLE or _download_pending(model):
            embeddings.embedding_identity(model)
            embeddings.token_counter(model)("")
            embeddings.encode(["x"], model_name = model, normalize = True)
        return True
    except Exception as exc:
        _rest_if_hung(exc, model)
        logger.debug("conversation_archive.unreachable", exc_info = True)
        return False
    finally:
        # Close explicitly; GC-held connections leak descriptors on rag.db.
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


_ARCHIVED = "archived"


# High cap: the branch the user returned to is older than every abandoned retry leaf.
_BRANCH_SEED_MAX_LEAVES = 512


def _walk_from(by_id: dict, parent_of: dict, leaf) -> list[dict]:
    """The rows from ``leaf`` back to the root, oldest first."""
    chain: list[dict] = []
    seen: set = set()
    current = leaf
    while current is not None and current not in seen:
        seen.add(current)
        record = by_id.get(current)
        if record is None:
            break
        chain.append(record)
        current = parent_of.get(current)
    chain.reverse()
    return chain


def _branch_seed(
    messages: list[dict],
    by_id: dict,
    parent_of: dict,
    branch,
    *,
    require_unique: bool = False,
) -> Optional[str]:
    if not branch:
        return None

    # Ordered list: with sets, an abandoned sibling with the same texts can tie and win.
    def _key(message):
        """require_unique keys on role too, or an unstored "Continue." can match an abandoned assistant reply."""
        text = _seat_text(message)
        if not text:
            return None
        return (str(message.get("role") or ""), text) if require_unique else text

    wanted = [
        key
        for key in (
            _key(message)
            for message in _as_wire(branch)
            if str(message.get("role") or "") not in ("system", "developer")
        )
        if key
    ]
    if not wanted:
        return None
    where: dict = {}
    for index, text in enumerate(wanted):
        where.setdefault(text, []).append(index)
    parents = {parent for parent in parent_of.values() if parent is not None}
    order = {message.get("id"): index for index, message in enumerate(messages)}
    leaves = sorted(
        (identifier for identifier in by_id if identifier not in parents),
        key = lambda identifier: order.get(identifier, -1),
        reverse = True,
    )
    if require_unique and len(leaves) > _BRANCH_SEED_MAX_LEAVES:
        # A capped search cannot rule out a tie with an unvisited sibling.
        return None
    best = None
    best_matched = None
    best_score = 0
    best_tied = False
    rendered: dict = {}

    def _texts_of(record: dict) -> list:
        identifier = record.get("id")
        if identifier is None:
            return [_key(m) for m in _as_wire([record])]
        if identifier not in rendered:
            rendered[identifier] = [_key(m) for m in _as_wire([record])]
        return rendered[identifier]

    for leaf in leaves[:_BRANCH_SEED_MAX_LEAVES]:
        # Gaps allowed on both sides: neither side is a subsequence of the other.
        cursor = 0
        score = 0
        last_matched = None
        for record in _walk_from(by_id, parent_of, leaf):
            for key in _texts_of(record):
                spots = where.get(key) if key else None
                if not spots:
                    continue
                index = bisect.bisect_left(spots, cursor)
                if index < len(spots):
                    cursor = spots[index] + 1
                    score += 1
                    last_matched = record.get("id")
        if score > best_score:
            best, best_score = leaf, score
            best_matched = last_matched
            best_tied = False
        elif require_unique and score == best_score and score > 0:
            # A tie on the same matched endpoint is not ambiguity.
            best_tied = best_tied or last_matched != best_matched
        if best_score >= len(wanted) and not require_unique:
            break
    if require_unique:
        return None if best_tied else best_matched
    return best


def _active_chain(
    messages: list[dict],
    branch = None,
    *,
    fallback: bool = True,
    require_unique: bool = False,
) -> list[dict]:
    if not messages:
        return []
    by_id: dict = {}
    parent_of: dict = {}
    synthesized: set = set()
    previous = None
    for message in messages:
        identifier = message.get("id")
        if identifier is None:
            continue
        by_id[identifier] = message
        parent = message.get("parentId") or message.get("parent_id")
        # Only require_unique roots a stated null parent; on the legacy path that renumbers the archive.
        stated = require_unique and ("parentId" in message or "parent_id" in message)
        if parent is None and previous is not None and not stated:
            synthesized.add(identifier)
            parent = previous
        parent_of[identifier] = parent
        previous = identifier
    if not by_id:
        return list(messages) if fallback else []
    if require_unique and synthesized:
        # Storage order is not ancestry: decline invented links between indistinguishable twins only.
        seen: set = set()
        for message in messages:
            if message.get("id") is None:
                continue
            key = (message.get("role"), _normalise_cased(_probe_text(message)))
            if key[1] and key in seen:
                return []
            seen.add(key)
    seed = _branch_seed(messages, by_id, parent_of, branch, require_unique = require_unique)
    if seed is None:
        if not fallback:
            return []
        seed = messages[-1].get("id")
    return _walk_from(by_id, parent_of, seed) or list(messages)


# JSON.stringify spelling; downstream comparisons are exact.
_EMPTY_TOOL_RESULT = '{"result":""}'


# Mirrors SERVER_SIDE_BUILTIN_TOOL_NAMES in chat-adapter.ts.
_SERVER_BUILTIN_NAMES = frozenset({"web_search", "web_fetch", "code_execution", "image_generation"})
# Mirrors SANDBOX_FILE_TOOLS and tool_loop_controller._FILE_SENTINEL_TOOLS.
_SANDBOX_TOOL_NAMES = frozenset({"python", "terminal", "edit_file"})

# Mirrors search-images.ts. re.ASCII: Python IGNORECASE folds Unicode, JS /i does not.
_SEARCH_IMAGE_ID = re.compile(r"[0-9a-f]{12}")
_SEARCH_IMAGE_SOURCE = re.compile(r"https?://", re.IGNORECASE | re.ASCII)
_SEARCH_IMAGE_TOKEN = re.compile(
    r"\n\n[ \t]*\[\[img:[0-9a-f]{12}\]\][ \t]*(?=\n\n|\n?\Z)|\[\[img:[0-9a-f]{12}\]\]"
)
# Mirrors sanitizeAssistantReplayText.
_REPLAY_AUDIO_DATA_URI = re.compile(r"data:audio/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=]+")


def _server_builtin(part: dict) -> tuple[bool, bool]:
    """Reading a provider builtin as a local call adds a phantom exchange."""
    args = part.get("args")
    args = args if isinstance(args, dict) else {}
    if str(part.get("toolName") or "").lower() not in _SERVER_BUILTIN_NAMES:
        return False, False
    google = args.get("google")
    native = isinstance(google, dict) and isinstance(google.get("native_part"), dict)
    return bool(args.get("_server_tool") is True or native), native


# Mirrors frontend predicates, which require sessionId and subject to be absent.
def _mcp_image_result(result) -> bool:
    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        return False
    images = result.get("images")
    return (
        "sessionId" not in result
        and isinstance(images, list)
        and bool(images)
        and all(
            isinstance(image, dict)
            and isinstance(image.get("data"), str)
            and isinstance(image.get("mimeType"), str)
            for image in images
        )
    )


def _search_image_entry(entry) -> bool:
    if not isinstance(entry, dict):
        return False
    return (
        isinstance(entry.get("id"), str)
        and _SEARCH_IMAGE_ID.fullmatch(entry["id"]) is not None
        and isinstance(entry.get("title"), str)
        and isinstance(entry.get("domain"), str)
        and isinstance(entry.get("source"), str)
        and _SEARCH_IMAGE_SOURCE.match(entry["source"]) is not None
        and ("subject" not in entry or isinstance(entry["subject"], str))
    )


def _search_images_result(result) -> bool:
    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        return False
    entries = result.get("webImages")
    return (
        isinstance(entries, list)
        and bool(entries)
        and all(_search_image_entry(entry) for entry in entries)
    )


def _sandbox_wrapper(result, tool_name: str) -> bool:
    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        return False
    if tool_name not in _SANDBOX_TOOL_NAMES or not isinstance(result.get("sessionId"), str):
        return False
    if not isinstance(result.get("images"), list):
        return False
    files = result.get("files")
    return files is None or (
        isinstance(files, list)
        and all(isinstance(f, dict) and isinstance(f.get("name"), str) for f in files)
    )


def _strip_search_image_tokens(text: str) -> str:
    """Frontend's code-block carve-out is skipped: nothing here writes tokens into code."""
    if "[[img:" not in text:
        return text
    return _SEARCH_IMAGE_TOKEN.sub("", text)


def _sanitised_assistant_text(text: str) -> str:
    return _REPLAY_AUDIO_DATA_URI.sub("[audio]", _strip_search_image_tokens(text))


def _sanitised_assistant_content(content):
    if isinstance(content, str):
        return _sanitised_assistant_text(content)
    if not isinstance(content, list):
        return content
    return [
        {**part, "text": _sanitised_assistant_text(part["text"])}
        if isinstance(part, dict)
        and part.get("type") not in ("reasoning", "tool-call")
        and isinstance(part.get("text"), str)
        else part
        for part in content
    ]


def _unwrapped(result, tool_name: str):
    """The adapter replays only the text inside an app wrapper."""
    if not (
        _mcp_image_result(result)
        or _search_images_result(result)
        or _sandbox_wrapper(result, tool_name)
    ):
        return None
    text = result["text"]
    return _strip_search_image_tokens(text) if _search_images_result(result) else text


def _tool_result_content(result, tool_name: str = "") -> str:
    if isinstance(result, str):
        return result if result else _EMPTY_TOOL_RESULT
    unwrapped = _unwrapped(result, tool_name)
    if unwrapped is not None:
        return unwrapped if unwrapped else _EMPTY_TOOL_RESULT
    # ensure_ascii=False matches JSON.stringify, else non-ASCII results lose their seat.
    return json.dumps(result, ensure_ascii = False, separators = (",", ":"))


def _replayable(part: dict) -> bool:
    builtin, native = _server_builtin(part)
    if builtin:
        return native
    return part.get("result") is not None


def _local_round_id(part: dict):
    """Mirrors codexLocalToolRoundId."""
    provenance = part.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("source") != "local":
        return None
    round_id = provenance.get("round_id")
    if isinstance(round_id, bool) or not isinstance(round_id, int):
        return None
    return round_id


def _flushes_local_pair(part: dict) -> bool:
    provenance = part.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("source") != "local":
        return False
    if _server_builtin(part)[0]:
        return False
    return part.get("result") is not None


def _as_wire(messages: list[dict], sanitise_assistant: bool = True) -> list[dict]:
    """Pass sanitise_assistant=False for request messages."""
    wire: list[dict] = []
    for message in messages:
        content = message.get("content")
        if content and isinstance(content, str) and not message.get("attachments"):
            if sanitise_assistant and str(message.get("role") or "") == "assistant":
                content = _sanitised_assistant_text(content)
            calls = message.get("tool_calls")
            wire.append({"role": message.get("role"), "content": content, "tool_calls": calls})
            continue
        # Stored rows keep the answer copy that the request dropped.
        content = _dropped_answer_copy(message) or with_attachments(message)
        parts = content if isinstance(content, list) else None
        # Unfiltered reasoning parts render inline and the turn matches no seat.
        if parts is not None and any(
            isinstance(part, dict) and part.get("type") == "reasoning" for part in parts
        ):
            parts = [
                part
                for part in parts
                if not (isinstance(part, dict) and part.get("type") == "reasoning")
            ]
            content = parts
        if sanitise_assistant and str(message.get("role") or "") == "assistant":
            content = _sanitised_assistant_content(content)
            parts = content if isinstance(content, list) else None
        calls = [
            part
            for part in (parts or [])
            if isinstance(part, dict) and part.get("type") == "tool-call"
        ]
        if not calls:
            wire.append(
                {
                    "role": message.get("role"),
                    "content": content,
                    "tool_calls": message.get("tool_calls"),
                }
            )
            continue
        # Mirrors chat-adapter.ts replay: parts in order, flushing pending calls when text arrives.
        pending_calls: list[dict] = []
        pending_text: list = []
        pending_round: list = [None]

        def _flush(role = message.get("role")) -> None:
            pending_round[0] = None
            if not pending_calls and not pending_text:
                return
            body: list = [
                {key: value for key, value in call.items() if key != "result"}
                for call in pending_calls
            ] + pending_text
            entry: dict = {"role": role, "content": body}
            if pending_calls:
                entry["tool_calls"] = [
                    {"id": call.get("toolCallId"), "function": {}} for call in pending_calls
                ]
            wire.append(entry)
            for call in pending_calls:
                if _server_builtin(call)[0]:
                    continue
                if "result" not in call or call.get("result") is None:
                    # Only None is absent (serializer rule); "", {} and [] are carried.
                    continue
                wire.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("toolCallId"),
                        "content": _tool_result_content(
                            call.get("result"), str(call.get("toolName") or "")
                        ),
                    }
                )
            pending_calls.clear()
            pending_text.clear()

        for part in parts:
            if isinstance(part, dict) and part.get("type") == "tool-call":
                if not _replayable(part):
                    continue
                round_id = _local_round_id(part)
                if (
                    pending_calls
                    and pending_round[0] is not None
                    and round_id is not None
                    and pending_round[0] != round_id
                ):
                    _flush()
                if round_id is not None:
                    pending_round[0] = round_id
                flush_pair = round_id is None and _flushes_local_pair(part)
                if flush_pair and pending_calls:
                    _flush()
                pending_calls.append(part)
                if flush_pair:
                    _flush()
                continue
            if pending_calls:
                _flush()
            pending_text.append(part)
        _flush()
    return wire


# Mirrors sandbox-attachments.ts, named-lines.ts and checkpoint._ATTACHMENT.
_REQUEST_ONLY_TEXT = re.compile(
    r"^(?:\[[^\n]*(?: is saved at [^\n]+ in the python tool's working directory"
    r"|: its text is below, so answer from it\. For calculations, the python tool has the file at "
    r"path = \")[^\n]*\]"
    r"|<attachment_lines name=[^\n]*>\n(?s:.*?)\n</attachment_lines>)$",
    re.MULTILINE,
)


_seat_texts: dict[tuple, str] = {}
_seat_chars = 0
_SEAT_CHARS_MAX = 8 << 20


def _seat_text(message: dict) -> str:
    global _seat_chars
    text = _probe_text(message)
    user = str(message.get("role") or "") == "user"
    key = user, len(text), hash(text)
    seat = _seat_texts.get(key)
    if seat is None:
        seat = _normalise_cased(_REQUEST_ONLY_TEXT.sub("", text) if user else text)
        _seat_chars += len(seat) + 200
        if _seat_chars > _SEAT_CHARS_MAX:
            _seat_texts.clear()
            _seat_chars = len(seat) + 200
        _seat_texts[key] = seat
    return seat


def _fallback_ordinal(conn, scope: str, positions: Optional[list[list[str]]]) -> int:
    """Max of both, as archive and transcript numbering differ; gaps are harmless."""
    return max(store.next_archive_ordinal(conn, scope), len(positions or []))


def _transcript_positions(thread_id: str, branch = None) -> tuple[Optional[list[list[str]]], bool]:
    try:
        from core.inference.context_window import group_turns
        from storage import studio_db
        messages = studio_db.list_chat_messages(thread_id)
    except Exception:
        return None, False
    if not messages:
        return None, False
    # Grouped like the evictor, so a position is a turn index comparable to ordinals.
    chain = _active_chain(messages, branch)
    single_chain = len(chain) == len(messages) and all(
        (message.get("parentId") or message.get("parent_id")) == previous.get("id")
        for previous, message in zip(chain, chain[1:])
    )
    groups = group_turns(_as_wire(chain))
    return [[_seat_text(message) for message in group] for group in groups if group], single_chain


def _occurrences(
    positions: Optional[list[list[str]]],
    group: list[dict],
    memo: Optional[dict] = None,
) -> list[int]:
    """The transcript lags the evicted group, so match prefixes; one memo per positions list."""
    if not positions or not group:
        return []
    texts = [_seat_text(message) for message in group]
    if not texts or not texts[0]:
        return []
    calls = [bool(message.get("tool_calls")) for message in group]
    spaces: dict[int, list[int]] = {}

    def _same(stored: str, live: str, is_call: bool, slot: int) -> bool:
        if not is_call:
            return stored == live

        if not live:
            return False

        if live in stored:
            return True

        # Splitting removes one space; remaining characters must fit without overlap.
        if len(stored) < len(live) - 1:
            return False

        cuts = spaces.get(slot)
        if cuts is None:
            cuts = spaces[slot] = [index for index, char in enumerate(live) if char == " "]
        if not cuts:
            return False

        left, right = 0, len(cuts)
        while left < right:
            mid = (left + right) // 2
            if live[: cuts[mid]] in stored:
                left = mid + 1
            else:
                right = mid

        prefix_stop = left
        if prefix_stop == 0:
            return False

        left, right = 0, prefix_stop
        while left < right:
            mid = (left + right) // 2
            if live[cuts[mid] + 1 :] in stored:
                right = mid
            else:
                left = mid + 1

        for index in range(left, prefix_stop):
            cut = cuts[index]
            head_at = stored.find(live[:cut])
            tail_at = stored.rfind(live[cut + 1 :])

            if tail_at >= head_at + cut:
                return True

        return False

    candidates = range(len(positions))
    # Non-call elements match exactly, so bucket by one.
    exact = next((index for index, is_call in enumerate(calls) if not is_call), None)
    if memo is not None and exact is not None:
        buckets = memo.get(exact)
        if buckets is None:
            buckets = memo[exact] = {}
            for index, position in enumerate(positions):
                if len(position) > exact:
                    buckets.setdefault(position[exact], []).append(index)
        hits = buckets.get(texts[exact], [])
        last = len(positions) - 1
        candidates = hits if hits and hits[-1] == last else [*hits, last]

    return [
        index
        for index in candidates
        for position in (positions[index],)
        if position
        # A shorter position may only match if last, or an orphan user row takes a second seat.
        and (len(position) >= len(texts) or index == len(positions) - 1)
        and all(
            _same(stored, live, is_call, slot)
            for slot, (stored, live, is_call) in enumerate(zip(position, texts, calls))
        )
    ]


def _write_copy(
    conn,
    *,
    scope: str,
    thread_id: str,
    roles: str,
    digest: str,
    identity: str,
    group: list[dict],
    span: int,
    chunks,
    vectors,
    seats: list[int],
    legacy_hash: str | None = None,
    model_name: str | None = None,
) -> bool:
    """span is the transcript size, not len(group), since archiving strips retrieval parts."""
    copies = store.documents_by_hash(conn, scope, digest)
    if not seats or len(copies) >= len(seats):
        return False
    ordinal = seats[len(copies)]
    document_id = store.create_document(
        conn,
        scope = scope,
        thread_id = thread_id,
        filename = f"earlier turn ({roles})",
        sha256 = digest,
        status = "completed",
        embedding_model = identity,
        archive_messages = span,
        archive_ordinal = ordinal,
        commit = False,
    )
    try:
        store.add_chunks(conn, scope, document_id, chunks, vectors, model_name = model_name)
        _retire_clipped_web_read(conn, scope, digest, legacy_hash, seats)
    except Exception:
        conn.rollback()
        raise
    return True


def _live_positions(live: Optional[list[dict]]) -> Optional[list[list[str]]]:
    if live is None:
        return None
    try:
        from core.inference.context_window import group_turns
    except Exception:
        return None
    positions = [
        [_seat_text(message) for message in group] for group in group_turns(_as_wire(live)) if group
    ]
    return positions or None


def _write_budget(
    positions: Optional[list[list[str]]],
    seats: list[int],
    live_positions: Optional[list[list[str]]],
    group: Optional[list[dict]] = None,
    live_memo: Optional[dict] = None,
) -> int:
    if not seats:
        return 1
    if not live_positions or not positions:
        return len(seats)
    live = len(_occurrences(live_positions, group, live_memo)) if group else 0
    return max(len(seats) - live, 1)


def _retire_surplus(
    conn,
    scope: str,
    digest: str,
    seats: list[int],
    *,
    rows = None,
) -> bool:
    if not seats:
        return False
    try:
        copies = rows if rows is not None else store.documents_by_hash(conn, scope, digest)
        surplus = copies[len(seats) :]
        for copy in surplus:
            store.delete_document(conn, copy["id"], commit = False)
        return bool(surplus)
    except Exception:  # tidying an archive is not worth a chat
        logger.debug("conversation_archive.retire_surplus_failed", exc_info = True)
        return False


@_writes
def _restamp(
    conn,
    scope: str,
    digest: str,
    seats: list[int],
    *,
    copies = None,
    commit: bool = False,
    skip_null: bool = False,
) -> None:
    """Must run from both already-archived paths, not only the write-lock one."""
    if not seats:
        return
    try:
        rows = copies if copies is not None else store.documents_by_hash(conn, scope, digest)
        moved = False
        for seat, copy in zip(seats, rows):
            if skip_null and copy.get("archive_ordinal") is None:
                # Pre-column rows stay unnumbered, or the oldest statement is shown as the latest.
                continue
            if copy.get("archive_ordinal") != seat:
                store.set_archive_ordinal(conn, copy["id"], seat)
                moved = True
        moved = _retire_surplus(conn, scope, digest, seats, rows = rows) or moved
        if moved and commit:
            conn.commit()
    except Exception:  # ordering an old archive is not worth a chat
        logger.debug("conversation_archive.restamp_failed", exc_info = True)


def _stale_document(
    conn,
    scope: str,
    digest: str,
    identity: str,
    *,
    occurrences: int = 1,
    copies: Optional[list[dict]] = None,
):
    if copies is None:
        copies = store.documents_by_hash(conn, scope, digest)
    if not copies:
        return None
    for copy in copies:
        if not config.embedding_identity_matches(copy.get("embedding_model"), identity):
            return copy["id"]
    return _ARCHIVED if len(copies) >= max(1, occurrences) else None


def _archived_under(
    conn,
    scope: str,
    digest: str,
    identity: str,
    *,
    occurrences: int = 1,
) -> bool:
    return _stale_document(conn, scope, digest, identity, occurrences = occurrences) is _ARCHIVED


@_writes
def _widen_span(conn, scope: str, digest: str, span: int) -> None:
    """Only widens: a stored window is a maximum, so a longer span matches the shorter turn."""
    try:
        conn.execute(
            "UPDATE documents SET archive_messages = ? "
            "WHERE scope = ? AND sha256 = ? "
            "AND (archive_messages IS NULL OR archive_messages < ?)",
            (int(span), scope, digest, int(span)),
        )
        conn.commit()
    except Exception:
        logger.debug("conversation_archive.widen_span_failed", exc_info = True)


def has_archive(thread_id: str) -> bool:
    if not thread_id or not enabled():
        return False
    conn = None
    try:
        conn = rag_db.get_connection()
        row = conn.execute(
            "SELECT 1 FROM documents WHERE scope=? LIMIT 1",
            (store.conversation_archive_scope(thread_id),),
        ).fetchone()
        return row is not None
    except Exception:
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _normalise(text: str) -> str:
    """Keeps case so a case-only edit retires the stale copy; leading space is trimmed too."""
    return (text or "").strip()


def _normalise_cased(text: str) -> str:
    return " ".join((text or "").split())


def _live_transcript(thread_id: str) -> Optional[list[str]]:
    """None means no saved transcript, so the caller does not filter."""
    try:
        from storage import studio_db
        messages = studio_db.list_chat_messages(thread_id)
    except Exception:
        return None
    if not messages:
        return None
    texts = [_normalise(_probe_text(message)) for message in _as_wire(messages)]
    return [text for text in texts if text] or None


def branch_message_texts(
    messages: Optional[list[dict]], roles: Optional[tuple[str, ...]] = None
) -> Optional[list[str]]:
    """Built from the request, since the stored DAG keeps abandoned siblings."""
    if roles:
        messages = [
            message for message in (messages or []) if str(message.get("role") or "") in roles
        ]
    if not messages:
        return None
    texts = [_normalise(_probe_text(message)) for message in messages]
    return [text for text in texts if text] or None


def message_text(content) -> str:
    return _normalise(_probe_text({"content": content}))


def content_on_branch(content, transcript: Optional[list[str]]) -> bool:
    if not transcript:
        return True
    text = _normalise(_probe_text({"content": content}))
    return not text or any(text in message for message in transcript)


_ROLE_PREFIX = re.compile(
    r"^(?:user|assistant|system|developer|tool result|message):\s*", re.IGNORECASE
)
_TOOL_CALL_PREFIX = re.compile(r"^assistant called (?:[^:\n]+:\s*)?", re.IGNORECASE)
# Name captured: a retry that changed only the tool must not match.
_TOOL_CALL_NAME = re.compile(r"^assistant called ([^:\n]+):\s*", re.IGNORECASE)
# Between probes of one message only a stripped label may sit; other text is unseen content.
_GAP_IS_LABEL = re.compile(
    r"^\s*(?:(?:user|assistant|system|developer|tool result|message):"
    r"|assistant called (?:[^:\n]+:)?)?\s*$",
    re.IGNORECASE,
)


def _probes_for(text: str) -> list[str]:
    probes = []
    for line in (text or "").splitlines():
        without_role = _ROLE_PREFIX.sub("", line)
        named = _TOOL_CALL_NAME.match(without_role.strip())
        if named:
            # 'tool' is render_turn's fallback for nameless calls, so it is not probed.
            name = _normalise(named.group(1))
            if name and name != "tool":
                probes.append(name)
        stripped = _normalise(_TOOL_CALL_PREFIX.sub("", without_role))
        # Keyed off the truncation marker, since long tool results span many lines.
        if stripped.endswith(_TRUNCATION_MARKER.strip()):
            stripped = stripped[: -len(_TRUNCATION_MARKER.strip())].strip()
        probes.append(stripped)
    return [probe for probe in probes if probe]


def _probe_entries(text: str) -> list[tuple[str, bool]]:
    entries = []
    for line in (text or "").splitlines():
        without_role = _ROLE_PREFIX.sub("", line)
        is_call = bool(_TOOL_CALL_PREFIX.match(without_role.strip()))
        named = _TOOL_CALL_NAME.match(without_role.strip())
        if named:
            name = _normalise(named.group(1))
            if name and name != "tool":
                entries.append((name, True))
        stripped = _normalise(_TOOL_CALL_PREFIX.sub("", without_role))
        truncated = stripped.endswith(_TRUNCATION_MARKER.strip())
        if truncated:
            stripped = stripped[: -len(_TRUNCATION_MARKER.strip())].strip()
        if stripped:
            entries.append((stripped, truncated or is_call))
        elif truncated and entries:
            # Cut on a line boundary: the marker is its own line, so flag the previous one as truncated.
            entries[-1] = (entries[-1][0], True)
    return entries


def _on_live_branch(text: str, transcript: Optional[list[str]]) -> bool:
    probes = _probes_for(text)
    if not probes or not transcript:
        return False
    window = len(probes)
    return any(
        _probes_match_from(probes, transcript, start, window) for start in range(len(transcript))
    )


def _scan_probes(
    entries: list[tuple[str, bool]], messages: list[str], start: int, last: int
) -> Optional[tuple[int, int, int, bool, int]]:
    index = start
    cursor = 0
    opened_at = None
    opened_index = None
    partial = False
    fresh = False
    for probe, partial_ok in entries:
        while index < last:
            found = messages[index].find(probe, cursor)
            if found >= 0:
                # A message stepped into must match from char 0, except tool calls (stored structured).
                if fresh and found != 0 and not partial_ok:
                    return None
                # Reject text inserted between probes, unless it is a stripped render_turn label.
                if (
                    not fresh
                    and cursor
                    and not (partial or partial_ok)
                    and not _GAP_IS_LABEL.match(messages[index][cursor:found])
                ):
                    return None
                if opened_at is None:
                    opened_at = 0 if partial_ok else found
                    opened_index = index
                cursor = found + len(probe)
                partial = partial_ok
                fresh = False
                break
            # Text left over in a message the run entered was added by an edit.
            if cursor and not partial and cursor < len(messages[index]):
                return None
            index += 1
            cursor = 0
            partial = False
            fresh = True
        else:
            return None
    return (
        index,
        cursor,
        (opened_at or 0),
        partial,
        (opened_index if opened_index is not None else start),
    )


def _probes_match_from(probes: list[str], messages: list[str], start: int, window: int) -> bool:
    return (
        _scan_probes(
            [(probe, True) for probe in probes],
            messages,
            start,
            min(len(messages), start + window),
        )
        is not None
    )


def _rendered_message_count(rows) -> int:
    total = 0
    for row in rows:
        for line in (row["text"] or "").splitlines():
            stripped = line.strip()
            if _ROLE_PREFIX.match(stripped) or _TOOL_CALL_PREFIX.match(stripped):
                total += 1
    return total


def _join_web_read_chunks(rows) -> str | None:
    if len(rows) < 2:
        return None
    if rows[0]["page_char_start"] != 0 or not (rows[0]["text"] or "").startswith(
        "assistant called "
    ):
        return None
    parts = []
    previous_start = previous_end = 0
    previous_text = ""
    for row in rows:
        text = row["text"]
        start, end = row["page_char_start"], row["page_char_end"]
        if (
            not text
            or start is None
            or end is None
            or not previous_start <= start < end
            or end <= previous_end
            or len(text) != end - start
        ):
            return None
        overlap = max(0, previous_end - start)
        if overlap and previous_text[-overlap:] != text[:overlap]:
            return None
        if start > previous_end:
            parts.append("\n")
        parts.append(text[overlap:])
        previous_start, previous_end, previous_text = start, end, text
    joined = "".join(parts)
    call_headers = joined.split("\ntool result: ", 1)[0]
    # Display arguments can be truncated, and a batch can hold several calls.
    if any(line.startswith("assistant called web_search: ") for line in call_headers.splitlines()):
        return joined
    return None


def _document_on_live_branch(
    conn,
    document_id: str,
    transcript: list[str],
    cache: dict,
    index: Optional[_TranscriptIndex] = None,
) -> bool:
    if document_id in cache:
        return cache[document_id]
    try:
        rows = conn.execute(
            "SELECT text, page_char_start, page_char_end FROM chunks "
            "WHERE document_id = ? ORDER BY chunk_index ASC",
            (document_id,),
        ).fetchall()
        row = conn.execute(
            "SELECT archive_messages, filename FROM documents WHERE id = ?", (document_id,)
        ).fetchone()
        message_count = row["archive_messages"] if row else None
        if row is not None and row["filename"] == _CUT_THOUGHT_DOCUMENT:
            # A cut thought is this thread's own, though not in the branch text, which drops reasoning.
            cache[document_id] = True
            return True
    except Exception:
        cache[document_id] = True
        return True
    # Chunks matched one by one can skip a paragraph inserted between them.
    full_read = _join_web_read_chunks(rows)
    candidate = rows if full_read is None else [{"text": full_read}]
    cache[document_id] = _document_matches_one_run(candidate, transcript, message_count, index)
    return cache[document_id]


def _document_matches_one_run(
    rows,
    transcript: Optional[list[str]],
    message_count: Optional[int] = None,
    index: Optional[_TranscriptIndex] = None,
) -> bool:
    if not rows or not transcript:
        return False
    probe_lists = [_probe_entries(row["text"]) for row in rows]
    if any(not probes for probes in probe_lists):
        return False
    # Bound by source messages, not lines; label count is for older documents.
    window = (
        int(message_count)
        if message_count
        else (_rendered_message_count(rows) or sum(len(probes) for probes in probe_lists))
    )

    def _one_run_from(start: int) -> bool:
        last = min(len(transcript), start + window)
        position = start
        cursor = 0
        opened_at = None
        partial_tail = False
        # A chunk may restart where the previous opened, not earlier: overlap can hold a short message.
        floor = start
        for probes in probe_lists:
            found = None
            for candidate in range(position, floor - 1, -1):
                found = _scan_probes(probes, transcript, candidate, last)
                if found is not None:
                    break
            if found is None:
                return False
            position, cursor, chunk_opened_at, partial_tail, floor = found
            # Only place that sees an edit prepending to the turn's first message.
            if opened_at is None:
                opened_at = chunk_opened_at
        # The turn must cover its messages end to end, or an appended correction leaves it eligible.
        if opened_at:
            return False
        return partial_tail or cursor >= len(transcript[position])

    # A run must open inside its window, so only starts within one window before a first-probe holder succeed.
    first = probe_lists[0][0][0]
    if index is not None and index.texts is transcript:
        holders = index.containing(first)
    else:
        holders = [i for i, text in enumerate(transcript) if first in text]
    starts = []
    previous = -1
    for holder in holders:
        starts.extend(range(max(previous + 1, holder - window + 1), holder + 1))
        previous = holder
    return any(_one_run_from(start) for start in starts)


def _order_key(ordinal, created_at, document_rowid, chunk_index) -> tuple:
    created = created_at or ""
    rowid = document_rowid or 0
    index = chunk_index or 0
    if ordinal is None:
        return (0, 0, created, rowid, index)
    return (1, int(ordinal), created, rowid, index)


def _conversation_order(row) -> tuple:
    """NULL ordinals sort first; coarse clocks tie created_at, so rowid follows it."""
    if row is None:
        return (2, 0, "", 0, 0)
    return _order_key(
        tool._row_value(row, "archive_ordinal"),
        tool._row_value(row, "created_at"),
        tool._row_value(row, "document_rowid"),
        tool._row_value(row, "chunk_index"),
    )


def _above_floor(hits: list, min_dense_score: float) -> list:
    if min_dense_score <= 0:
        return hits
    return [hit for hit in hits if hit.dense_score is None or hit.dense_score >= min_dense_score]


def _ends_first_within_ties(conn, hits: list) -> list:
    """Alternates newest and oldest in ties; newest-first alone loses the original value."""
    if not config.CONVERSATION_QUERY_FOCUS:
        return hits
    if len(hits) < 2:
        return hits
    if len({hit.lexical_score for hit in hits}) == len(hits):
        return hits
    try:
        rows = store.chunks_by_id(conn, [hit.chunk_id for hit in hits])
    except Exception:  # ordering must never break a recall
        return hits
    ordered: list = []
    run: list = []

    def _flush():
        if not run:
            return
        by_time = sorted(run, key = lambda hit: _conversation_order(rows.get(hit.chunk_id)))
        while by_time:
            ordered.append(by_time.pop())
            if by_time:
                ordered.append(by_time.pop(0))

    for hit in hits:
        if run and run[-1].lexical_score != hit.lexical_score:
            _flush()
            run = []
        run.append(hit)
    _flush()
    return ordered


def _lexical_pass(
    conn,
    scope: str,
    query: str,
    model,
    k: int,
    expression,
    *,
    newest_first: bool = False,
    oldest_first: bool = False,
) -> list:
    session = _active_session()
    if session is None:
        return _lexical_pass_uncached(
            conn,
            scope,
            query,
            model,
            k,
            expression,
            newest_first = newest_first,
            oldest_first = oldest_first,
        )
    key = (scope, query, k, expression, newest_first, oldest_first)
    hits = session.lexical.get(key)
    if hits is None:
        hits = session.lexical[key] = _lexical_pass_uncached(
            conn,
            scope,
            query,
            model,
            k,
            expression,
            newest_first = newest_first,
            oldest_first = oldest_first,
        )
    # Callers re-rank and refill these lists; hand out copies.
    return [dataclasses.replace(hit) for hit in hits]


def _lexical_pass_uncached(
    conn,
    scope: str,
    query: str,
    model,
    k: int,
    expression,
    *,
    newest_first: bool = False,
    oldest_first: bool = False,
) -> list:
    if newest_first or oldest_first:
        return _ends_first_within_ties(
            conn,
            retrieval.retrieve_lexical(
                conn,
                scope,
                query,
                k,
                match_query = expression,
                newest_first = newest_first,
                oldest_first = oldest_first,
            ),
        )
    return _ends_first_within_ties(
        conn,
        retrieval.retrieve_hybrid(
            conn,
            scope,
            query,
            k = k,
            model_name = model,
            mode = "lexical",
            lexical_query = expression,
        ),
    )


def _both_ends(oldest: list, newest: list) -> list:
    seen = {hit.chunk_id for hit in oldest}
    return oldest + [hit for hit in newest if hit.chunk_id not in seen]


def _lexical_matching_ids(conn, chunk_ids: list, expression) -> set:
    session = _active_session()
    if session is None:
        return store.lexical_matching_ids(conn, chunk_ids, expression)
    key = (tuple(chunk_ids), expression)
    found = session.matching.get(key)
    if found is None:
        found = session.matching[key] = frozenset(
            store.lexical_matching_ids(conn, chunk_ids, expression)
        )
    return set(found)


def _focused_lexical(conn, scope: str, query: str, model, fetch: int) -> list:
    expressions = (
        store.conversation_match_queries(query) if config.CONVERSATION_QUERY_FOCUS else [None]
    )
    # Only the kill switch takes the plain path; a single-identifier query needs two-ended fetch.
    if not expressions or expressions[0] is None:
        return _lexical_pass(conn, scope, query, model, fetch, None)
    # Fetch to the filter bound, not fetch, or ineligible chunks can fill the rank pass.
    depth = max(fetch, _BRANCH_FILTER_MAX_CANDIDATES)
    session = _active_session()
    if session is None:
        return _ranked_lexical(conn, scope, query, model, depth, expressions)
    key = (scope, query, depth)
    hits = session.focused.get(key)
    if hits is None:
        hits = session.focused[key] = _ranked_lexical(conn, scope, query, model, depth, expressions)
    return [dataclasses.replace(hit) for hit in hits]


def _ranked_lexical(conn, scope: str, query: str, model, depth: int, expressions: list) -> list:
    # Fetch both ends: SQLite returns ties in rowid order, so LIMIT hides the newest.
    _newest_half = _BRANCH_FILTER_MAX_CANDIDATES // 2
    strict = _ends_first_within_ties(
        conn,
        _both_ends(
            _lexical_pass(
                conn,
                scope,
                query,
                model,
                _BRANCH_FILTER_MAX_CANDIDATES - _newest_half,
                expressions[0],
                oldest_first = True,
            ),
            _lexical_pass(
                conn, scope, query, model, _newest_half, expressions[0], newest_first = True
            ),
        ),
    )
    if len(expressions) < 2:
        return strict
    _loose_newest = depth // 2
    loose = _ends_first_within_ties(
        conn,
        _both_ends(
            _lexical_pass(
                conn,
                scope,
                query,
                model,
                depth - _loose_newest,
                expressions[-1],
                oldest_first = True,
            ),
            _lexical_pass(
                conn, scope, query, model, _loose_newest, expressions[-1], newest_first = True
            ),
        ),
    )
    # Ask the index for eligibility: the strict pass is capped and arbitrarily ordered.
    eligible = {hit.chunk_id for hit in strict}
    try:
        eligible |= _lexical_matching_ids(conn, [hit.chunk_id for hit in loose], expressions[0])
    except Exception:
        logger.warning("conversation_archive.eligibility_probe_failed", exc_info = True)
    ranked = [hit for hit in loose if hit.chunk_id in eligible]
    already = {hit.chunk_id for hit in ranked}
    ranked += [hit for hit in strict if hit.chunk_id not in already]
    already |= {hit.chunk_id for hit in strict}
    ranked += [hit for hit in loose if hit.chunk_id not in already]
    return ranked


def _recall_transcript(branch_messages, thread_id: str):
    session = _active_session()
    if session is None:
        transcript = branch_message_texts(branch_messages) or _live_transcript(thread_id)
        return transcript, (_TranscriptIndex(transcript) if transcript else None), {}
    # Keyed on message identity: the session holds the messages, so ids stay theirs.
    key = (tuple(map(id, branch_messages or ())), thread_id)
    entry = session.transcripts.get(key)
    if entry is None:
        transcript = branch_message_texts(branch_messages) or _live_transcript(thread_id)
        entry = session.transcripts[key] = (
            transcript,
            _TranscriptIndex(transcript) if transcript else None,
            {},
            list(branch_messages or ()),
        )
    return entry[0], entry[1], entry[2]


# Beside a found turn, before its weaker matches: they may correct it.
_LATER_TURNS = 2
# And this many where the passages leave room.
_LATER_TURNS_IN_FREE_ROOM = 20
_LATER_READ = 64


def _asks_by_words(conn, scope: str, query: str, on_branch) -> bool:
    """Whether the words of the question find its turns: then every place is for them.

    It names an identifier or several facts, or one turn holds most of its words."""
    if store.conversation_identifiers(query):
        return True
    words = _question_words(query)
    left_behind: set = set()
    while True:
        document, good = _good_parts(conn, scope, words, left_behind)
        if not good:
            return _several_answer(conn, scope, words, on_branch, left_behind)
        if any(on_branch(document[chunk_id]) for chunk_id in good):
            return True
        left_behind |= good


def _has_vectors(conn, scope: str, model: str) -> bool:
    identity = embeddings.embedding_identity(model)
    return any(
        name is None or config.embedding_identity_matches(name, identity)
        for name in store.embedding_models(conn, scope)
    )


def _give_vectors(conn, thread_id: str, scope: str, model: str) -> bool:
    from utils.account_context import current_account

    with _gap:
        job = _noted_branches.get((current_account().account_id, thread_id))
    evicted = job and job[5]
    if not evicted or _resting():
        return False
    many = sum(message.get("role") == "user" for message in evicted[0]) > _QUESTION_MAX_TURNS
    if many and not _has_vectors(conn, scope, model):
        return False
    archive_turns(thread_id, *evicted, job[3], rest_later = True, load = True)
    if not _loaded(model) and not known_degraded() and _has_vectors(conn, scope, model):
        # Nothing was embedded here: the vectors from earlier are searched.
        try:
            embeddings.warm(model)
        except Exception as exc:
            _rest_if_hung(exc, model)
            logger.debug("conversation_archive.load_failed", exc_info = True)
    return True


def _candidates(
    conn,
    scope: str,
    query: str,
    model,
    fetch: int,
    thread_id: str,
    by_words: bool = False,
) -> list:
    """Matches by words and by meaning in turn: in a long chat some turn always shares a word."""
    lexical = _focused_lexical(conn, scope, query, model, fetch)[:fetch]
    dense: list = []
    more: list = []
    # Without a compaction a question waits for the embedder only if words miss the turn, few turns
    # share a word, and vectors exist.
    few = len(lexical) < fetch
    if (_loaded(model) and (few or not by_words)) or (
        few and not by_words and _has_vectors(conn, scope, model)
    ):
        try:
            if not (_rest_hung and _resting()):
                dense = retrieval.retrieve_hybrid(
                    conn, scope, query, k = fetch, model_name = model, mode = "dense"
                )
        except embeddings.EmbeddingModelDownloadRequiredError as exc:
            _log_embedder_pending(model, exc)
        except Exception as exc:
            _rest_if_hung(exc, model)
            logger.warning(
                "conversation_archive.dense_unavailable thread_id=%s", thread_id, exc_info = True
            )
    if len({hit.chunk_id for hit in lexical + dense}) < fetch:
        more = retrieval.retrieve_hybrid(
            conn, scope, query, k = fetch, model_name = model, mode = "lexical"
        )
    if by_words:
        ranked = lexical + dense
    else:
        ranked = [hit for pair in itertools.zip_longest(lexical, dense) for hit in pair if hit]
    hits: dict = {}
    for hit in ranked + more:
        held = hits.setdefault(hit.chunk_id, hit)
        if held.dense_score is None and not by_words:
            held.dense_score = hit.dense_score
    return list(hits.values())[:fetch]


def _what_came_after(conn, scope: str, query: str, best, model, on_branch) -> dict:
    """The later turns most like the best match by meaning: a correction seldom repeats the question's words."""
    if best.dense_score is None:
        return {}
    row = store.chunks_by_id(conn, [best.chunk_id]).get(best.chunk_id)
    vector = row and store.chunk_vector(conn, scope, best.chunk_id)
    if not vector:
        return {}
    near = store.search_dense(
        conn,
        scope,
        vector,
        _BRANCH_FILTER_MAX_CANDIDATES,
        # Remembered from the search by meaning: nothing is embedded or probed again.
        embedding_model = retrieval._query_vector(query, model)[1],
    )
    found: dict = {}
    for start in range(0, len(near), _LATER_READ):
        some = near[start : start + _LATER_READ]
        rows = store.chunks_by_id(conn, [chunk_id for chunk_id, _ in some])
        for chunk_id, score in some:
            later = rows.get(chunk_id)
            if (
                later
                and later["document_id"] != row["document_id"]
                and _conversation_order(later) > _conversation_order(row)
                and on_branch(later["document_id"])
            ):
                found[chunk_id] = retrieval.Hit(chunk_id, score, dense_score = score), later
                if len(found) == _LATER_TURNS_IN_FREE_ROOM:
                    return found
    return found


def _no_longer_than(plain: list, best, later: list, hits: list, size) -> tuple[list, list]:
    """What fits where words alone would show ``plain``: the best match by meaning and the best by words,
    then the later turns, then the others. Room that is left goes to more later turns: most are short.

    Also the later turns that the best match names, where that room holds a line for them."""
    room = size(plain)
    kept: dict = {}

    def keep(
        some: list,
        most: int,
        named = (),
    ) -> None:
        for hit in some:
            if len(kept) == most:
                return
            if hit.chunk_id not in kept and size([*kept.values(), hit], named) <= room:
                kept[hit.chunk_id] = hit

    # Less like the best match than that is like the question: no more than a chance match.
    near = [hit for hit in later[:_LATER_TURNS] if hit.dense_score >= (best.dense_score or 0.0)]
    keep([best, plain[0], *near, *hits, *plain], len(plain) + 1)
    if size(list(kept.values()), near) > room:
        near = []
    keep(later, len(plain) + 1 + len(later), near)
    # One passage alone may be the old statement, and a later question drops it.
    return (plain, []) if len(kept) < min(2, len(plain)) else (list(kept.values()), near)


LATER_RECALL_PREFIX = "conv_recall_later_"
# Enough of a later question's words (rare ones weigh more) to beat chance, which grows with the chat.
_LATER_SHARE = 0.6
_LATER_WORDS = 2
_LATER_CHANCE = 3.33
_SEVERAL_SHARE = 0.5
_SEVERAL_CHANCE = 3.0
# Chinese and Japanese put no spaces between words: pairs of characters stand for them.
_UNSPACED_RUN = re.compile(f"({KANA_OR_HAN.pattern}+)")
# Japanese writes its endings and particles in hiragana.
_HIRAGANA = re.compile("[\u3041-\u309f\u30fc]+")
_PAIR_WEIGHT = 0.5
_LATER_SHARE_LESS = 0.1
_SEVERAL_SHARE_LESS = 0.05


def _words_or_pairs(text: str) -> list[str]:
    words = store.words(text)
    if text.isascii() or not _UNSPACED_RUN.search(text):
        return words
    found = []
    for word in words:
        for n, run in enumerate(_UNSPACED_RUN.split(word)):
            if n % 2:
                found += [run[at : at + 2] for at in range(max(1, len(run) - 1))]
            elif run:
                found.append(run)
    return found


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


_WORD_PARTS_MAX = 4
_word_parts: "OrderedDict[tuple[str, str], tuple]" = OrderedDict()
_word_parts_lock = threading.Lock()


def _parts_by_word(conn, scope: str) -> tuple[list, dict]:
    """([(chunk id, document id), None where one is gone], {word: places in it}), under ``_word_parts_lock``."""
    key = (str(rag_db.rag_db_path()), scope)
    epoch = vec_cache.read_epoch(conn, scope)
    seen, parts, places = _word_parts.pop(key, (None, [], {}))
    if epoch is None or seen != epoch:
        # Later requests write turns again with their vectors: only those are read again.
        now = dict(conn.execute("SELECT id, rowid FROM chunks WHERE scope=?", (scope,)).fetchall())
        parts = [part if part and part[0] in now else None for part in parts]
        if len(parts) > 2 * len(now):
            parts, places = [], {}
        for part in parts:
            if part:
                del now[part[0]]
        rows = conn.execute(
            "SELECT id, document_id, text FROM chunks WHERE scope=? AND rowid>=? ORDER BY rowid",
            (scope, min(now.values(), default = 1 << 62)),
        )
        for row in rows:
            if row["id"] not in now:
                continue
            for word in set(_words_or_pairs(row["text"])):
                if word in places:
                    places[word].append(len(parts))
                else:
                    places[word] = array("I", (len(parts),))
            parts.append((row["id"], row["document_id"]))
    if epoch is not None:
        _word_parts[key] = epoch, parts, places
        while len(_word_parts) > _WORD_PARTS_MAX:
            _word_parts.popitem(last = False)
    return parts, places


def _good_parts(
    conn,
    scope: str,
    words: list[str],
    left_behind = frozenset(),
) -> tuple[dict, set]:
    with _word_parts_lock:
        parts, places = _parts_by_word(conn, scope)
        if left_behind:
            parts = [None if part and part[0] in left_behind else part for part in parts]
        found = {}
        total = len(parts) - parts.count(None)
        for word in words:
            found[word] = places.get(word, ())
            if len(word) > 2 and word + "s" in places:
                found[word] = {*found[word], *places[word + "s"]}
            if total < len(parts):
                found[word] = {at for at in found[word] if parts[at]}
        rare = {w: math.log((total + 1) / (len(at) + 0.5)) for w, at in found.items()}
        pairs = [word for word in words if _UNSPACED_RUN.match(word)]
        for word in pairs:
            rare[word] *= _PAIR_WEIGHT
        left = sum(rare.values())
        share = _LATER_SHARE * left - _LATER_SHARE_LESS * sum(rare[word] for word in pairs)
        enough = max(share, left / 2 + math.log(total or 1) - _LATER_CHANCE)
        weight, held = {}, Counter()
        for word in sorted(words, key = rare.get, reverse = True):
            if left >= enough:
                holders = found[word]
            else:
                weight = {at: sum_ for at, sum_ in weight.items() if sum_ + left >= enough - 1e-9}
                if not weight:
                    break
                holders = weight.keys() & found[word]
            for at in holders:
                weight[at] = weight.get(at, 0.0) + rare[word]
            held.update(holders)
            left -= rare[word]
        good = {
            at for at, sum_ in weight.items() if held[at] >= _LATER_WORDS and sum_ >= enough > 0
        }
        return (dict(filter(None, parts)), {parts[at][0] for at in good}) if good else ({}, good)


def _question_words(query: str) -> list[str]:
    read = dict.fromkeys(_words_or_pairs(query))
    asked = [
        word
        for word in read
        if word not in store._ARCHIVE_STOPWORDS and not _HIRAGANA.fullmatch(word)
    ]
    words = list(dict.fromkeys(map(_singular, asked)))
    # Three characters and nothing else are one word.
    one = (
        len(read) == len(words) == 2
        and _UNSPACED_RUN.match(words[0])
        and words[0][1:] == words[1][:1]
    )
    return words[:1] if one else words


def _several_answer(
    conn,
    scope: str,
    words: list[str],
    on_branch,
    left_behind = frozenset(),
) -> bool:
    """Whether a few parts together answer a question about several facts.

    Each adds neighbouring words of the question that are rarer than by chance; together they beat a
    chance match and hold a good share of the question.
    """
    if len(words) < 2 * _LATER_WORDS:
        return False
    with _word_parts_lock:
        parts, places = _parts_by_word(conn, scope)
        # Copies: another request appends to the places, though never to this list of parts.
        copies = [
            [
                places[form][:]
                for form in ((word, word + "s") if len(word) > 2 else (word,))
                if form in places
            ]
            for word in words
        ]
    if left_behind:
        parts = [None if part and part[0] in left_behind else part for part in parts]
    total = len(parts) - parts.count(None)
    if total < 2:
        return False
    found = [{at for some in forms for at in some if parts[at]} for forms in copies]
    rare = [math.log((total + 1) / (len(at) + 0.5)) for at in found]
    pairs = [bool(_UNSPACED_RUN.match(word)) for word in words]
    counts = [one * _PAIR_WEIGHT if pair else one for one, pair in zip(rare, pairs)]
    needed = _SEVERAL_SHARE * sum(counts)
    needed -= _SEVERAL_SHARE_LESS * sum(itertools.compress(counts, pairs))
    share: dict[int, float] = {}
    for n, at in enumerate(found):
        for part in at:
            share[part] = share.get(part, 0.0) + counts[n]
    if sum(heapq.nlargest(config.CONVERSATION_ARCHIVE_TOP_K, share.values())) < needed:
        return False
    held: dict[int, set] = {}
    for n in range(1, len(words)):
        for at in found[n - 1] & found[n]:
            held.setdefault(at, set()).update((n - 1, n))

    def added(at: int, left: set) -> float:
        weight = stretch = counted = 0.0
        size, last = 0, -1
        for n in [*sorted(held[at] & left), None]:
            if n != last + 1:
                if size >= _LATER_WORDS and stretch >= math.log(total):
                    weight += counted
                size, stretch, counted = 0, 0.0, 0.0
            if n is not None:
                size, stretch, last = size + 1, stretch + rare[n], n
                counted += counts[n]
        return weight

    everything = set(range(len(words)))
    first = {at: added(at, everything) for at in held}

    def together() -> list[int]:
        left, weight, chosen, covered = set(everything), 0.0, [], set()
        queue = [(-more, at) for at, more in first.items() if more]
        heapq.heapify(queue)
        while queue and len(chosen) < config.CONVERSATION_ARCHIVE_TOP_K:
            _, at = heapq.heappop(queue)
            more = added(at, left)
            # Taken words only lower what a part adds.
            if queue and more < -queue[0][0]:
                heapq.heappush(queue, (-more, at))
                continue
            if not more:
                break
            chosen.append(at)
            left -= held[at]
            weight += more
            covered.update(n for n in everything if at in found[n])
            chance = len(chosen) * math.log(total * len(words)) + _SEVERAL_CHANCE
            if len(chosen) > 1 and weight >= chance and sum(counts[n] for n in covered) >= needed:
                return chosen
        return []

    left = set()
    while chosen := together():
        gone = [at for at in chosen if not on_branch(parts[at][1])]
        if not gone:
            return True
        for at in gone:
            del first[at]
            left.add(parts[at][0])
    # Its copies on branches that were left made the words of the question look common.
    return bool(left) and _several_answer(conn, scope, words, on_branch, left_behind | left)


def holds_an_answer(
    thread_id: str,
    query: str,
    branch_messages: Optional[list[dict]] = None,
) -> bool:
    words = _question_words(query)
    if not thread_id or len(words) < _LATER_WORDS or not enabled():
        return False
    conn = None
    try:
        conn = rag_db.get_connection()
        scope = store.conversation_archive_scope(thread_id)
        branch: list = []

        def on_branch(document_id: str) -> bool:
            if not branch:
                branch.extend(_recall_transcript(branch_messages, thread_id))
            transcript, index, live = branch
            return not transcript or _document_on_live_branch(
                conn, document_id, transcript, live, index
            )

        left_behind: set = set()
        while True:
            document, good = _good_parts(conn, scope, words, left_behind)
            if not good:
                return _several_answer(conn, scope, words, on_branch, left_behind)
            shown = 0
            for hit in _focused_lexical(
                conn,
                scope,
                query,
                config.effective_embedding_model(),
                _BRANCH_FILTER_MAX_CANDIDATES,
            ):
                if hit.chunk_id not in document or not on_branch(document[hit.chunk_id]):
                    continue
                if hit.chunk_id in good:
                    return True
                shown += 1
                if shown >= config.CONVERSATION_ARCHIVE_TOP_K:
                    break
            if any(on_branch(document[chunk_id]) for chunk_id in good):
                return False
            # An edited or repeated question matches its own old copy best.
            left_behind |= good
    except Exception:
        logger.warning("conversation_archive.later_match_failed", exc_info = True)
        return False
    finally:
        if conn is not None:
            conn.close()


def _transcript_records(messages):
    from core.inference.context_window import group_turns
    from core.inference.tool_loop_controller import redact_studio_credentials

    visible = [m for m in messages if m.get("role") in ("user", "assistant", "tool")]
    for turn, group in enumerate(group_turns(visible), 1):
        record = 0
        for message in _archivable(group):
            role = message["role"]
            text = _text_of(without_image_notes(message).get("content"))
            if text:
                record += 1
                yield (
                    turn,
                    record,
                    role,
                    message.get("tool_call_id"),
                    redact_studio_credentials(text),
                )
            for call in message.get("tool_calls") or ():
                function = call.get("function") or {}
                text = f"{function.get('name', '')} {function.get('arguments', '')}"
                record += 1
                yield turn, record, role, call.get("id"), redact_studio_credentials(text)


NO_TURNS_MATCHED = "No earlier turns of this conversation matched that query."
_CURSOR = re.compile(
    r"(?<![\w.])[1-9][0-9]{0,12}\.[1-9][0-9]{0,12}\.[0-9]{1,13}(?!\w|\.\w)", re.ASCII
)


def cursor_in(value) -> Optional[str]:
    found = _CURSOR.search(value) if isinstance(value, str) else None
    return found and found.group()


def _without_the_question(messages: list[dict]) -> list[dict]:
    """Blanks the question so a copied query cannot find itself; turn numbers are kept."""
    from core.inference.context_window import _attachment_body_chars
    from core.inference.mcp_images import is_synthetic_image_turn

    for at in range(len(messages) - 1, -1, -1):
        role = messages[at].get("role")
        if is_injected(messages[at]) or is_synthetic_image_turn(messages[at]):
            continue
        if role == "user":
            # The prompt may hold only the start of a long file.
            if _attachment_body_chars(messages[at]):
                break
            return [*messages[:at], {**messages[at], "content": ""}, *messages[at + 1 :]]
        if role == "assistant" and not messages[at].get("tool_calls"):
            break
    return messages


def transcript_page(thread_id, branch, arguments, *, top_k, fits):
    if branch is None:
        from storage import studio_db
        branch = _as_wire(_active_chain(studio_db.list_chat_messages(thread_id)))
        for message in branch:
            if message.get("tool_calls") and isinstance(message.get("content"), list):
                message["tool_calls"] = [
                    {
                        "id": part.get("toolCallId"),
                        "function": {"name": part.get("toolName"), "arguments": part.get("args")},
                    }
                    for part in message["content"]
                    if isinstance(part, dict) and part.get("type") == "tool-call"
                ]
    query = arguments["query"]
    # Models that spell out every optional argument send "", 0 or null.
    role = arguments.get("role")
    if role not in ("user", "assistant", "tool"):
        role = None

    def number(name, least):
        n = arguments.get(name)
        return n if type(n) is int and n >= least else None

    turn = number("turn", 1)
    first = turn or 1
    last = number("end_turn", first) or turn or 1 << 60
    context = arguments.get("context")
    context = min(max(context, 0), 1024) if type(context) is int else 96
    # Only a result hands out a cursor; any other text is the model filling in an option.
    cursor = cursor_in(arguments.get("cursor")) or "1.1.0"
    start_turn, start_record, offset = map(int, cursor.split("."))
    limit = top_k or min(8, max(1, config.CONVERSATION_ARCHIVE_TOP_K))
    if query.strip():
        branch = _without_the_question(branch)

    width = 512

    def matches():
        for turn, record, author, call_id, text in _transcript_records(branch):
            if turn > last:
                break
            if (
                turn < first
                or (role and author != role)
                or (turn, record) < (start_turn, start_record)
            ):
                continue
            pos = offset if (turn, record) == (start_turn, start_record) else 0
            while pos < len(text):
                at = text.find(query, pos)
                if at < 0:
                    break
                yield f"{turn}.{record}.{at}", author, call_id, text, at
                pos = at + (len(query) if query else width)

    hits = list(itertools.islice(matches(), limit + 1))
    if not hits:
        return NO_TURNS_MATCHED
    partial = None
    while True:
        rows = []
        for ref, author, call_id, text, at in hits[:limit]:
            label = f"{ref} {author}" + (f" {call_id}" if call_id else "")
            left = max(0, at - context) if query else at
            right = at + (len(query) + context if query else width)
            excerpt = ("…" if left else "") + text[left:right] + ("…" if right < len(text) else "")
            rows.append(f"[{label}] {excerpt}")
        while rows:
            next_ref = partial or (hits[len(rows)][0] if len(rows) < len(hits) else None)
            more = [f"cursor={next_ref}"] if next_ref else []
            page = "\n".join(rows + more)
            if fits(page):
                return page
            rows.pop()
        limit = 1
        if query and context:
            context //= 2
        elif not query and width > 1:
            ref, _, _, text, at = hits[0]
            width = min(width, len(text) - at) // 2
            if not width:
                break
            partial = f"{ref.rsplit('.', 1)[0]}.{at + width}"
        else:
            break
    return "There is no room left in this context to search earlier conversation."


def recall(
    thread_id: str,
    query: str,
    *,
    top_k: Optional[int] = None,
    branch_messages: Optional[list[dict]] = None,
    extra_queries: Optional[list[str]] = None,
    forced: bool = False,
) -> Optional[tuple[str, list[dict]]]:
    with retrieval.query_vector_memo(), recall_session():
        found = _recall(
            thread_id,
            query,
            top_k = top_k,
            branch_messages = branch_messages,
            extra_queries = extra_queries,
            forced = forced,
        )
    if not found:
        return None
    # Cleaned here, not at storage: changed stored text would archive old chats again.
    text, sources = found
    return without_image_names(text), [
        {**source, "text": without_image_names(source.get("text") or "")} for source in sources
    ]


def _recall(
    thread_id: str,
    query: str,
    *,
    top_k: Optional[int] = None,
    branch_messages: Optional[list[dict]] = None,
    extra_queries: Optional[list[str]] = None,
    forced: bool = False,
    merge_rows: Optional[dict] = None,
) -> Optional[tuple[str, list[dict]]]:
    query = (query or "").strip()
    if not thread_id or not query or not enabled():
        return None
    min_dense_score = config.CONVERSATION_FORCED_MIN_SCORE if forced else 0.0

    scope = store.conversation_archive_scope(thread_id)
    limit = top_k or config.CONVERSATION_ARCHIVE_TOP_K
    # Separate queries: concatenating would dilute identifiers and AND unrelated intents.
    queries = [query] + [q.strip() for q in (extra_queries or []) if (q or "").strip()]
    if len(queries) > 1:
        share = max(1, -(-limit // len(queries)))
        merged: list = []
        selected_rows = {} if forced else None
        seen_ids: set = set()
        model = config.effective_embedding_model()
        cold = not _loaded(model)
        for index, one in enumerate(reversed(queries)):
            room = limit - len(merged) if index == len(queries) - 1 else share
            if room <= 0:
                break
            # Over-fetch by what is held, or overlapping queries lose slots to dedup.
            found = _recall(
                thread_id,
                one,
                top_k = room + len(seen_ids),
                branch_messages = branch_messages,
                forced = forced,
                merge_rows = selected_rows,
            )
            if not found:
                continue
            fresh = [source for source in found[1] if source["chunkId"] not in seen_ids]
            # Sort by retrieval rank first: rounded scores tie and preserve chronological order.
            fresh.sort(
                key = lambda source: (
                    source.get("rank") if source.get("rank") is not None else 1 << 30,
                    -(source.get("score") or 0.0),
                )
            )
            for source in fresh[:room]:
                seen_ids.add(source["chunkId"])
                merged.append(source)
        if cold and _loaded(model):
            # Turns that got vectors on the way have new ids, so one could be shown twice.
            return _recall(
                thread_id,
                query,
                top_k = top_k,
                branch_messages = branch_messages,
                extra_queries = extra_queries,
                forced = forced,
            )
        if not merged:
            return None
        if config.CONVERSATION_RECALL_ORDER == "chronological":
            # Must be the exact key _conversation_order uses.
            merged.sort(
                key = lambda source: _order_key(
                    source.get("turn"),
                    source.get("createdAt"),
                    source.get("documentRowid"),
                    source.get("chunkIndex"),
                )
            )
            kept = merged[:limit]
            return tool.render_conversation_sources(kept, rows = selected_rows), kept
        kept = merged[:limit]
        return tool.render_sources(kept), kept
    conn = None
    try:
        conn = rag_db.get_connection()
        model = config.effective_embedding_model()
        # Prefer the request's branch; stored rows (whole DAG) are a fallback better than none.
        transcript, index, live_documents = _recall_transcript(branch_messages, thread_id)

        def on_branch(document_id: str) -> bool:
            return not transcript or _document_on_live_branch(
                conn, document_id, transcript, live_documents, index
            )

        session = _active_session()
        known = session.by_words if session is not None else {}
        asked = (scope, query, id(live_documents))
        by_words = known.get(asked)
        if by_words is None:
            by_words = known[asked] = _asks_by_words(conn, scope, query, on_branch)
        most = limit * _BRANCH_FILTER_OVERFETCH
        if not by_words and not _loaded(model) and _give_vectors(conn, thread_id, scope, model):
            session = _active_session()
        rows: dict = {}

        def search(by_words: bool) -> list:
            fetch = most
            while True:
                fetched = _candidates(conn, scope, query, model, fetch, thread_id, by_words)
                if not fetched:
                    return []
                exhausted = len(fetched) < fetch
                candidates = _above_floor(fetched, min_dense_score)
                if not candidates:
                    if exhausted or fetch >= _BRANCH_FILTER_MAX_CANDIDATES:
                        logger.info(
                            "conversation_archive.recall_below_floor thread_id=%s floor=%.2f",
                            thread_id,
                            min_dense_score,
                        )
                        return []
                    fetch = min(_BRANCH_FILTER_MAX_CANDIDATES, fetch * _BRANCH_FILTER_OVERFETCH)
                    continue
                rows.update(
                    store.chunks_by_id(
                        conn, [hit.chunk_id for hit in candidates if hit.chunk_id not in rows]
                    )
                )
                if not transcript:
                    return candidates[:limit]
                hits = [
                    hit
                    for hit in candidates
                    if hit.chunk_id in rows and on_branch(rows[hit.chunk_id]["document_id"])
                ]
                if len(hits) != len(candidates):
                    logger.info(
                        "conversation_archive.branch_filtered thread_id=%s kept=%d of %d",
                        thread_id,
                        len(hits),
                        len(candidates),
                    )
                # An abandoned branch can outrank the live one, so widen the fetch.
                if len(hits) >= limit or exhausted or fetch >= _BRANCH_FILTER_MAX_CANDIDATES:
                    return hits[:limit]
                fetch = min(_BRANCH_FILTER_MAX_CANDIDATES, fetch * _BRANCH_FILTER_OVERFETCH)

        changed_by: dict = {}

        def shown(hits: list) -> tuple[str, list[dict]]:
            if config.CONVERSATION_RECALL_ORDER != "chronological":
                return tool._format(rows, hits)
            # Sort AFTER the top-k slice, or the slice takes the oldest turns.
            return tool.format_conversation_recall(
                rows,
                sorted(hits, key = lambda hit: _conversation_order(rows.get(hit.chunk_id))),
                trim_overlap = forced and merge_rows is None,
                changed_by = changed_by,
            )

        def size(hits: list, named = ()) -> int:
            changed_by[best.chunk_id] = [hit.chunk_id for hit in named]
            return len(without_image_names(shown(hits)[0]))

        hits = search(by_words)
        plain = None if by_words or merge_rows is not None else search(True)
        if plain is not None:
            hits = hits if hits and plain else plain
        if plain:
            # Of equal matches the first: the others are among its later turns.
            likeness = max(hit.dense_score or 0.0 for hit in hits)
            best = min(
                (hit for hit in hits if (hit.dense_score or 0.0) == likeness),
                key = lambda hit: _conversation_order(rows.get(hit.chunk_id)),
            )
            later = {}
            if limit > 1:
                known = session.later if session is not None else {}
                asked = (*asked, best.chunk_id)
                later = known.get(asked)
                if later is None:
                    later = _what_came_after(conn, scope, query, best, model, on_branch)
                    known[asked] = later
                rows.update((chunk_id, row) for chunk_id, (_, row) in later.items())
            hits, named = _no_longer_than(
                plain, best, [hit for hit, _ in later.values()], hits, size
            )
            changed_by[best.chunk_id] = [hit.chunk_id for hit in named]
        if not hits:
            return None
        text, sources = shown(hits)
        if config.CONVERSATION_RECALL_ORDER == "chronological":
            # Keep rank: rounded scores tie, so the merge refill would take the oldest.
            rank_of = {hit.chunk_id: rank for rank, hit in enumerate(hits)}
            if merge_rows is not None:
                merge_rows.update(
                    (h.chunk_id, rows[h.chunk_id]) for h in hits if h.chunk_id in rows
                )
            for source in sources:
                source["rank"] = rank_of.get(source.get("chunkId"))
        return (text, sources) if sources else None
    except Exception:
        logger.warning("conversation_archive.recall_failed thread_id=%s", thread_id, exc_info = True)
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _scope_select(scope: str, created_before: Optional[str]) -> tuple:
    if not created_before:
        return ("SELECT id, stored_path FROM documents WHERE scope=?", (scope,))
    return (
        "SELECT id, stored_path FROM documents WHERE scope=? AND created_at<?",
        (scope, created_before),
    )


@_writes
def _delete_scope_without_vec(
    scope: str,
    thread_id: str,
    *,
    created_before: Optional[str] = None,
) -> list:
    """Must not depend on sqlite-vec, or deleted turns could stay retrievable."""
    conn = None
    removed = []
    try:
        conn = rag_db.get_metadata_connection()
        documents = conn.execute(*_scope_select(scope, created_before)).fetchall()
        store.delete_documents(conn, [row["id"] for row in documents], vec = False)
        removed = [row["stored_path"] for row in documents]
    except Exception:
        logger.warning(
            "conversation_archive.delete_without_vec_failed thread_id=%s", thread_id, exc_info = True
        )
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return removed


def delete_for_thread(thread_id: str, *, created_before: Optional[str] = None) -> int:
    """created_before keeps archives written after the delete under a reused thread id."""
    if not thread_id:
        return 0
    scope = store.conversation_archive_scope(thread_id)
    return len(_delete_scope(scope, thread_id, created_before = created_before))


def delete_thread_documents(thread_id: str, *, created_before: Optional[str] = None) -> int:
    if not thread_id:
        return 0
    from .ingestion import _remove_upload

    scope = store.thread_scope(thread_id)
    removed = _delete_scope(scope, thread_id, created_before = created_before)
    for stored_path in removed:
        _remove_upload(stored_path)
    return len(removed)


@_writes
def copy_thread_documents(
    source_thread_id: str,
    thread_id: str,
    *,
    created_before: Optional[str] = None,
) -> tuple[dict[str, str], bool]:
    """Copies files first, so rag.db's write lock is not held across file I/O."""
    from .ingestion import _copy_upload, _remove_upload

    scope = store.thread_scope(thread_id)
    copied: list = []
    conn = rag_db.get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM documents WHERE scope=? AND (? IS NULL OR created_at<?) "
            "ORDER BY created_at",
            (store.thread_scope(source_thread_id), created_before, created_before),
        ).fetchall()
        documents = [dict(row) for row in rows if row["status"] == "completed"]
        for document in documents:
            copied.append(_copy_upload(document["stored_path"]))
        conn.execute("BEGIN IMMEDIATE")
        sources = []
        for document, stored_path in zip(documents, copied):
            source = store.get_document(conn, document["id"])
            if source is None or source["status"] != "completed":
                raise RuntimeError("Source document changed while its file was being copied")
            sources.append((source, stored_path))
        document_ids = store.copy_documents(conn, sources, scope, thread_id = thread_id)
        conn.commit()
    except Exception:
        conn.rollback()
        for stored_path in copied:
            _remove_upload(stored_path)
        raise
    finally:
        conn.close()
    return document_ids, any(row["status"] in ("pending", "running") for row in rows)


def thread_has_documents(thread_id: str) -> bool:
    """Whether the thread has non-failed uploads; metadata only, so vec0 need not load."""
    if not rag_db.rag_db_path().is_file():
        return False
    conn = rag_db.get_metadata_connection()
    try:
        if not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents'"
        ).fetchone():
            return False
        return (
            conn.execute(
                "SELECT 1 FROM documents WHERE scope=? AND status != 'failed' LIMIT 1",
                (store.thread_scope(thread_id),),
            ).fetchone()
            is not None
        )
    finally:
        conn.close()


@_writes
def _delete_scope(
    scope: str,
    thread_id: str,
    *,
    created_before: Optional[str] = None,
) -> list:
    conn = None
    removed = []
    try:
        try:
            conn = rag_db.get_connection()
        except Exception:
            return _delete_scope_without_vec(scope, thread_id, created_before = created_before)
        documents = conn.execute(*_scope_select(scope, created_before)).fetchall()
        store.delete_documents(conn, [row["id"] for row in documents])
        removed = [row["stored_path"] for row in documents]
    except Exception:
        logger.warning("conversation_archive.delete_failed thread_id=%s", thread_id, exc_info = True)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return removed
