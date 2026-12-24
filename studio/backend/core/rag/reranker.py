# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Optional cross-encoder that re-scores the passages search found, on its own llama-server --reranking
subprocess. Off by default; every failure returns None, so search keeps its own order."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
import time
from collections import OrderedDict

import httpx

from utils.account_context import account_thread
from utils.reranker_settings import get_reranker_enabled

from . import config
from .embed_llama_server import _TRANSPORT_ERRORS, LlamaServerBackend, _embed_host

logger = logging.getLogger(__name__)

DEFAULT_REPO = "gpustack/bge-reranker-v2-m3-GGUF"
DEFAULT_VARIANT = "Q4_K_M"
_DEFAULT_SIZE_BYTES = 438376864
RERANK_REPO = os.environ.get("RAG_RERANK_GGUF_REPO", "").strip() or DEFAULT_REPO
RERANK_VARIANT = os.environ.get("RAG_RERANK_GGUF_VARIANT", "").strip() or DEFAULT_VARIANT

TIME_LIMIT_S = float(os.environ.get("RAG_RERANK_TIMEOUT_S", "20"))
IDLE_S = float(os.environ.get("RAG_RERANK_IDLE_S", "300"))
# A machine too slow or a server that will not start would otherwise delay every question.
_PAUSE_S = 300.0
# No new batch starts after this; passages left over rank below the scored ones.
_SCORING_BUDGET_S = 10.0

_SLOTS = 4
# Query, passage and separators must fit one slot, and one physical batch, or llama-server refuses them.
_SLOT_TOKENS = 1024
_QUERY_TOKENS = 256
_TEXT_TOKENS = 640


def model_file() -> str:
    """The one file fetched: ``<model>-<variant>.gguf``, as GGUF repos name them."""
    name = RERANK_REPO.rsplit("/", 1)[-1]
    if name.lower().endswith("-gguf"):
        name = name[: -len("-gguf")]
    return f"{name}-{RERANK_VARIANT}.gguf"


def model_size_bytes() -> int | None:
    default = RERANK_REPO == DEFAULT_REPO and RERANK_VARIANT == DEFAULT_VARIANT
    return _DEFAULT_SIZE_BYTES if default else None


def _model_path() -> str | None:
    snapshot = LlamaServerBackend._cached_snapshot_dir(RERANK_REPO)
    path = snapshot / model_file() if snapshot is not None else None
    return str(path) if path is not None and path.is_file() else None


def downloaded() -> bool:
    try:
        return _model_path() is not None
    except Exception:  # noqa: BLE001 - an unreadable cache is a miss
        return False


class _RerankServer(LlamaServerBackend):
    """The embedder's process manager, serving a cross-encoder instead."""

    def __init__(self) -> None:
        super().__init__()
        self._stopping = False
        self._last_used = 0.0
        self._idle_watcher: threading.Thread | None = None

    def _assert_embedding_support(self, binary: str) -> None:
        help_text = self._help_text(binary)
        if help_text and "--rerank" not in help_text:
            raise RuntimeError("this llama-server build lacks --reranking support")

    def _resolve_model_path(self, model_name: str | None = None) -> str:
        path = _model_path()
        if path is None:
            raise RuntimeError("the reranker is not downloaded")
        return self._adopt_model_path(path, RERANK_REPO)

    def _current(self, model_name: str | None = None) -> bool:
        from utils.llama_cpp_path_settings import custom_llama_cpp_path_revision
        return (
            self._process_alive() and self._binary_path_revision == custom_llama_cpp_path_revision()
        )

    def _pick_port(self) -> int:
        # RAG_EMBED_PORT belongs to the embedder, which runs at the same time.
        return self._find_free_port()

    def _build_cmd(
        self,
        binary: str,
        model_path: str,
        port: int,
        *,
        use_gpu: bool,
        pooling: str | None = None,
        mmproj: str | None = None,
    ) -> list[str]:
        batch = str(2 * _SLOT_TOKENS)
        return [
            binary,
            "-m",
            model_path,
            "--host",
            _embed_host(config.EMBED_HOST),
            "--port",
            str(port),
            "--reranking",
            "--fit",
            "off",
            "-c",
            str(_SLOTS * _SLOT_TOKENS),
            "-np",
            str(_SLOTS),
            "-b",
            batch,
            "-ub",
            batch,
            "-ngl",
            "-1" if use_gpu else "0",
        ]

    def _spawn_once(
        self,
        use_gpu: bool,
        model_name: str | None = None,
    ) -> None:
        if self._stopping:
            raise RuntimeError("the reranker was turned off")
        super()._spawn_once(use_gpu, model_name)

    def _shutdown(self) -> None:
        # End a start or request in flight, or turning the setting off would wait for it.
        self._stopping = True
        proc = self._process
        if proc is not None:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001 - the base shutdown kills it
                pass
        super()._shutdown()

    def _request(self, path: str, payload: dict, deadline: float) -> dict:
        """The base ``_post`` restarts a slow server and tries again, past any deadline."""
        for attempt in range(3):
            self._ensure_ready()
            try:
                resp = self._client.post(
                    f"{self._base_url}{path}",
                    json = payload,
                    headers = self._auth_headers(),
                    timeout = max(0.1, deadline - time.monotonic()),
                )
                resp.raise_for_status()
                return resp.json()
            except _TRANSPORT_ERRORS:
                if attempt == 2 or self._stopping:
                    raise
                # A second crash is the GPU build failing on this input.
                if self._server_exited() and attempt == 1:
                    self._fall_back_to_cpu()
                self._restart()
        raise AssertionError("unreachable")

    def _clip(
        self,
        text: str,
        limit: int,
        deadline: float,
        *,
        keep_end: bool = False,
    ) -> str:
        # Never more tokens than bytes, so short texts need no count.
        if len(text) < limit and len(text.encode("utf-8", "replace")) < limit:
            return text
        text = text[-8 * limit :] if keep_end else text[: 8 * limit]
        body = {"content": text, "add_special": False}
        tokens = self._request("/tokenize", body, deadline)["tokens"]
        if len(tokens) <= limit:
            return text
        kept = tokens[-limit:] if keep_end else tokens[:limit]
        return self._request("/detokenize", {"tokens": kept}, deadline)["content"]

    def _score_batch(self, query: str, texts: list[str], deadline: float) -> list[float]:
        data = self._request("/v1/rerank", {"query": query, "documents": texts}, deadline)
        scores = {r["index"]: float(r["relevance_score"]) for r in data["results"]}
        ordered = [scores[i] for i in range(len(texts))]
        if not all(math.isfinite(s) for s in ordered):
            raise RuntimeError("the reranker returned a score that is not a number")
        return ordered

    def rank(
        self,
        query: str,
        texts: list[str],
        deadline: float,
        share: float,
    ) -> list[float]:
        with self._operation():
            if not self._serve_lock.acquire(timeout = max(0.0, deadline - time.monotonic())):
                raise _Busy
            cold = not self._current()
            try:
                self._ensure_ready()
                self._watch_idle()
                return self._rank_active(query, texts, deadline, share)
            except httpx.TimeoutException:
                if cold:
                    # The load took the time; the next question finds the server ready.
                    raise _Busy from None
                # Stops the work too: a wedged server answers the next question no better.
                with self._lifecycle_lock:
                    self._kill_process()
                raise
            finally:
                self._last_used = time.monotonic()
                self._serve_lock.release()

    def _rank_active(
        self,
        query: str,
        texts: list[str],
        deadline: float,
        share: float,
    ) -> list[float]:
        # A follow-up question comes last in the query.
        query = self._clip(query, _QUERY_TOKENS, deadline, keep_end = True)
        texts = [self._clip(text, _TEXT_TOKENS, deadline) for text in texts]
        stop = min(deadline, time.monotonic() + share * _SCORING_BUDGET_S)
        scores: list[float] = []
        size = _SLOTS
        while len(scores) < len(texts):
            batch = texts[len(scores) : len(scores) + size]
            started = time.monotonic()
            try:
                scores += self._score_batch(query, batch, stop if scores else deadline)
            except httpx.TimeoutException:
                if not scores:
                    raise
                break
            now = time.monotonic()
            per_text = (now - started) / len(batch)
            rest = len(texts) - len(scores)
            if per_text * min(_SLOTS, rest) > stop - now:
                break
            size = rest if per_text * rest <= stop - now else _SLOTS
        floor = min(scores)
        return scores + [floor - 1.0 - i for i in range(len(texts) - len(scores))]

    def _watch_idle(self) -> None:
        """Caller holds _serve_lock."""
        if self._idle_watcher is None:
            self._idle_watcher = account_thread(
                target = self._stop_when_idle, daemon = True, name = "llama-rerank-idle"
            )
            self._idle_watcher.start()

    def _stop_when_idle(self) -> None:
        while not self._closed:
            wait = self._last_used + IDLE_S - time.monotonic()
            if wait > 0:
                time.sleep(min(wait, 5.0))
                continue
            with self._serve_lock:
                if time.monotonic() - self._last_used < IDLE_S:
                    continue
                self._idle_watcher = None
                if self._process_alive():
                    logger.info("reranker idle for %.0fs; unloading it", IDLE_S)
                with self._lifecycle_lock:
                    self._kill_process()
                return


class _Busy(Exception):
    """Loading or other chats took the whole time limit."""


_lock = threading.Lock()
_server: _RerankServer | None = None
_paused_until = 0.0
# One question can search twice: with the relevance cut-off and then without, or once more to explain itself.
_recent: OrderedDict[bytes, list[float]] = OrderedDict()
_RECENT = 8


def enabled() -> bool:
    """Whether the owner turned reranking on and its model is on this device."""
    return get_reranker_enabled() and downloaded()


def loaded() -> bool:
    server = _server
    return server is not None and server._process_alive()


def release() -> None:
    """Stops the reranker, ending a call in flight; the next question loads it again if still enabled."""
    global _server, _paused_until
    with _lock:
        server, _server = _server, None
        _paused_until = 0.0
        _recent.clear()
    if server is not None:
        server._shutdown()


def _get_server() -> _RerankServer | None:
    global _server
    with _lock:
        # Checked under the lock, or a question racing the switch would load it after release().
        if not enabled():
            return None
        if _server is None:
            _server = _RerankServer()
        return _server


def _rank(query: str, texts: list[str], deadline: float, share: float) -> list[float] | None:
    global _paused_until
    server = None
    try:
        server = _get_server()
        return server.rank(query, texts, deadline, share) if server is not None else None
    except _Busy:
        logger.info("reranker busy; keeping the search order")
    except Exception as e:  # noqa: BLE001 - search has an order of its own
        if server is not None and server._stopping:
            return None
        logger.warning("reranking failed; keeping the search order: %s", e)
        # A refused input says nothing about the next one.
        if not isinstance(e, httpx.HTTPStatusError):
            with _lock:
                if _server is server:
                    _paused_until = time.monotonic() + _PAUSE_S
    return None


def rerank(query: str, texts: list[str], *, share: float = 1.0) -> list[float] | None:
    """One relevance score per text, in order, or None to keep the search order. Pass texts best first: on
    a slow machine only the first ones are scored and the rest rank below them. ``share`` is this call's part
    of the time one question may take. Never raises."""
    if not texts:
        return []
    try:
        if time.monotonic() < _paused_until or not enabled():
            return None
        key = hashlib.sha256(repr((query, texts)).encode("utf-8", "replace")).digest()
        with _lock:
            if key in _recent:
                return list(_recent[key])
        deadline = time.monotonic() + TIME_LIMIT_S
        result: list[list[float] | None] = []
        # On its own thread, so a slow first load finishes for the next question while this one goes on.
        worker = account_thread(
            target = lambda: result.append(_rank(query, texts, deadline, share)),
            daemon = True,
            name = "rerank",
        )
        worker.start()
        worker.join(TIME_LIMIT_S)
        scores = result[0] if result else None
        if scores is not None:
            with _lock:
                _recent[key] = scores
                while len(_recent) > _RECENT:
                    _recent.popitem(last = False)
        return scores
    except Exception:  # noqa: BLE001
        logger.warning("reranking failed; keeping the search order", exc_info = True)
        return None
