# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import Any, Optional, Sequence

from core.inference import audio_cpp_models as acm
from core.inference.audio_cpp_catalog import (
    _bounded,
    catalog_row,
    community_repos,
    mark_downloaded,
    remote_header,
)
from loggers import get_logger
from models.inference import AudioCatalogModel, AudioSearchResponse
from utils.scan_memo import in_scan_memo
from utils.utils import hf_env_offline

logger = get_logger(__name__)

_LANE_LIMIT = 100
_FIELDS = ["downloads", "gated", "gguf", "lastModified", "likes", "sha", "siblings", "tags"]
_MAX_REPOS = 60
_READERS = 12
_ANSWER_SECONDS = 1.0
# How long an unread repo holds back the rows below it, so that new rows only appear at the end.
_IN_ORDER_SECONDS = 6.0
_QUERY_TTL_SECONDS = 300.0
_MAX_QUERIES = 64
_MAX_ROWS = 2000

_lock = threading.Lock()
_queries: OrderedDict[str, tuple[float, list[Any], bool]] = OrderedDict()
_rows: OrderedDict[tuple[str, str], Optional[AudioCatalogModel]] = OrderedDict()
_reading: dict[tuple[str, str], tuple[float, Future]] = {}
_partly: OrderedDict[tuple[str, str], tuple[float, Optional[AudioCatalogModel]]] = OrderedDict()
_RETRY_SECONDS = 60.0
_pool = ThreadPoolExecutor(_READERS, thread_name_prefix = "audio-search")


class HubUnreachable(RuntimeError):
    """No search ran: Studio is offline or Hugging Face did not answer."""


def forget_searches() -> None:
    with _lock:
        _queries.clear()
        _rows.clear()
        _partly.clear()


def search(query: str = "", *, wait_seconds: float = _ANSWER_SECONDS) -> AudioSearchResponse:
    query = " ".join(query.split())[:96]
    listed, whole = _candidates(query)
    found = listed[:_MAX_REPOS]
    keys = [_key(info) for info in found]

    def shown(rows: list[AudioCatalogModel]) -> list[AudioCatalogModel]:
        return rows if query else [row for row in rows if not row.unsupported_reason]

    now = time.monotonic()
    with _lock:
        for info, key in zip(found, keys):
            tried = key in _partly and now - _partly[key][0] < _RETRY_SECONDS
            if key not in _rows and key not in _reading and not tried:
                _reading[key] = now, _pool.submit(_read, info, key)
        jobs = [_reading[key] for key in keys if key in _reading]
    until = min((asked for asked, _job in jobs), default = now) + _IN_ORDER_SECONDS
    late = wait([job for _asked, job in jobs], timeout = wait_seconds).not_done
    rows, pending, unread = _answers(keys)
    while late and not shown(rows) and (left := until - time.monotonic()) > 0:
        late = wait(late, timeout = left, return_when = FIRST_COMPLETED).not_done
        rows, pending, unread = _answers(keys)
    whole = whole and not unread
    if not whole and not rows and not pending:
        raise HubUnreachable("Hugging Face did not answer.")
    rows = mark_downloaded(shown(rows))
    return AudioSearchResponse(models = rows, pending = pending, complete = whole)


def _key(info: Any) -> tuple[str, str]:
    return str(info.id), str(getattr(info, "sha", None) or "")


def _answers(keys: Sequence[tuple[str, str]]) -> tuple[list[AudioCatalogModel], int, int]:
    """The rows to show in the order found, how many repos are still read, how many failed."""
    late = time.monotonic() - _IN_ORDER_SECONDS
    rows, in_order = [], True
    with _lock:
        for key in keys:
            row = _rows[key] if key in _rows else _partly.get(key, (0.0, None))[1]
            if row is None and key in _reading and _reading[key][0] > late:
                in_order = False
            elif row is not None and in_order:
                rows.append(row)
        pending = sum(key in _reading for key in keys)
        unread = sum(key in _partly and key not in _rows for key in keys)
    return rows, pending, unread


def _candidates(query: str) -> tuple[list[Any], bool]:
    low = query.lower()
    with _lock:
        hit = _queries.get(low)
        # A partial list serves the polls for its own repos; a new search asks the Hub again.
        if hit is not None and not hit[2] and not any(_key(info) in _reading for info in hit[1]):
            hit = None
    if hit is not None and time.monotonic() - hit[0] < _QUERY_TTL_SECONDS:
        return hit[1], hit[2]
    if hf_env_offline():
        raise HubUnreachable("Unsloth Studio is offline.")
    lanes = [*acm.REPO_TAGS, *(["gguf"] if query else [])]
    found_by = _bounded({lane: (lambda lane = lane: _list(query, lane)) for lane in lanes})
    answers = [found_by.get(lane) for lane in lanes]
    if all(answer is None for answer in answers):
        raise HubUnreachable("Hugging Face did not answer.")
    listed = {repo.lower() for repo in community_repos()} | {acm.AUDIO_CPP_REPO.lower()}
    known = {acm.AUDIO_CPP_ARCHITECTURE, *acm.runtime_specs(), *acm.FAMILIES}
    found: dict[str, Any] = {}
    for lane, answer in zip(lanes, answers):
        for info in answer or ():
            if info.id.lower() in listed or not any(
                s.rfilename.lower().endswith(".gguf") for s in info.siblings or ()
            ):
                continue
            if lane == "gguf" and _architecture(info) not in known:
                if not acm.copied_package_files(s.rfilename for s in info.siblings):
                    continue
            found.setdefault(info.id.lower(), info)
    ranked = sorted(found.values(), key = lambda info: -(info.downloads or 0))
    whole = all(answer is not None for answer in answers)
    with _lock:
        _queries[low] = (time.monotonic(), ranked, whole)
        while len(_queries) > _MAX_QUERIES:
            _queries.popitem(last = False)
    return ranked, whole


def _list(query: str, lane: str) -> Optional[list[Any]]:
    from huggingface_hub import HfApi
    try:
        return list(
            HfApi(token = False).list_models(
                filter = lane,
                search = query or None,
                sort = "downloads",
                limit = _LANE_LIMIT,
                expand = _FIELDS,
            )
        )
    except Exception as exc:  # noqa: BLE001 - the other lanes still answer
        logger.debug("audio.cpp search: %s failed: %s", lane, exc)
        return None


def _architecture(info: Any) -> str:
    gguf = getattr(info, "gguf", None)
    return str(gguf.get("architecture") or "").lower() if isinstance(gguf, dict) else ""


def _read(info: Any, key: tuple[str, str]) -> None:
    row, answered = None, False
    try:
        row, answered = _row(info)
    except Exception as exc:  # noqa: BLE001 - one unreadable repo never hides the rest
        logger.debug("audio.cpp search: %s failed: %s", key[0], exc)
    finally:
        with _lock:
            _reading.pop(key, None)
            _partly.pop(key, None)
            if answered:
                _rows[key] = row
            else:
                _partly[key] = (time.monotonic(), row)
            for held in (_rows, _partly):
                while len(held) > _MAX_ROWS:
                    held.popitem(last = False)


@in_scan_memo
def _row(info: Any) -> tuple[Optional[AudioCatalogModel], bool]:
    sha = str(getattr(info, "sha", None) or "")
    files, from_hub, commit = acm.list_public_files(info.id, sha)
    if not from_hub:
        return None, False
    unread: list[str] = []

    def read(group: Sequence[acm.RepoFile]) -> Optional[acm.AudioCppHeader]:
        header = remote_header(info.id, group[0], commit)
        if header is None or header.lacks_config:
            unread.append(group[0].path)
        return header

    row = catalog_row(info.id, None, None, files, read, tuple(info.tags or ()))
    answered = bool(info.gated) or not unread
    if not row.size_bytes:
        return None, answered
    if not unread:
        acm._known_audio_cpp_ids.add(info.id.lower())
    modified = getattr(info, "last_modified", None)
    return row.model_copy(
        update = {
            "downloads": info.downloads,
            "likes": getattr(info, "likes", None),
            "last_modified": modified.isoformat() if modified is not None else None,
            "gated": bool(info.gated),
        }
    ), answered
