# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

from loggers import get_logger

logger = get_logger(__name__)

HUB_ROWS_TIMEOUT_S = 3.0
_HUB_ROWS_TTL_S = 15 * 60
_HUB_ROWS_CACHE_MAX = 256
_hub_rows_cache: "OrderedDict[tuple, tuple[float, int]]" = OrderedDict()
_hub_rows_lock = threading.Lock()
_hub_rows_pool = ThreadPoolExecutor(max_workers = 4, thread_name_prefix = "hub-rows")

# Size caps keep each count well under a second.
LINE_SCAN_MAX_BYTES = 256 * 1024 * 1024
CSV_PARSE_MAX_BYTES = 16 * 1024 * 1024
JSON_ARRAY_MAX_BYTES = 32 * 1024 * 1024


def _hub_rows_source() -> Optional[str]:
    """None where the datasets server cannot answer for the configured Hub."""
    import os

    from utils.hf_endpoint import _DEFAULT_HF_ENDPOINT, browser_hf_endpoint, get_hf_datasets_server
    from utils.hub_settings import MODELSCOPE, active_source
    from utils.utils import hf_env_offline

    if hf_env_offline() or active_source() == MODELSCOPE:
        return None
    if browser_hf_endpoint() != _DEFAULT_HF_ENDPOINT and not os.environ.get("HF_DATASETS_SERVER"):
        return None
    return get_hf_datasets_server()


def _split_rows_from_size(body: dict, subset: Optional[str], split: str) -> Optional[int]:
    size = body.get("size") or {}
    splits = [
        entry
        for entry in (size.get("splits") or [])
        if isinstance(entry, dict) and entry.get("split") == split
    ]
    if subset:
        splits = [entry for entry in splits if entry.get("config") == subset]
    elif len(splits) > 1:
        # With no name, load_dataset reads the "default" config; several named ones raise.
        splits = [entry for entry in splits if entry.get("config") == "default"]
    if len(splits) != 1:
        return None
    entry = splits[0]
    rows = entry.get("num_rows")
    if body.get("partial"):
        # A partial conversion's num_rows covers only that part, so use the full estimate.
        rows = entry.get("estimated_num_rows")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        return None
    return rows


def _fetch_hub_split_rows(
    server: str, dataset: str, subset: Optional[str], split: str, hf_token, timeout: float
) -> Optional[int]:
    import httpx

    params = {"dataset": dataset}
    if subset:
        params["config"] = subset
    try:
        response = httpx.get(
            f"{server}/size",
            params = params,
            headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else None,
            timeout = timeout,
        )
        if response.status_code != 200:
            return None
        body = response.json()
    except Exception as e:
        from hub.utils import download_registry
        logger.info(
            "Hub dataset row count unavailable: %s",
            download_registry.scrub_secrets(str(e), hf_token = hf_token),
        )
        return None
    return _split_rows_from_size(body, subset, split) if isinstance(body, dict) else None


def _cache_key(server: str, dataset: str, subset: Optional[str], split: str) -> tuple:
    return (server, dataset, subset or "", split)


def _cached_rows(key: tuple) -> Optional[int]:
    with _hub_rows_lock:
        hit = _hub_rows_cache.get(key)
        if hit is None:
            return None
        stamp, rows = hit
        if time.monotonic() - stamp > _HUB_ROWS_TTL_S:
            _hub_rows_cache.pop(key, None)
            return None
        _hub_rows_cache.move_to_end(key)
        return rows


def _store_rows(key: tuple, rows: Optional[int]) -> Optional[int]:
    # Misses and outages are not cached, so they are retried.
    if rows is not None:
        with _hub_rows_lock:
            _hub_rows_cache[key] = (time.monotonic(), rows)
            _hub_rows_cache.move_to_end(key)
            while len(_hub_rows_cache) > _HUB_ROWS_CACHE_MAX:
                _hub_rows_cache.popitem(last = False)
    return rows


def start_hub_split_rows(
    dataset: str,
    subset: Optional[str],
    split: Optional[str],
    hf_token,
    *,
    timeout: float = HUB_ROWS_TIMEOUT_S,
) -> Callable[[], Optional[int]]:
    """Use the getter's answer only after the gated preview read succeeded."""
    split = split or "train"
    try:
        server = _hub_rows_source()
    except Exception:
        server = None
    if server is None or not re.fullmatch(r"[\w.-]+", split):
        return lambda: None
    key = _cache_key(server, dataset, subset, split)
    cached = _cached_rows(key)
    if cached is not None:
        return lambda: cached
    started = time.monotonic()
    try:
        future: Future = _hub_rows_pool.submit(
            lambda: _store_rows(
                key, _fetch_hub_split_rows(server, dataset, subset, split, hf_token, timeout)
            )
        )
    except Exception:
        return lambda: None

    def result() -> Optional[int]:
        remaining = max(0.0, timeout - (time.monotonic() - started))
        try:
            return future.result(timeout = remaining)
        except Exception:
            return None

    return result


def _count_jsonl_lines(path: Path) -> Optional[int]:
    if path.stat().st_size > LINE_SCAN_MAX_BYTES:
        return None
    rows = _count_lines_by_block(path)
    if rows is None:
        with open(path, "rb") as handle:
            rows = sum(1 for line in handle if line.strip())
    return rows


def _count_lines_by_block(path: Path) -> Optional[int]:
    """Lines that hold more than whitespace. None: a line that starts with whitespace goes on in the next block."""
    import numpy as np

    spaces = np.frombuffer(b" \t\n\r\x0b\x0c", np.uint8)
    rows, at_start = 0, True
    with open(path, "rb") as handle:
        while block := handle.read(1 << 20):
            data = np.frombuffer(block, np.uint8)
            starts = np.flatnonzero(data == 10) + 1
            if at_start:
                starts = np.concatenate([[0], starts])
            at_start = block.endswith(b"\n")
            starts = starts[starts < len(data)]
            blank = np.isin(data[starts], spaces)
            rows += len(starts)
            for start in starts[blank].tolist():
                end = block.find(b"\n", start)
                if end < 0:
                    return None
                rows -= not block[start:end].strip()
    return rows


FIRST_LINE_MAX_BYTES = 1024 * 1024


def _first_non_blank_line(path: Path) -> Optional[bytes]:
    with open(path, "rb") as handle:
        while True:
            line = handle.readline(FIRST_LINE_MAX_BYTES + 1)
            if not line:
                return None
            if len(line) > FIRST_LINE_MAX_BYTES and not line.endswith(b"\n"):
                return line.lstrip()[:1] or None
            if line.strip():
                return line.strip()


def _count_json_rows(path: Path) -> Optional[int]:
    import json

    size = path.stat().st_size
    if size > max(JSON_ARRAY_MAX_BYTES, LINE_SCAN_MAX_BYTES):
        return None
    first = _first_non_blank_line(path)
    if first is None:
        return None
    if first.startswith(b"["):
        if path.stat().st_size > JSON_ARRAY_MAX_BYTES:
            return None
        with open(path, "rb") as handle:
            payload = json.load(handle)
        if isinstance(payload, list) and all(isinstance(row, dict) for row in payload):
            return len(payload)
        return None
    # JSONL as .json: line 1 must be a whole object (pretty-printed would miscount).
    try:
        if not isinstance(json.loads(first), dict):
            return None
    except ValueError:
        return None
    return _count_jsonl_lines(path)


def _count_csv_rows(path: Path) -> Optional[int]:
    """Counts with pandas, the CSV loader's parser; None over the cap."""
    if path.stat().st_size > CSV_PARSE_MAX_BYTES:
        return None
    import pandas as pd

    rows = 0
    # No usecols: a row with extra fields must raise here as it does in the load.
    with pd.read_csv(
        path,
        dtype = str,
        keep_default_na = False,
        chunksize = 200_000,
    ) as chunks:
        for chunk in chunks:
            rows += len(chunk)
    return rows


# Caches None answers, never read errors (those must retry).
_LOCAL_ROWS_CACHE_MAX = 32
_local_rows_cache: "OrderedDict[tuple, Optional[int]]" = OrderedDict()
_local_rows_lock = threading.Lock()


def _local_rows_key(path: Path) -> Optional[tuple]:
    try:
        stat = path.stat()
        resolved = str(path.resolve())
    except Exception:
        return None
    caps = (LINE_SCAN_MAX_BYTES, CSV_PARSE_MAX_BYTES, JSON_ARRAY_MAX_BYTES, FIRST_LINE_MAX_BYTES)
    # ctime still moves (POSIX) when a same-size rewrite resets mtime.
    return (
        resolved,
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
        caps,
    )


def count_local_file_rows(path: Path) -> Optional[int]:
    key = _local_rows_key(path)
    if key is not None:
        with _local_rows_lock:
            if key in _local_rows_cache:
                _local_rows_cache.move_to_end(key)
                return _local_rows_cache[key]
    try:
        rows = _count_local_file_rows(path)
    except Exception:
        return None
    if key is not None:
        with _local_rows_lock:
            _local_rows_cache[key] = rows
            _local_rows_cache.move_to_end(key)
            while len(_local_rows_cache) > _LOCAL_ROWS_CACHE_MAX:
                _local_rows_cache.popitem(last = False)
    return rows


def _count_local_file_rows(path: Path) -> Optional[int]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = _count_jsonl_lines(path)
    elif suffix == ".json":
        rows = _count_json_rows(path)
    elif suffix == ".csv":
        rows = _count_csv_rows(path)
    else:
        return None
    return rows if rows and rows > 0 else None
