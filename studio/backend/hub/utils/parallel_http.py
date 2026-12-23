# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fetch one large Hub file over several HTTP Range connections for the worker's HTTP transport.

``install()`` replaces ``huggingface_hub.file_download.http_get`` with a version that fetches fixed-size
chunks in parallel but appends them to the caller's handle strictly in order, so the ``.incomplete``
partial is always a contiguous prefix and resumes after a SIGKILL exactly as with the stock writer.
Anything unexpected (Range ignored, 404, auth failure, no progress for ``NO_PROGRESS_LIMIT``) or RAM / CPU
pressure (see ``_Pressure``) hands the rest of the file to the stock single-stream ``http_get`` at the right
``resume_size``. Off under a download speed
limit (that path paces one stream), on huggingface_hub other than 1.x / 2.x, or with ``UNSLOTH_HTTP_RANGES=0``.
"""

from __future__ import annotations

import copy
import inspect
import logging
import math
import os
import statistics
import threading
import time
from collections import deque

logger = logging.getLogger(__name__)

CHUNK = 16 << 20
WINDOW = 12  # chunks buffered ahead of the write head: bounds RAM at WINDOW * CHUNK per file
MIN_FILE = 64 << 20
SLOW_LINK_BPS = (
    1 << 20
)  # all connections together below this over SLOW_LINK_WINDOW: one stream is as good
SLOW_LINK_WINDOW = 10.0
READ_TIMEOUT = 15.0
HEDGE_SCAN = 3
HEDGE_AFTER = 5.0  # a chunk near the write head this old, under HEDGE_BPS and silent or behind its peers is raced on another connection
HEDGE_BPS = 1 << 20
HEDGE_SHARE = 0.5  # of its peers' speed: on a slow line every chunk is under HEDGE_BPS
MAX_HEAD_FETCHERS = 3
NO_PROGRESS_LIMIT = 180.0
CDN_URL_TTL = 1800.0
DEFAULT_CONNECTIONS = 8
RAM_FLOOR = (
    1 << 30
)  # available RAM, on top of this download's own window, below which one stream is used
CPU_BUSY_PERCENT = 95.0
CPU_BUSY_SAMPLES = 3
PRESSURE_EVERY = 2.0

_installed = False
_file_slots = threading.BoundedSemaphore(2)


class _Abort(Exception):
    pass


def _enabled() -> bool:
    if os.environ.get("UNSLOTH_HTTP_RANGES", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        from utils.download_speed_limit import (
            DOWNLOAD_SPEED_LIMIT_ENV,
            speed_limit_bytes_per_second,
        )
        if speed_limit_bytes_per_second(os.environ.get(DOWNLOAD_SPEED_LIMIT_ENV)):
            return False
    except Exception:  # noqa: BLE001 - no speed limit module means no limit to honour
        pass
    return True


def _connections() -> int:
    try:
        n = int(os.environ.get("UNSLOTH_HTTP_RANGE_CONNECTIONS") or DEFAULT_CONNECTIONS)
    except ValueError:
        n = DEFAULT_CONNECTIONS
    return max(2, min(32, n))


def _http_module():
    """The module whose Client ``get_session()`` returns (1.x httpx, 2.x httpx2), or None for an unsupported hub."""
    from huggingface_hub import __version__

    major = int(__version__.split(".")[0])
    if major == 1:
        import httpx
        return httpx
    if major == 2:
        import httpx2
        return httpx2
    return None


def _hub_supported(file_download) -> bool:
    # 0.x streams through requests; 1.x and 2.x stream through httpx / httpx2, which share the API used below.
    try:
        if _http_module() is None:
            return False
        params = inspect.signature(file_download.http_get).parameters
        bar = inspect.signature(file_download._get_progress_bar_context).parameters
    except Exception:  # noqa: BLE001
        return False
    return {"resume_size", "headers", "expected_size", "tqdm_class"} <= set(
        params
    ) and "tqdm_class" in bar


class _Pressure:
    """Whether RAM or CPU is too tight for parallel buffers; psutil missing means no verdict."""

    def __init__(self):
        try:
            import psutil
            self._psutil = psutil
            psutil.cpu_percent(interval = None)
        except Exception:  # noqa: BLE001
            self._psutil = None
        self._busy = 0
        self._checked = 0.0

    def ram_reason(self):
        if self._psutil is None:
            return None
        try:
            available = self._psutil.virtual_memory().available
        except Exception:  # noqa: BLE001
            return None
        if available < RAM_FLOOR + WINDOW * CHUNK:
            return f"low RAM ({available >> 20} MiB available)"
        return None

    def check(self, now = None):
        now = time.monotonic() if now is None else now
        if now - self._checked < PRESSURE_EVERY:
            return None
        self._checked = now
        reason = self.ram_reason()
        if reason or self._psutil is None:
            return reason
        try:
            busy = self._psutil.cpu_percent(interval = None) >= CPU_BUSY_PERCENT
        except Exception:  # noqa: BLE001
            return None
        self._busy = self._busy + 1 if busy else 0
        if self._busy >= CPU_BUSY_SAMPLES:
            return "CPU busy"
        return None


def install() -> bool:
    global _installed
    if _installed or not _enabled():
        return _installed
    from huggingface_hub import constants, file_download

    stock = file_download.http_get
    if getattr(stock, "_unsloth_parallel", False):
        _installed = True
        return True
    if not _hub_supported(file_download):
        return False
    workers = _connections()

    def http_get(
        url,
        temp_file,
        *,
        resume_size = 0,
        headers = None,
        expected_size = None,
        displayed_filename = None,
        tqdm_class = None,
        _tqdm_bar = None,
        **kwargs,
    ):
        def fallback(start):
            return stock(
                url,
                temp_file,
                resume_size = start,
                headers = headers,
                expected_size = expected_size,
                displayed_filename = displayed_filename,
                tqdm_class = tqdm_class,
                _tqdm_bar = _tqdm_bar,
                **kwargs,
            )

        if (
            expected_size is None
            or expected_size - resume_size < MIN_FILE
            or _tqdm_bar is not None
            or (headers and "Range" in headers)
            or (resume_size == 0 and expected_size > constants.MAX_HTTP_DOWNLOAD_SIZE)
        ):
            return fallback(resume_size)
        pressure = _Pressure()
        reason = pressure.ram_reason()
        if reason:
            logger.info(
                "parallel_http: %s, downloading %s over one stream",
                reason,
                displayed_filename or url,
            )
            return fallback(resume_size)
        with _file_slots:
            written = _parallel(
                url,
                temp_file,
                resume_size,
                headers,
                expected_size,
                displayed_filename,
                tqdm_class,
                workers,
                file_download,
                pressure,
            )
        if written < expected_size:
            logger.warning(
                "parallel_http: continuing %s with the stock writer from byte %s",
                displayed_filename or url,
                written,
            )
            return fallback(written)

    http_get._unsloth_parallel = True
    http_get._stock = stock
    file_download.http_get = http_get
    _installed = True
    logger.info("parallel_http: parallel Range downloads enabled (%s connections)", workers)
    return True


def _parallel(
    url,
    temp_file,
    resume_size,
    headers,
    expected_size,
    displayed_filename,
    tqdm_class,
    workers,
    fd,
    pressure = None,
) -> int:
    """Return the absolute size written (``resume_size`` plus appended bytes)."""
    from huggingface_hub.utils import get_session

    httpx = _http_module()
    session = get_session()
    base_headers = copy.deepcopy(headers) or {}
    base_headers["Accept-Encoding"] = "identity"
    timeout = httpx.Timeout(20.0, read = READ_TIMEOUT)

    def origin(u):
        u = httpx.URL(u)
        return u.scheme, u.host, u.port

    hub_origin = origin(url)

    # Resolve the Hub redirect once (again on expiry), so chunks go straight to the CDN; the token never leaves the Hub host.
    cdn = {"url": None, "at": 0.0, "headers": base_headers}
    cdn_lock = threading.Lock()

    def resolve(force = False):
        with cdn_lock:
            if cdn["url"] and not force and time.monotonic() - cdn["at"] < CDN_URL_TTL:
                return cdn["url"], cdn["headers"]
            target, hdrs = url, base_headers
            for _ in range(5):
                r = session.head(target, headers = hdrs, timeout = timeout, follow_redirects = False)
                loc = r.headers.get("Location")
                if r.status_code in (301, 302, 303, 307, 308) and loc:
                    target = str(httpx.URL(target).join(loc))
                    if origin(target) != hub_origin:
                        hdrs = {
                            k: v for k, v in base_headers.items() if k.lower() != "authorization"
                        }
                    continue
                break
            if r.status_code in (401, 403, 404, 410):
                raise _Abort(f"HTTP {r.status_code} resolving the download URL")
            cdn.update(url = target, headers = hdrs, at = time.monotonic())
            return target, hdrs

    starts = list(range(resume_size, expected_size, CHUNK))
    n = len(starts)
    done: dict[int, bytes] = {}
    inflight: dict[int, int] = {}
    attempt_at: dict[int, float] = {}
    received: dict[int, int] = {}
    heard_at: dict[int, float] = {}
    speeds: deque[float] = deque(maxlen = 3)  # few, so a line that speeds up shows at once
    cond = threading.Condition()
    state = {"next": 0, "head": 0, "abort": None, "retry": set(), "bytes": 0}
    link = {"at": time.monotonic(), "bytes": 0}

    def health(now):
        # Slow everywhere means the line, not one CDN edge, is the limit: drop to one stream rather than churn.
        if now - link["at"] >= SLOW_LINK_WINDOW:
            rate = (state["bytes"] - link["bytes"]) / (now - link["at"])
            link.update(at = now, bytes = state["bytes"])
            if rate < SLOW_LINK_BPS:
                return f"slow link ({rate / 1024:.0f} KiB/s over all connections)"
        return pressure.check(now) if pressure is not None else None

    beat = {"fn": None}

    def fetch(i):
        start = starts[i]
        end = min(expected_size, start + CHUNK) - 1
        target, hdrs = resolve()
        h = dict(hdrs)
        h["Range"] = f"bytes={start}-{end}"
        buf = bytearray()
        with session.stream("GET", target, headers = h, timeout = timeout, follow_redirects = True) as r:
            if r.status_code == 200:
                raise _Abort("server ignored Range")
            if r.status_code in (401, 403, 410):
                resolve(force = True)
                raise IOError(f"HTTP {r.status_code}")
            if r.status_code == 404:
                raise _Abort("HTTP 404")
            if r.status_code == 429:
                time.sleep(5)
                raise IOError("HTTP 429")
            r.raise_for_status()
            for b in r.iter_bytes(256 << 10):
                buf += b
                heard_at[i] = time.monotonic()
                if len(buf) > received.get(i, 0):
                    received[i] = len(buf)
                if beat["fn"] is not None:
                    beat["fn"](len(b))
                with cond:
                    state["bytes"] += len(b)
                    if i < state["head"] or i in done or state["abort"]:
                        return b""
        if len(buf) != end - start + 1:
            raise IOError(f"short read {len(buf)} != {end - start + 1}")
        return bytes(buf)

    def claim(i):
        inflight[i] = inflight.get(i, 0) + 1
        attempt_at[i] = time.monotonic()
        return i

    def peer_speed(j, now):
        # The faster of finished and live chunks: the lagging one can be the only one in flight, and
        # finished ones can predate a faster line.
        live = [
            received.get(k, 0) / age
            for k, count in inflight.items()
            if count and k != j and (age := now - attempt_at[k]) > HEDGE_AFTER / 2
        ]
        return max((statistics.median(s) for s in (speeds, live) if s), default = math.inf)

    def lagging(j, now):
        if j in done or inflight.get(j, 0) >= MAX_HEAD_FETCHERS:
            return False
        began = attempt_at.get(j, now)
        age = now - began
        rate = received.get(j, 0) / max(age, 0.001)
        if age <= HEDGE_AFTER or rate >= HEDGE_BPS:
            return False
        silent = now - heard_at.get(j, began) > HEDGE_AFTER
        return silent or rate < HEDGE_SHARE * peer_speed(j, now)

    def take():
        # Failed chunks first, then lagging chunks right after the write head, then new ones.
        with cond:
            while True:
                head = state["head"]
                if state["abort"] or head >= n:
                    return None
                while state["retry"]:
                    i = state["retry"].pop()
                    if i not in done and i >= head:
                        return claim(i)
                now = time.monotonic()
                for j in range(head, min(state["next"], head + HEDGE_SCAN)):
                    if lagging(j, now):
                        return claim(j)
                i = state["next"]
                if i < n and i < head + WINDOW:
                    state["next"] += 1
                    return claim(i)
                cond.wait(0.25)

    def run(i):
        started = time.monotonic()
        try:
            data = fetch(i)
            with cond:
                if len(data) == CHUNK:  # a short last chunk times the request, not the line
                    speeds.append(len(data) / max(time.monotonic() - started, 0.001))
                if data and i not in done and i >= state["head"]:
                    done[i] = data
                cond.notify_all()
        except _Abort as e:
            with cond:
                state["abort"] = str(e)
                cond.notify_all()
        except Exception:  # noqa: BLE001 - the chunk is fetched again
            with cond:
                if i not in done and i >= state["head"]:
                    state["retry"].add(i)
                cond.notify_all()
            time.sleep(0.5)
        finally:
            with cond:
                inflight[i] = max(0, inflight.get(i, 1) - 1)

    def worker():
        while True:
            i = take()
            if i is None:
                return
            run(i)

    def rescue(i):
        # An extra connection outside the pool for the chunk the writer is blocked on.
        with cond:
            if i < state["head"] or not lagging(i, time.monotonic()):
                return
            claim(i)
        threading.Thread(
            target = run, args = (i,), daemon = True, name = f"parallel_http-rescue-{i}"
        ).start()

    name = displayed_filename or url
    if len(name) > 40:
        name = f"(…){name[-40:]}"
    position = resume_size
    threads = [
        threading.Thread(target = worker, daemon = True, name = f"parallel_http-{k}")
        for k in range(workers)
    ]
    progress_cm = fd._get_progress_bar_context(
        desc = name,
        log_level = fd.logger.getEffectiveLevel(),
        total = expected_size,
        initial = resume_size,
        name = "huggingface_hub.http_get",
        tqdm_class = tqdm_class,
        _tqdm_bar = None,
    )
    with progress_cm as progress:
        transfer = getattr(progress, "update_transfer", None)
        beat["fn"] = transfer if callable(transfer) else None
        for t in threads:
            t.start()
        try:
            while True:
                stalled = time.monotonic()
                with cond:
                    reason = health(stalled)
                    if reason:
                        state["abort"] = reason
                    while state["head"] < n and state["head"] not in done and not state["abort"]:
                        cond.wait(0.25)
                        now = time.monotonic()
                        if now - stalled > NO_PROGRESS_LIMIT:
                            state["abort"] = "no progress"
                            break
                        reason = health(now)
                        if reason:
                            state["abort"] = reason
                            break
                        h = state["head"]
                        if lagging(h, now):
                            cond.release()
                            try:
                                rescue(h)
                            finally:
                                cond.acquire()
                    if state["head"] >= n or state["abort"]:
                        break
                    data = done.pop(state["head"])
                    received.pop(state["head"], None)
                    state["head"] += 1
                    cond.notify_all()
                temp_file.write(data)
                position += len(data)
                progress.update(len(data))
        finally:
            with cond:
                if state["head"] < n and not state["abort"]:
                    state["abort"] = "stopped"
                cond.notify_all()
            temp_file.flush()
    if state["abort"] and position < expected_size:
        logger.warning(
            "parallel_http: %s stopped at %s/%s (%s)", name, position, expected_size, state["abort"]
        )
    return position
