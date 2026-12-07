# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fetch one large Hub file over several HTTP Range connections for the worker's HTTP transport.

``install()`` replaces ``huggingface_hub.file_download.http_get`` with a version that fetches fixed-size
chunks in parallel but appends them to the caller's handle strictly in order, so the ``.incomplete``
partial is always a contiguous prefix and resumes after a SIGKILL exactly as with the stock writer.
Anything unexpected (Range ignored, 404, auth failure, no progress for ``NO_PROGRESS_LIMIT``) hands the
rest of the file to the stock ``http_get`` at the right ``resume_size``. Off under a download speed
limit (that path paces one stream), on huggingface_hub < 1.0, or with ``UNSLOTH_HTTP_RANGES=0``.
"""

from __future__ import annotations

import copy
import inspect
import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

CHUNK = 16 << 20
WINDOW = 12  # chunks buffered ahead of the write head: bounds RAM at WINDOW * CHUNK per file
MIN_FILE = 64 << 20
SLOW_BPS = 256 << 10
SLOW_WINDOW = 5.0
READ_TIMEOUT = 15.0
HEDGE_SCAN = 3
HEDGE_AFTER = 5.0  # a chunk near the write head this old and slower than HEDGE_BPS is raced on another connection
HEDGE_BPS = 1 << 20
MAX_HEAD_FETCHERS = 3
NO_PROGRESS_LIMIT = 180.0
CDN_URL_TTL = 1800.0
DEFAULT_CONNECTIONS = 8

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


def _hub_supported(file_download) -> bool:
    # 0.x streams through requests and takes ``proxies``; the chunk fetcher needs the 1.x httpx session.
    try:
        import httpx  # noqa: F401
        from huggingface_hub import __version__

        if int(__version__.split(".")[0]) < 1:
            return False
        params = inspect.signature(file_download.http_get).parameters
        bar = inspect.signature(file_download._get_progress_bar_context).parameters
    except Exception:  # noqa: BLE001
        return False
    return {"resume_size", "headers", "expected_size", "tqdm_class"} <= set(
        params
    ) and "tqdm_class" in bar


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
    url, temp_file, resume_size, headers, expected_size, displayed_filename, tqdm_class, workers, fd
) -> int:
    """Return the absolute size written (``resume_size`` plus appended bytes)."""
    import httpx
    from huggingface_hub.utils import get_session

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
    cond = threading.Condition()
    state = {"next": 0, "head": 0, "abort": None, "retry": set()}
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
            t_last, win = time.monotonic(), 0
            for b in r.iter_bytes(256 << 10):
                buf += b
                win += len(b)
                if len(buf) > received.get(i, 0):
                    received[i] = len(buf)
                if beat["fn"] is not None:
                    beat["fn"](len(b))
                now = time.monotonic()
                if now - t_last >= SLOW_WINDOW:
                    if win / (now - t_last) < SLOW_BPS:
                        raise TimeoutError("slow connection")
                    t_last, win = now, 0
                with cond:
                    if i < state["head"] or i in done or state["abort"]:
                        return b""
        if len(buf) != end - start + 1:
            raise IOError(f"short read {len(buf)} != {end - start + 1}")
        return bytes(buf)

    def claim(i):
        inflight[i] = inflight.get(i, 0) + 1
        attempt_at[i] = time.monotonic()
        return i

    def lagging(j, now):
        if j in done or inflight.get(j, 0) >= MAX_HEAD_FETCHERS:
            return False
        age = now - attempt_at.get(j, now)
        return age > HEDGE_AFTER and received.get(j, 0) < HEDGE_BPS * age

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
        try:
            data = fetch(i)
            with cond:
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
                    while state["head"] < n and state["head"] not in done and not state["abort"]:
                        cond.wait(0.25)
                        now = time.monotonic()
                        if now - stalled > NO_PROGRESS_LIMIT:
                            state["abort"] = "no progress"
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
