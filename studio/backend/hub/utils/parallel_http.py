# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fetch one large Hub file over several HTTP Range connections for the worker's HTTP transport.

``install()`` replaces ``huggingface_hub.file_download.http_get`` with a version that fetches fixed-size
chunks in parallel but appends them to the caller's handle strictly in order, so the ``.incomplete``
partial is always a contiguous prefix and resumes after a SIGKILL exactly as with the stock writer.
Anything unexpected (Range ignored, 404, auth failure, no progress for ``NO_PROGRESS_LIMIT``) hands the rest
of the file to the stock single-stream ``http_get`` at the right ``resume_size``. RAM / CPU pressure (see
``_Pressure``) and a slow link drop every buffer and do the same, but only until they clear (see
``_SingleStream``). Off under a download speed limit (that path paces one stream), on huggingface_hub other
than 1.x / 2.x, or with ``UNSLOTH_HTTP_RANGES=0``.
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
# Going back to parallel ranges asks for more than staying on them did, so a machine at the limit does not flap.
RAM_CLEAR_WINDOWS = (
    3  # free windows above RAM_FLOOR: the one to refill, one to keep, one for a second file
)
CPU_CLEAR_PERCENT = 90.0
CLEAR_FOR = (
    10.0  # every sample clean this long; this and the slow-link waits double per drop, up to 8x
)
RETURN_GAIN = 1.25  # times the one stream's speed; below it the line is the limit and one stream ends the file
MAX_RETURNS = 6  # per file; each later drop costs the chunks in flight again
SLOW_LINK_CLEAR_WINDOWS = 2  # in a row at twice SLOW_LINK_BPS
SLOW_LINK_PROBE = (
    300.0  # one stream can be the slow part, so ranges are tried again after this long anyway
)
RETRY_WAIT = 0.5
REFUSED_WAIT = 5.0  # after a 429 or 503

_installed = False
_file_slots = threading.BoundedSemaphore(2)


class _Abort(Exception):
    pass


class _Refused(Exception):
    """HTTP 429 or 503: this server wants fewer requests."""


class _Recovered(Exception):
    """Ends the stock writer between two writes: parallel ranges take over from there."""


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
            self._busy = 0
            return "CPU busy"
        return None

    def cleared(self, now):
        """None between samples, else whether this one leaves room for the buffers and connections again."""
        if now - self._checked < PRESSURE_EVERY:
            return None
        self._checked = now
        if self._psutil is None:
            return True
        try:
            busy = self._psutil.cpu_percent(interval = None) >= CPU_CLEAR_PERCENT
            available = self._psutil.virtual_memory().available
        except Exception:  # noqa: BLE001
            return False
        return not busy and available >= RAM_FLOOR + RAM_CLEAR_WINDOWS * WINDOW * CHUNK


class _Source:
    """One file's link for all its connections: the Hub redirect is resolved once (again on expiry), so chunks go
    straight to the CDN; the token never leaves the Hub host."""

    def __init__(self, url, headers):
        self._httpx = _http_module()
        self._url = url
        self._headers = copy.deepcopy(headers) or {}
        self._headers["Accept-Encoding"] = "identity"
        self._timeout = self._httpx.Timeout(20.0, read = READ_TIMEOUT)
        self._lock = threading.Lock()
        self._link = None
        self._at = self._quiet_until = 0.0

    def _origin(self, url):
        url = self._httpx.URL(url)
        return url.scheme, url.host, url.port

    def resolve(self, stale = None):
        """The link and its headers; ``stale`` is one the server no longer takes."""
        from huggingface_hub.utils import get_session
        with self._lock:
            now = time.monotonic()
            if self._link and self._link[0] != stale and now - self._at < CDN_URL_TTL:
                return self._link
            if now < self._quiet_until:
                raise _Refused
            target, headers = self._url, self._headers
            for _ in range(5):
                r = get_session().head(
                    target, headers = headers, timeout = self._timeout, follow_redirects = False
                )
                loc = r.headers.get("Location")
                if r.status_code in (301, 302, 303, 307, 308) and loc:
                    target = str(self._httpx.URL(target).join(loc))
                    if self._origin(target) != self._origin(self._url):
                        headers = {
                            k: v for k, v in self._headers.items() if k.lower() != "authorization"
                        }
                    continue
                break
            if r.status_code in (401, 403, 404, 410):
                raise _Abort(f"HTTP {r.status_code} resolving the download URL")
            if r.status_code in (429, 503):
                self._quiet_until = time.monotonic() + REFUSED_WAIT
                raise _Refused
            self._link, self._at = (target, headers), time.monotonic()
            return self._link

    def stream(self, start, end):
        """The link used and the response of a GET for these bytes."""
        from huggingface_hub.utils import get_session

        target, headers = self.resolve()
        return target, get_session().stream(
            "GET",
            target,
            headers = {**headers, "Range": f"bytes={start}-{end}"},
            timeout = self._timeout,
            follow_redirects = True,
        )

    def serves(self, position):
        """Whether a new connection gets the bytes from here. A server without Range support or an expired link
        would lose the stream that works."""
        try:
            for _ in range(2):
                target, response = self.stream(position, position)
                with response as r:
                    if r.status_code not in (401, 403, 410):
                        return r.status_code == 206
                self.resolve(stale = target)
        except Exception:  # noqa: BLE001
            pass
        return False


class _SingleStream:
    """The caller's handle while the stock writer downloads: raises ``_Recovered`` after a write once the pressure
    has cleared, with one of ``_file_slots`` held. ``final`` never does."""

    def __init__(
        self,
        temp_file,
        position,
        expected_size,
        pressure,
        drops,
        slow,
        thrown,
        threads,
        source,
        final = False,
    ):
        self._file = temp_file
        self._source = source
        self._final = final
        self._origin = temp_file.tell() - position
        self._expected_size = expected_size
        self._pressure = pressure
        self._backoff = 1 << min(drops - 1, 3)
        self._slow = slow
        self._threads = threads
        self._clean_since = None
        self._fast = 0
        self._began = self._link_at = time.monotonic()
        self._link_bytes = 0
        self.rate = None
        # As much as the drop threw away comes over this stream first, so repeated drops cannot eat the gain.
        self._debt = thrown

    def __getattr__(self, name):
        return getattr(self._file, name)

    @property
    def position(self):
        return self._file.tell() - self._origin

    def write(self, data):
        written = self._file.write(data)
        self._debt -= len(data)
        self._link_bytes += len(data)
        if self._cleared(time.monotonic()):
            raise _Recovered
        return written

    def _cleared(self, now):
        # Over 8: the server did not serve another connection after the longest wait either.
        if self._final or self._backoff > 8:
            return False
        clear = self._pressure.cleared(now)
        if clear is None:
            return False
        if not clear:
            self._clean_since = None
        elif self._clean_since is None:
            self._clean_since = now
        if now - self._link_at >= SLOW_LINK_WINDOW:
            self.rate = self._link_bytes / (now - self._link_at)
            self._fast = self._fast + 1 if self.rate >= 2 * SLOW_LINK_BPS else 0
            self._link_at, self._link_bytes = now, 0
        if not (
            self._clean_since is not None
            and now - self._clean_since >= CLEAR_FOR * self._backoff
            and (
                not self._slow
                or self._fast >= SLOW_LINK_CLEAR_WINDOWS * self._backoff
                or now - self._began >= SLOW_LINK_PROBE * self._backoff
            )
            and self._debt <= 0
            and self._expected_size - self.position >= MIN_FILE
            # A connection still waiting for its read timeout holds its part of the dropped window.
            and not any(t.is_alive() for t in self._threads)
            and _file_slots.acquire(blocking = False)
        ):
            return False
        if self._source.serves(self.position):
            return True
        _file_slots.release()
        self._backoff *= 2
        self._clean_since = None
        return False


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
        if (
            expected_size is None
            or expected_size - resume_size < MIN_FILE
            or _tqdm_bar is not None
            or (headers and "Range" in headers)
            or (resume_size == 0 and expected_size > constants.MAX_HTTP_DOWNLOAD_SIZE)
        ):
            return stock(
                url,
                temp_file,
                resume_size = resume_size,
                headers = headers,
                expected_size = expected_size,
                displayed_filename = displayed_filename,
                tqdm_class = tqdm_class,
                _tqdm_bar = _tqdm_bar,
                **kwargs,
            )
        name = displayed_filename or url
        source = _Source(url, headers)

        def one_stream(handle, progress, own_url):
            # The chunks' link, so a dip costs the Hub no request; the caller's own URL once that link fails.
            waits = [8, 4, 2, 1]
            while True:
                target, target_headers = url, headers
                if not own_url:
                    try:
                        target, target_headers = source.resolve()
                    except Exception:  # noqa: BLE001 - the stock writer retries or names the reason
                        own_url = True
                try:
                    return stock(
                        target,
                        handle,
                        resume_size = handle.position,
                        headers = target_headers,
                        expected_size = expected_size,
                        displayed_filename = name,
                        tqdm_class = tqdm_class,
                        _tqdm_bar = progress,
                        **kwargs,
                    )
                except _http_module().HTTPError as e:
                    status = getattr(getattr(e, "response", None), "status_code", None)
                    if status == 503 and waits:
                        time.sleep(waits.pop())  # the chunks' connections may still count
                    elif status is None or own_url:
                        raise
                    else:
                        own_url = True

        pressure = _Pressure()
        position = resume_size
        threads: list[threading.Thread] = []
        drops = 0
        single_rate = None
        reason = pressure.ram_reason()
        slow, thrown = False, 0
        parallel = not reason
        if parallel:
            _file_slots.acquire()
        try:
            with _progress_bar(
                file_download, name, expected_size, resume_size, tqdm_class
            ) as progress:
                while True:
                    if parallel:
                        position, reason, slow, thrown = _parallel(
                            source,
                            temp_file,
                            position,
                            expected_size,
                            name,
                            progress,
                            workers,
                            pressure,
                            threads,
                            single_rate,
                        )
                        parallel = False
                        _file_slots.release()
                        if position >= expected_size:
                            return
                    drops += 1
                    logger.warning(
                        "parallel_http: continuing %s with the stock writer from byte %s%s",
                        name,
                        position,
                        f" ({reason})" if reason else "",
                    )
                    final = not reason or drops > MAX_RETURNS
                    handle = _SingleStream(
                        temp_file,
                        position,
                        expected_size,
                        pressure,
                        drops,
                        slow,
                        thrown,
                        threads,
                        source,
                        final,
                    )
                    try:
                        return one_stream(handle, progress, own_url = final)
                    except _Recovered:
                        parallel = True
                    position, single_rate = handle.position, handle.rate
                    threads.clear()
                    logger.warning(
                        "parallel_http: %s cleared, back to %s connections for %s from byte %s",
                        reason,
                        workers,
                        name,
                        position,
                    )
        finally:
            if parallel:
                _file_slots.release()

    http_get._unsloth_parallel = True
    http_get._stock = stock
    file_download.http_get = http_get
    _installed = True
    logger.info("parallel_http: parallel Range downloads enabled (%s connections)", workers)
    return True


def _progress_bar(fd, name, total, initial, tqdm_class):
    if len(name) > 40:
        name = f"(…){name[-40:]}"
    return fd._get_progress_bar_context(
        desc = name,
        log_level = fd.logger.getEffectiveLevel(),
        total = total,
        initial = initial,
        name = "huggingface_hub.http_get",
        tqdm_class = tqdm_class,
        _tqdm_bar = None,
    )


def _parallel(
    source,
    temp_file,
    resume_size,
    expected_size,
    name,
    progress,
    workers,
    pressure,
    threads,
    single_rate = None,
):
    """Return the absolute size written (``resume_size`` plus appended bytes), the passing reason it stopped for
    (None: done or for good), whether that was the slow link, and the bytes received but not written."""
    starts = list(range(resume_size, expected_size, CHUNK))
    n = len(starts)
    done: dict[int, bytes] = {}
    inflight: dict[int, int] = {}
    attempt_at: dict[int, float] = {}
    received: dict[int, int] = {}
    heard_at: dict[int, float] = {}
    speeds: deque[float] = deque(maxlen = 3)  # few, so a line that speeds up shows at once
    cond = threading.Condition()
    state = {
        "next": 0,
        "head": 0,
        "abort": None,
        "retry": set(),
        "bytes": 0,
        "end": n,
        "refused": 0,
    }
    passing = {"reason": None, "slow": False}
    link = {"at": time.monotonic(), "bytes": 0}

    def health(now):
        nonlocal single_rate
        # Slow everywhere means the line, not one CDN edge, is the limit: drop to one stream rather than churn.
        reason = None
        if now - link["at"] >= SLOW_LINK_WINDOW:
            got = state["bytes"] - link["bytes"]
            rate = got / (now - link["at"])
            link.update(at = now, bytes = state["bytes"])
            wanted = RETURN_GAIN * single_rate if single_rate else 0
            single_rate = None
            refused, state["refused"] = state["refused"], 0
            if rate < max(SLOW_LINK_BPS, wanted) and (refused or (not got and state["end"] < n)):
                # The server, not the line: no reason in ``passing``, so one stream ends the file.
                state["abort"] = f"more connections bring nothing, {refused} refused"
                return state["abort"]
            if rate < wanted:
                state["end"] = state["next"]  # finish what is on its way, throw nothing away
            if rate < SLOW_LINK_BPS and state["end"] == n:
                reason = f"slow link ({rate / 1024:.0f} KiB/s over all connections)"
                passing["slow"] = True
        reason = reason or pressure.check(now)
        if reason:
            passing["reason"] = state["abort"] = reason
        return reason

    beat = {"fn": None}

    def fetch(i):
        start = starts[i]
        end = min(expected_size, start + CHUNK) - 1
        buf = bytearray()
        target, response = source.stream(start, end)
        with response as r:
            if r.status_code == 200:
                raise _Abort("server ignored Range")
            if r.status_code in (401, 403, 410):
                source.resolve(stale = target)
                raise IOError(f"HTTP {r.status_code}")
            if r.status_code == 404:
                raise _Abort("HTTP 404")
            if r.status_code in (429, 503):
                with cond:
                    state["refused"] += 1
                raise _Refused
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
                if state["abort"] or head >= state["end"]:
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
                if i < state["end"] and i < head + WINDOW:
                    state["next"] += 1
                    return claim(i)
                cond.wait(0.25)

    def run(i):
        started = time.monotonic()
        wait = 0
        try:
            data = fetch(i)
            with cond:
                if len(data) == CHUNK:  # a short last chunk times the request, not the line
                    speeds.append(len(data) / max(time.monotonic() - started, 0.001))
                if data and i not in done and i >= state["head"] and not state["abort"]:
                    done[i] = data
                cond.notify_all()
        except _Abort as e:
            with cond:
                state["abort"] = str(e)
                cond.notify_all()
        except Exception as e:  # noqa: BLE001 - the chunk is fetched again
            wait = REFUSED_WAIT if isinstance(e, _Refused) else RETRY_WAIT
            with cond:
                if i not in done and i >= state["head"]:
                    state["retry"].add(i)
                cond.notify_all()
        finally:
            with cond:
                inflight[i] = max(0, inflight.get(i, 1) - 1)
                cond.wait_for(lambda: state["abort"] or state["head"] >= state["end"], wait)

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
        t = threading.Thread(target = run, args = (i,), daemon = True, name = f"parallel_http-rescue-{i}")
        t.start()
        threads.append(t)

    position = resume_size
    threads += [
        threading.Thread(target = worker, daemon = True, name = f"parallel_http-{k}")
        for k in range(workers)
    ]
    transfer = getattr(progress, "update_transfer", None)
    beat["fn"] = transfer if callable(transfer) else None
    for t in threads:
        t.start()
    try:
        while True:
            stalled = time.monotonic()
            with cond:
                health(stalled)
                while (
                    state["head"] < state["end"]
                    and state["head"] not in done
                    and not state["abort"]
                ):
                    cond.wait(0.25)
                    now = time.monotonic()
                    if now - stalled > NO_PROGRESS_LIMIT:
                        state["abort"] = "no progress"
                        break
                    if health(now):
                        break
                    h = state["head"]
                    if lagging(h, now):
                        cond.release()
                        try:
                            rescue(h)
                        finally:
                            cond.acquire()
                if state["head"] >= state["end"] or state["abort"]:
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
                state["abort"] = "stopped" if state["end"] == n else "no faster than one stream"
            done.clear()
            cond.notify_all()
        temp_file.flush()
    if state["abort"] and position < expected_size:
        logger.warning(
            "parallel_http: %s stopped at %s/%s (%s)", name, position, expected_size, state["abort"]
        )
    thrown = max(0, state["bytes"] - (position - resume_size))
    reason = passing["reason"] if state["end"] == n else None
    return position, reason, passing["slow"], thrown
