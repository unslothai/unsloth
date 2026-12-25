# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The HTTP worker fetches one large file over parallel Range requests, writes it in order, resumes after a kill, and falls back to the stock writer."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

huggingface_hub = pytest.importorskip("huggingface_hub")
if int(huggingface_hub.__version__.split(".")[0]) < 1:
    pytest.skip("parallel Range downloads need huggingface_hub >= 1.0", allow_module_level = True)

from huggingface_hub import file_download

from hub.utils import parallel_http

_PAYLOAD = os.urandom(5 * 1024 * 1024 + 12345)
_WORKER = _BACKEND / "hub" / "workers" / "hf_download.py"
_COMMIT = "c" * 40


def _range_of(header, size):
    first, last = header.split("=", 1)[1].split("-")
    return int(first), min(int(last) if last else size - 1, size - 1)


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # The default backlog of 5 drops connections when a download's Range requests arrive at once.
    request_queue_size = 64


class _Server:
    def __init__(
        self,
        payload = _PAYLOAD,
        *,
        honour_range = True,
        slow_chunk_start = None,
        redirect_to = None,
        connection_bps = None,
        first_bps = None,
        first_wait = 0,
        first_sent = 0,
        refuse = None,
    ):
        self.payload = payload
        self.refuse = refuse
        self.honour_range = honour_range
        self.slow_chunk_start = slow_chunk_start
        self.redirect_to = redirect_to
        self.connection_bps = connection_bps
        self.first_bps = first_bps or {}
        self.first_wait = first_wait
        self.first_sent = first_sent
        self.events: list[tuple[str, int]] = []
        self.requests: list[tuple[str, str, object, bool]] = []
        self.lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _reply(self, head):
                header = self.headers.get("Range")
                with outer.lock:
                    outer.requests.append(
                        (self.command, self.path, header, "Authorization" in self.headers)
                    )
                status = outer.refuse(self.path, header) if outer.refuse else None
                if status:
                    self.send_response(status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if outer.redirect_to:
                    self.send_response(302)
                    self.send_header("Location", outer.redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                size = len(outer.payload)
                start, end = 0, size - 1
                if header and outer.honour_range:
                    start, end = _range_of(header, size)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                else:
                    self.send_response(200)
                body = outer.payload[start : end + 1]
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if head:
                    return
                if outer.slow_chunk_start is not None and start == outer.slow_chunk_start:
                    time.sleep(1.5)
                if outer.first_wait:
                    first = ("start", start) not in outer.events
                    outer.events.append(("start", start))
                    if first:
                        self.wfile.write(body[: outer.first_sent])
                        body = body[outer.first_sent :]
                        time.sleep(outer.first_wait)
                        outer.events.append(("end", start))
                if outer.connection_bps:
                    bps = outer.connection_bps
                    if ("start", start) not in outer.events:
                        bps = outer.first_bps.get(start, bps)
                    outer.events.append(("start", start))
                    began = time.monotonic()
                    for sent in range(0, len(body), 32 * 1024):
                        if sent + 32 * 1024 >= len(body):  # before the client can react to it
                            outer.events.append(("end", start))
                        self.wfile.write(body[sent : sent + 32 * 1024])
                        due = began + (sent + 32 * 1024) / bps
                        time.sleep(max(0.0, due - time.monotonic()))
                    return
                self.wfile.write(body)

            def do_HEAD(self):
                self._reply(True)

            def do_GET(self):
                self._reply(False)

        self.httpd = _HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/file.gguf"
        threading.Thread(target = self.httpd.serve_forever, daemon = True).start()

    def ranges(self):
        return [_range_of(h, len(self.payload)) for m, _, h, _ in self.requests if m == "GET" and h]

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def patched(monkeypatch):
    stock = file_download.http_get
    monkeypatch.setattr(parallel_http, "CHUNK", 256 * 1024)
    monkeypatch.setattr(parallel_http, "MIN_FILE", 1024 * 1024)
    monkeypatch.setattr(parallel_http, "HEDGE_AFTER", 0.3)
    monkeypatch.setattr(parallel_http, "_installed", False)
    monkeypatch.delenv("UNSLOTH_HTTP_RANGES", raising = False)
    assert parallel_http.install()
    yield file_download.http_get
    file_download.http_get = stock


def _download(
    http_get,
    url,
    resume = b"",
    headers = None,
    **kwargs,
):
    handle = io.BytesIO()
    handle.write(resume)
    http_get(
        url,
        handle,
        resume_size = len(resume),
        headers = headers or {},
        expected_size = len(_PAYLOAD),
        **kwargs,
    )
    return handle.getvalue()


def test_parallel_ranges_write_the_same_bytes_in_order(patched):
    server = _Server()
    try:
        data = _download(patched, server.url)
    finally:
        server.close()
    assert data == _PAYLOAD
    assert len(server.ranges()) > 4


def test_resume_continues_from_the_partial(patched):
    server = _Server()
    prefix = _PAYLOAD[: 1024 * 1024 + 7]
    try:
        data = _download(patched, server.url, resume = prefix)
    finally:
        server.close()
    assert data == _PAYLOAD
    assert min(start for start, _ in server.ranges()) == len(prefix)


def test_a_slow_chunk_is_overtaken_and_order_is_kept(patched):
    server = _Server(slow_chunk_start = 256 * 1024)
    try:
        data = _download(patched, server.url)
    finally:
        server.close()
    assert data == _PAYLOAD
    assert sum(1 for start, _ in server.ranges() if start == 256 * 1024) >= 2


@pytest.mark.parametrize("stuck", [None, 9 << 20])
def test_evenly_slow_chunks_are_fetched_once_and_a_stuck_one_is_raced(patched, monkeypatch, stuck):
    monkeypatch.setattr(parallel_http, "CHUNK", 1 << 20)
    monkeypatch.setattr(parallel_http, "HEDGE_AFTER", 1.4)
    payload = os.urandom(12 << 20)
    server = _Server(payload, connection_bps = 512 * 1024, slow_chunk_start = stuck)
    handle = io.BytesIO()
    try:
        patched(server.url, handle, headers = {}, expected_size = len(payload))
    finally:
        server.close()
    assert handle.getvalue() == payload
    starts = [start for start, _ in server.ranges()]
    repeated = {start for start in starts if starts.count(start) > 1}
    assert repeated == ({stuck} if stuck else set())


@pytest.mark.parametrize("sent", [0, 256 * 1024])
def test_the_first_chunk_is_raced_when_every_connection_stalls(patched, monkeypatch, sent):
    monkeypatch.setattr(parallel_http, "CHUNK", 512 * 1024)
    server = _Server(first_wait = 2, first_sent = sent)
    try:
        data = _download(patched, server.url)
    finally:
        server.close()
    assert data == _PAYLOAD
    before_any_answer = server.events[: [event for event, _ in server.events].index("end")]
    assert before_any_answer.count(("start", 0)) > 1


def test_a_tiny_last_chunk_does_not_hide_a_slow_first_one(patched, monkeypatch):
    chunk = 2 << 20
    monkeypatch.setattr(parallel_http, "CHUNK", chunk)
    monkeypatch.setattr(parallel_http, "HEDGE_AFTER", 1.0)
    payload = os.urandom(4 * chunk + 1)
    server = _Server(payload, connection_bps = 1 << 20, first_bps = {0: 320 << 10})
    handle = io.BytesIO()
    try:
        patched(server.url, handle, headers = {}, expected_size = len(payload))
    finally:
        server.close()
    assert handle.getvalue() == payload
    raced = server.events.index(("start", 0), server.events.index(("start", 0)) + 1)
    assert ("end", chunk) not in server.events[:raced]


@pytest.mark.parametrize("bps", [2 << 20, 8 << 20])
def test_a_slow_chunk_is_raced_after_the_line_speeds_up(patched, monkeypatch, bps):
    chunk = 3 << 20
    monkeypatch.setattr(parallel_http, "CHUNK", chunk)
    monkeypatch.setattr(parallel_http, "HEDGE_AFTER", 1.0)
    payload = os.urandom(12 * chunk)
    slow = {k * chunk: 1 << 20 for k in range(8)} | {8 * chunk: 800 << 10}
    server = _Server(payload, connection_bps = bps, first_bps = slow)
    handle = io.BytesIO()
    try:
        patched(server.url, handle, headers = {}, expected_size = len(payload))
    finally:
        server.close()
    assert handle.getvalue() == payload
    assert server.events.count(("start", 8 * chunk)) > 1


def test_server_without_range_falls_back_to_the_stock_writer(patched):
    server = _Server(honour_range = False)
    try:
        data = _download(patched, server.url)
    finally:
        server.close()
    assert data == _PAYLOAD


def test_token_is_not_sent_to_another_origin(patched):
    cdn = _Server()
    hub = _Server(redirect_to = cdn.url)
    try:
        data = _download(patched, hub.url, headers = {"authorization": "Bearer hf_x"})
    finally:
        hub.close()
        cdn.close()
    assert data == _PAYLOAD
    assert all(auth for *_, auth in hub.requests)
    assert cdn.ranges() and not any(auth for *_, auth in cdn.requests)
    assert [m for m, *_ in hub.requests] == ["HEAD"]


def test_received_bytes_reach_the_heartbeat_before_they_are_written(patched):
    seen = {"transfer": 0, "written": 0}

    from huggingface_hub.utils import tqdm

    class Bar(tqdm):
        def update(self, n = 1):
            seen["written"] += n
            return super().update(n)

        def update_transfer(self, n):
            seen["transfer"] += n

    server = _Server()
    try:
        data = _download(patched, server.url, tqdm_class = Bar)
    finally:
        server.close()
    assert data == _PAYLOAD
    assert seen["written"] == len(_PAYLOAD)
    assert seen["transfer"] >= len(_PAYLOAD)


def test_small_files_and_explicit_ranges_use_the_stock_writer(patched):
    server = _Server(_PAYLOAD[:1000])
    try:
        small = io.BytesIO()
        patched(server.url, small, headers = {}, expected_size = 1000)
        ranged = io.BytesIO()
        patched(server.url, ranged, headers = {"Range": "bytes=0-99"}, expected_size = 100)
    finally:
        server.close()
    assert len(server.requests) == 2
    assert small.getvalue() == _PAYLOAD[:1000]
    assert ranged.getvalue() == _PAYLOAD[:100]


def test_opt_out_and_speed_limit_keep_the_stock_writer(monkeypatch):
    stock = file_download.http_get
    monkeypatch.setattr(parallel_http, "_installed", False)
    monkeypatch.setenv("UNSLOTH_HTTP_RANGES", "0")
    assert parallel_http.install() is False
    monkeypatch.delenv("UNSLOTH_HTTP_RANGES")
    from utils.download_speed_limit import DOWNLOAD_SPEED_LIMIT_ENV

    monkeypatch.setenv(DOWNLOAD_SPEED_LIMIT_ENV, "8")
    assert parallel_http.install() is False
    assert file_download.http_get is stock


@pytest.mark.parametrize("version", ["0.36.2", "3.0.0"])
def test_other_hub_majors_keep_the_stock_writer(monkeypatch, version):
    monkeypatch.setattr(huggingface_hub, "__version__", version)
    assert parallel_http._hub_supported(file_download) is False


def test_installed_hub_is_supported_with_its_own_http_client():
    # 1.x sessions are httpx Clients, 2.x httpx2 Clients: the chunk fetcher must use the session's own module.
    from huggingface_hub.utils import get_session

    assert parallel_http._hub_supported(file_download) is True
    module = parallel_http._http_module()
    assert isinstance(get_session(), module.Client)
    assert (
        module.__name__ == {1: "httpx", 2: "httpx2"}[int(huggingface_hub.__version__.split(".")[0])]
    )


class _FakePsutil:
    def __init__(self, available, cpu):
        self.available, self.cpu = available, cpu

    def virtual_memory(self):
        return type("vm", (), {"available": self.available})()

    def cpu_percent(self, interval = None):
        return self.cpu


def _fake_psutil(monkeypatch, available, cpu):
    fake = _FakePsutil(available, cpu)
    monkeypatch.setitem(sys.modules, "psutil", fake)
    monkeypatch.setattr(parallel_http, "PRESSURE_EVERY", 0.0)
    monkeypatch.setattr(parallel_http, "CPU_BUSY_SAMPLES", 1)
    return fake


def test_low_ram_downloads_over_one_stream(patched, monkeypatch):
    _fake_psutil(monkeypatch, available = 512 << 20, cpu = 0.0)
    server = _Server()
    try:
        data = _download(patched, server.url)
    finally:
        server.close()
    assert data == _PAYLOAD
    assert not server.ranges()


@pytest.mark.parametrize("cpu", [99.0, 0.0])
def test_pressure_mid_download_drops_to_one_stream(patched, monkeypatch, cpu):
    fake = _fake_psutil(monkeypatch, available = 64 << 30, cpu = 0.0)
    if not cpu:
        monkeypatch.setattr(parallel_http, "RAM_FLOOR", 0)
    server = _Server(slow_chunk_start = 0)
    timer = threading.Timer(
        0.5, lambda: setattr(fake, "cpu", cpu) if cpu else setattr(fake, "available", 0)
    )
    timer.start()
    try:
        data = _download(patched, server.url)
    finally:
        timer.cancel()
        server.close()
    assert data == _PAYLOAD
    gets = [h for m, _, h, _ in server.requests if m == "GET"]
    assert any(h and h.endswith(f"-{256 * 1024 - 1}") for h in gets)
    assert any(h is None or h.endswith("-") for h in gets)


def test_slow_link_drops_to_one_stream(patched, monkeypatch):
    monkeypatch.setattr(parallel_http, "SLOW_LINK_WINDOW", 0.5)
    monkeypatch.setattr(parallel_http, "SLOW_LINK_BPS", 1 << 40)
    server = _Server(slow_chunk_start = 0)
    try:
        data = _download(patched, server.url)
    finally:
        server.close()
    assert data == _PAYLOAD
    gets = [h for m, _, h, _ in server.requests if m == "GET"]
    assert any(h is None or h.endswith("-") for h in gets)


def _quick_recovery(monkeypatch, clear_for = 0.2):
    monkeypatch.setattr(parallel_http, "PRESSURE_EVERY", 0.02)
    monkeypatch.setattr(parallel_http, "CLEAR_FOR", clear_for, raising = False)
    monkeypatch.setattr(huggingface_hub.constants, "DOWNLOAD_CHUNK_SIZE", 64 * 1024)


def _phases(server):
    """Runs of GETs in order: "s" for the stock writer's open-ended ones, "p" for parallel chunks."""
    kinds = "".join(
        "s" if h is None or h.endswith("-") else "p" for m, _, h, _ in server.requests if m == "GET"
    )
    return "".join(k for i, k in enumerate(kinds) if kinds[i - 1 : i] != k)


@pytest.mark.parametrize("cpu", [99.0, 0.0])
def test_parallel_ranges_come_back_when_the_pressure_clears(patched, monkeypatch, cpu):
    fake = _fake_psutil(monkeypatch, available = 64 << 30, cpu = 0.0)
    _quick_recovery(monkeypatch)
    payload = os.urandom(12 << 20)
    server = _Server(payload, connection_bps = 1 << 20)
    timers = [
        threading.Timer(
            0.5, lambda: setattr(fake, "cpu", cpu) if cpu else setattr(fake, "available", 0)
        ),
        threading.Timer(1.0, lambda: fake.__init__(64 << 30, 0.0)),
    ]
    bars = []

    from huggingface_hub.utils import tqdm

    class Bar(tqdm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{**kwargs, "disable": False})
            bars.append(self)

    handle = io.BytesIO()
    for timer in timers:
        timer.start()
    try:
        patched(server.url, handle, headers = {}, expected_size = len(payload), tqdm_class = Bar)
    finally:
        for timer in timers:
            timer.cancel()
        server.close()
    assert handle.getvalue() == payload
    assert _phases(server) == "psp"
    # One bar for the whole file: a second one would count its size twice in the snapshot's total.
    assert [bar.n for bar in bars] == [len(payload)]


def test_a_download_that_starts_low_on_ram_gets_its_connections_later(patched, monkeypatch):
    fake = _fake_psutil(monkeypatch, available = 512 << 20, cpu = 0.0)
    _quick_recovery(monkeypatch)
    server = _Server(connection_bps = 1 << 20)
    timer = threading.Timer(0.5, lambda: setattr(fake, "available", 64 << 30))
    timer.start()
    try:
        data = _download(patched, server.url)
    finally:
        timer.cancel()
        server.close()
    assert data == _PAYLOAD
    assert _phases(server) == "sp"


def test_parallel_ranges_come_back_when_the_link_recovers(patched, monkeypatch):
    _fake_psutil(monkeypatch, available = 64 << 30, cpu = 0.0)
    _quick_recovery(monkeypatch)
    monkeypatch.setattr(parallel_http, "SLOW_LINK_WINDOW", 0.3)
    monkeypatch.setattr(parallel_http, "SLOW_LINK_BPS", 1536 * 1024)
    payload = os.urandom(24 << 20)
    # The first connections are slow; everything after them is at full speed.
    first = {k * 256 * 1024: 160 * 1024 for k in range(8)}
    server = _Server(payload, connection_bps = 6 << 20, first_bps = first)
    handle = io.BytesIO()
    try:
        patched(server.url, handle, headers = {}, expected_size = len(payload))
    finally:
        server.close()
    assert handle.getvalue() == payload
    assert _phases(server).startswith("psp")


def test_pressure_that_keeps_returning_ends_on_the_stock_writer(patched, monkeypatch, caplog):
    _fake_psutil(monkeypatch, available = 64 << 30, cpu = 0.0)
    _quick_recovery(monkeypatch, clear_for = 0.0)
    monkeypatch.setattr(parallel_http, "MAX_RETURNS", 2, raising = False)
    payload = os.urandom(24 << 20)
    server = _Server(payload, connection_bps = 8 << 20)
    seen = [0]

    def check(self, now = None):
        # Busy each time the parallel connections have started another eight chunks.
        chunks = sum(1 for m, _, h, _ in server.requests if m == "GET" and h and h[-1] != "-")
        if chunks < seen[0] + 8:
            return None
        seen[0] = chunks
        return "CPU busy"

    monkeypatch.setattr(parallel_http._Pressure, "check", check)
    handle = io.BytesIO()
    try:
        patched(server.url, handle, headers = {}, expected_size = len(payload))
    finally:
        server.close()
    assert handle.getvalue() == payload
    log = [r.getMessage() for r in caplog.records]
    assert sum("stopped at" in m for m in log) == 3
    assert sum("cleared, back to" in m for m in log) == 2


def test_parallel_ranges_that_gain_nothing_finish_their_chunks_and_stop(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", _FakePsutil(64 << 30, 0.0))
    monkeypatch.setattr(parallel_http, "CHUNK", 256 * 1024)
    monkeypatch.setattr(parallel_http, "SLOW_LINK_WINDOW", 0.5)
    payload = os.urandom(24 << 20)
    pressure = parallel_http._Pressure()

    def run(single_rate):
        server = _Server(payload, connection_bps = 1 << 20)
        handle, bar = io.BytesIO(), types.SimpleNamespace(update = lambda n: None)
        try:
            source = parallel_http._Source(server.url, {})
            position, reason, _, thrown = parallel_http._parallel(
                source, handle, 0, len(payload), "f", bar, 8, pressure, [], single_rate
            )
        finally:
            server.close()
        assert handle.getvalue() == payload[:position]
        return position, reason, thrown

    # A line that slows down while the last chunks arrive does not throw them away either.
    monkeypatch.setattr(parallel_http, "SLOW_LINK_BPS", 100 << 20)
    position, reason, thrown = run(100 << 20)
    assert 0 < position < len(payload) and reason is None and thrown == 0
    monkeypatch.setattr(parallel_http, "SLOW_LINK_BPS", 0)
    assert run(256 * 1024)[:2] == (len(payload), None)


_SERVES = types.SimpleNamespace(serves = lambda position: True)


def test_the_wait_grows_with_every_drop_and_needs_an_unbroken_clean_run(monkeypatch):
    fake = _FakePsutil(64 << 30, 0.0)
    monkeypatch.setitem(sys.modules, "psutil", fake)
    clock = [1000.0]
    monkeypatch.setattr(parallel_http.time, "monotonic", lambda: clock[0])

    def returned_after(
        drops,
        *,
        slow = False,
        bps = 64 << 20,
        spike_at = None,
        thrown = 0,
        cpu = 0.0,
        source = _SERVES,
    ):
        fake.cpu = cpu
        handle = io.BytesIO(b"x")
        handle.seek(0, 2)
        handle.write = len
        stream = parallel_http._SingleStream(
            handle, 0, 1 << 50, parallel_http._Pressure(), drops, slow, thrown, [], source
        )
        for second in range(1, 4000):
            clock[0] += 1
            fake.cpu = 99.0 if second == spike_at else cpu
            try:
                stream.write(b"\0" * bps)
            except parallel_http._Recovered:
                parallel_http._file_slots.release()
                return second
        return None

    small = 1024
    monkeypatch.setattr(parallel_http, "SLOW_LINK_BPS", small)
    assert [returned_after(d, bps = small) for d in (1, 2, 3, 4, 6)] == [11, 21, 41, 81, 81]
    assert returned_after(1, bps = small, spike_at = 9) == 21
    assert returned_after(1, bps = small, thrown = 50 * small) == 51
    # Between the two limits: never busy enough to drop, not idle enough to come back.
    assert returned_after(1, bps = small, cpu = 92.0) is None
    assert returned_after(1, slow = True, bps = 4 * small) == 21
    assert returned_after(1, slow = True, bps = small) == 301
    assert returned_after(2, slow = True, bps = small) == 601
    asked = []
    refuses = types.SimpleNamespace(serves = asked.append)
    assert returned_after(1, bps = small, source = refuses) is None
    assert len(asked) == 4


def test_no_free_file_slot_keeps_the_single_stream(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", _FakePsutil(64 << 30, 0.0))
    monkeypatch.setattr(parallel_http, "PRESSURE_EVERY", 0.0)
    monkeypatch.setattr(parallel_http, "CLEAR_FOR", 0.0)
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(parallel_http, "_file_slots", slots)
    stream = parallel_http._SingleStream(
        io.BytesIO(), 0, 1 << 40, parallel_http._Pressure(), 1, False, 0, [], _SERVES
    )
    slots.acquire()
    assert stream.write(b"ab") == 2
    slots.release()
    with pytest.raises(parallel_http._Recovered):
        stream.write(b"cd")
    assert stream.position == 4
    assert stream.getvalue() == b"abcd"
    assert not slots.acquire(blocking = False)


def _dip(
    fake,
    at = 0.4,
    seconds = 0.4,
):
    timers = [
        threading.Timer(at, lambda: setattr(fake, "available", 0)),
        threading.Timer(at + seconds, lambda: setattr(fake, "available", 64 << 30)),
    ]
    for timer in timers:
        timer.start()


def test_dips_cost_the_hub_no_further_request(patched, monkeypatch):
    fake = _fake_psutil(monkeypatch, available = 64 << 30, cpu = 0.0)
    _quick_recovery(monkeypatch)
    payload = os.urandom(12 << 20)
    cdn = _Server(payload, connection_bps = 1 << 20)
    hub = _Server(redirect_to = cdn.url)
    _dip(fake)
    handle = io.BytesIO()
    try:
        patched(
            hub.url, handle, headers = {"authorization": "Bearer hf_x"}, expected_size = len(payload)
        )
    finally:
        hub.close()
        cdn.close()
    assert handle.getvalue() == payload
    assert _phases(cdn) == "psp"
    assert [m for m, *_ in hub.requests] == ["HEAD"]
    assert not any(auth for *_, auth in cdn.requests)


def test_a_server_without_range_is_not_made_to_start_over(patched, monkeypatch):
    fake = _fake_psutil(monkeypatch, available = 0, cpu = 0.0)
    _quick_recovery(monkeypatch)
    server = _Server(honour_range = False, connection_bps = 2 << 20)
    _dip(fake, at = 0)
    handle = io.BytesIO()
    handle.truncate = lambda *_: pytest.fail("the download started over")
    try:
        patched(server.url, handle, headers = {}, expected_size = len(_PAYLOAD))
    finally:
        server.close()
    assert handle.getvalue() == _PAYLOAD


@pytest.mark.parametrize("status", [403, 429, 503])
def test_a_link_that_stopped_working_does_not_end_the_stream_that_works(
    patched, monkeypatch, status
):
    fake = _fake_psutil(monkeypatch, available = 64 << 30, cpu = 0.0)
    _quick_recovery(monkeypatch)
    payload = os.urandom(8 << 20)
    singles = []

    def refuse(path, header):
        if header and header.endswith("-"):
            singles.append(header)
        # The single stream still gets in; every request after it is turned down.
        return status if singles and header != singles[0] else None

    server = _Server(payload, connection_bps = 1 << 20, refuse = refuse)
    _dip(fake)
    handle = io.BytesIO()
    try:
        patched(server.url, handle, headers = {}, expected_size = len(payload))
    finally:
        server.close()
    assert handle.getvalue() == payload
    assert len(singles) == 1


@pytest.mark.parametrize("status", [429, 503])
def test_connections_refused_after_a_return_end_on_one_stream(patched, monkeypatch, status):
    fake = _fake_psutil(monkeypatch, available = 64 << 30, cpu = 0.0)
    _quick_recovery(monkeypatch)
    monkeypatch.setattr(parallel_http, "SLOW_LINK_WINDOW", 0.5)
    payload = os.urandom(12 << 20)
    singles = []

    def refuse(path, header):
        first, _, last = (header or "bytes=0-").split("=")[1].partition("-")
        if not last:
            singles.append(first)
        return status if singles and last and first != last else None

    server = _Server(payload, connection_bps = 2 << 20, refuse = refuse)
    _dip(fake)
    handle, began = io.BytesIO(), time.monotonic()
    try:
        patched(server.url, handle, headers = {}, expected_size = len(payload))
    finally:
        server.close()
    assert handle.getvalue() == payload
    assert len(singles) == 2
    assert time.monotonic() - began < 20
    assert len(server.requests) < 100


def test_one_stream_waits_for_a_server_that_still_counts_the_chunks(patched, monkeypatch):
    fake = _fake_psutil(monkeypatch, available = 64 << 30, cpu = 0.0)
    _quick_recovery(monkeypatch)
    singles = []

    def refuse(path, header):
        if header and header.endswith("-"):
            singles.append(header)
            return 503 if len(singles) == 1 else None
        return None

    server = _Server(connection_bps = 512 << 10, refuse = refuse)
    _dip(fake, at = 0.8)
    try:
        assert _download(patched, server.url) == _PAYLOAD
    finally:
        server.close()
    assert singles[0] == singles[1]


def test_a_server_that_stays_busy_fails_the_download_instead_of_cutting_the_file(
    patched, monkeypatch
):
    _fake_psutil(monkeypatch, available = 0, cpu = 0.0)
    slept = []
    clock = types.SimpleNamespace(monotonic = time.monotonic, sleep = slept.append)
    monkeypatch.setattr(parallel_http, "time", clock)
    # The link answers 503 while it is waited for, then can no longer be resolved either.
    server = _Server(refuse = lambda path, header: 404 if len(server.requests) > 6 else 503)
    try:
        with pytest.raises(huggingface_hub.errors.HfHubHTTPError):
            _download(patched, server.url)
    finally:
        server.close()
    assert slept == [1, 2, 4, 8]


def test_a_link_that_cannot_be_resolved_leaves_the_retries_to_the_stock_writer(
    patched, monkeypatch
):
    _fake_psutil(monkeypatch, available = 0, cpu = 0.0)
    failure = parallel_http._http_module().ConnectError("no route")
    monkeypatch.setattr(
        parallel_http._Source, "resolve", lambda self, stale = None: (_ for _ in ()).throw(failure)
    )
    server = _Server()
    try:
        assert _download(patched, server.url) == _PAYLOAD
    finally:
        server.close()
    assert [m for m, *_ in server.requests] == ["GET"]


def test_a_rate_limited_hub_is_asked_once_per_wait(patched, monkeypatch):
    monkeypatch.setattr(parallel_http, "REFUSED_WAIT", 0.5, raising = False)
    cdn = _Server()
    hub = _Server(
        redirect_to = cdn.url, refuse = lambda path, header: 429 if len(hub.requests) < 3 else None
    )
    try:
        assert _download(patched, hub.url) == _PAYLOAD
    finally:
        hub.close()
        cdn.close()
    assert [m for m, *_ in hub.requests] == ["HEAD"] * 3


def test_install_is_idempotent(patched):
    first = file_download.http_get
    parallel_http._installed = False
    assert parallel_http.install()
    assert file_download.http_get is first


_BIG = 72 * 1024 * 1024
_BIG_NAME = "model.safetensors"


def _fake_hub(payload, stats, throttle):
    oid = hashlib.sha256(payload).hexdigest()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, obj, head):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head:
                self.wfile.write(body)

        def _reply(self, head):
            path = self.path.split("?", 1)[0]
            lfs = {"oid": oid, "size": len(payload), "pointerSize": 130}
            if path.startswith("/api/models/") and "/tree/" in path:
                return self._json(
                    [
                        {
                            "type": "file",
                            "path": _BIG_NAME,
                            "size": len(payload),
                            "oid": oid,
                            "lfs": lfs,
                        }
                    ],
                    head,
                )
            if path.startswith("/api/models/"):
                return self._json(
                    {
                        "id": "fake/repo",
                        "sha": _COMMIT,
                        "private": False,
                        "siblings": [
                            {
                                "rfilename": _BIG_NAME,
                                "size": len(payload),
                                "lfs": {"sha256": oid, "size": len(payload), "pointerSize": 130},
                            }
                        ],
                    },
                    head,
                )
            if path.startswith("/cdn/"):
                header = self.headers.get("Range")
                start, end = _range_of(header, len(payload)) if header else (0, len(payload) - 1)
                if not head:
                    with stats["lock"]:
                        stats["cdn"].append((start, end, "Authorization" in self.headers))
                self.send_response(206 if header else 200)
                self.send_header("X-Repo-Commit", _COMMIT)
                self.send_header("ETag", f'"{oid}"')
                if header:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(end - start + 1))
                self.end_headers()
                if head:
                    return
                while start >= throttle["block_from"]:
                    time.sleep(0.05)
                view = memoryview(payload)[start : end + 1]
                for k in range(0, len(view), 1 << 20):
                    try:
                        self.wfile.write(view[k : k + (1 << 20)])
                    except OSError:
                        return
                return
            self.send_response(302)
            self.send_header("Location", f"{stats['cdn_base']}/cdn/{_BIG_NAME}?sig=1")
            self.send_header("X-Repo-Commit", _COMMIT)
            self.send_header("ETag", f'"{oid}"')
            self.send_header("X-Linked-Etag", f'"{oid}"')
            self.send_header("X-Linked-Size", str(len(payload)))
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            self._reply(False)

        def do_HEAD(self):
            self._reply(True)

    server = _HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    return server


@pytest.mark.skipif(
    not __import__("hub.utils.hf_cache_state", fromlist = ["x"]).hf_partials_are_resumable(),
    reason = "partials do not resume on this cache filesystem",
)
def test_real_worker_resumes_a_killed_parallel_download(tmp_path):
    payload = os.urandom(_BIG)
    stats = {"lock": threading.Lock(), "cdn": []}
    throttle = {"block_from": 32 << 20}
    cdn = _fake_hub(payload, stats, throttle)
    stats["cdn_base"] = f"http://127.0.0.1:{cdn.server_address[1]}"
    server = _fake_hub(payload, stats, throttle)
    env = dict(os.environ)
    env.update(
        HF_TOKEN = "hf_fake_token_for_test",
        HF_ENDPOINT = f"http://127.0.0.1:{server.server_address[1]}",
        HF_HOME = str(tmp_path / "hf"),
        HF_HUB_CACHE = str(tmp_path / "hf" / "hub"),
        UNSLOTH_STUDIO_HOME = str(tmp_path / "studio"),
        HF_HUB_DISABLE_XET = "1",
        HF_HUB_ENABLE_HF_TRANSFER = "0",
        HF_HUB_DISABLE_TELEMETRY = "1",
        HF_HUB_OFFLINE = "0",
    )
    cmd = [sys.executable, str(_WORKER), "--repo-id", "fake/repo", "--transport", "http"]
    blobs = tmp_path / "hf" / "hub" / "models--fake--repo" / "blobs"
    try:
        proc = subprocess.Popen(
            cmd, cwd = str(_BACKEND), env = env, stdout = subprocess.DEVNULL, stderr = subprocess.PIPE
        )
        deadline = time.monotonic() + 60
        partial = 0
        while time.monotonic() < deadline and proc.poll() is None:
            parts = list(blobs.glob("*.incomplete")) if blobs.exists() else []
            partial = parts[0].stat().st_size if parts else 0
            if partial >= 32 << 20:
                break
            time.sleep(0.05)
        assert proc.poll() is None, proc.stderr.read().decode()[-2000:]
        proc.kill()
        proc.wait()
        partial = sum(p.stat().st_size for p in blobs.glob("*.incomplete"))
        assert partial == 32 << 20
        first_run = len(stats["cdn"])
        throttle["block_from"] = _BIG
        done = subprocess.run(
            cmd, cwd = str(_BACKEND), env = env, capture_output = True, text = True, timeout = 120
        )
    finally:
        server.shutdown()
        cdn.shutdown()
    assert done.returncode == 0, done.stderr[-2000:]
    final = tmp_path / "hf" / "hub" / "models--fake--repo" / "snapshots" / _COMMIT / _BIG_NAME
    assert hashlib.sha256(final.read_bytes()).digest() == hashlib.sha256(payload).digest()
    rerun = stats["cdn"][first_run:]
    assert min(start for start, _, _ in rerun) == partial
    assert len({start for start, _, _ in stats["cdn"][:first_run]}) >= 2
    assert not list(blobs.glob("*.incomplete"))
