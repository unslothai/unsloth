# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A failed first-render capture must leave a clean eager state, and the background cast-cache read must never run
inside a capture. On an RTX 5090 (Windows, sm120) the cast-cache writer's device read overlapped the first render's
CUDA graph capture; the capture failed and the eager retry raised cudaErrorStreamCaptureInvalidated. CPU only (fakes)."""

from __future__ import annotations

import contextlib
import threading
import time

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_cast_cache as CC  # noqa: E402
from core.inference import diffusion_cuda_graph as CG  # noqa: E402


class _Stream:
    def __init__(self, device = None):
        self.device = device

    def synchronize(self):
        _EVENTS.append(("stream_sync", CG._CAPTURE_DEPTH))


_EVENTS: list = []


class _DeviceTensor:
    device = torch.device("cuda", 0)

    def to(
        self,
        where,
        non_blocking = False,
    ):
        # A slow copy: a capture that may enter once the sync is done would enter here.
        time.sleep(0.2)
        _EVENTS.append(("copy", CG._CAPTURE_DEPTH))
        return torch.zeros(1)


@pytest.fixture
def reader(monkeypatch):
    _EVENTS.clear()
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(CC, "_resolve_ref", lambda module, name: _DeviceTensor())
    monkeypatch.setattr(CC, "_offload_groups", lambda module: [])
    monkeypatch.setattr(CC, "_hooked", lambda module: False)
    monkeypatch.setattr(CG, "_retired_pools_seen", lambda: None)
    r = CC._Reader(object(), lambda: None)
    monkeypatch.setattr(r, "_kept_copy", lambda ref, name: None)
    yield r
    with CG._CAPTURE_IDLE:
        CG._CAPTURE_DEPTH = 0
        CG._CAPTURE_IDLE.notify_all()


def _capture_thread(entered: list, hold_s: float = 0.2) -> threading.Thread:
    def run():
        with CG._capturing(0):
            entered.append(time.monotonic())
            _EVENTS.append(("capture", CG._CAPTURE_DEPTH))
            time.sleep(hold_s)

    return threading.Thread(target = run, daemon = True)


def test_the_copy_after_the_sync_stays_outside_a_capture(reader, monkeypatch):
    """A capture asked for while the read syncs must wait for the copy and its stream sync too, not only the sync."""
    entered: list = []
    worker = _capture_thread(entered)

    def sync(device = None):
        _EVENTS.append(("device_sync", CG._CAPTURE_DEPTH))
        worker.start()  # the first render asks to record now
        time.sleep(0.1)

    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    assert reader.tensor("w").device.type == "cpu"
    worker.join(5)
    assert not worker.is_alive()
    kinds = [k for k, _d in _EVENTS]
    assert kinds == ["device_sync", "copy", "stream_sync", "capture"], _EVENTS
    assert all(d == 0 for k, d in _EVENTS if k != "capture"), _EVENTS


def test_reads_wait_for_a_capture_already_waiting_to_enter(reader, monkeypatch):
    """A capture waiting to enter goes first: back-to-back reads must not hold it off until it gives up."""
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device = None: _EVENTS.append(("device_sync", 0))
    )
    monkeypatch.setattr(CG, "_CAPTURES_WAITING", [1], raising = False)
    out: dict = {}
    worker = threading.Thread(target = lambda: out.setdefault("t", reader.tensor("w")), daemon = True)
    worker.start()
    time.sleep(0.3)
    assert _EVENTS == [], "the read ran while a capture waited to enter"
    with CG._CAPTURE_IDLE:
        CG._CAPTURES_WAITING[0] = 0
        CG._CAPTURE_IDLE.notify_all()
    worker.join(5)
    assert not worker.is_alive()
    assert out["t"].device.type == "cpu"


def test_a_read_that_cannot_wait_out_a_capture_is_dropped_not_run(reader, monkeypatch):
    """Past the wait the read is refused before any CUDA call: syncing anyway would invalidate the recording."""
    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda device = None: _EVENTS.append(("device_sync", CG._CAPTURE_DEPTH)),
    )
    monkeypatch.setattr(CG, "RETIRED_FLUSH_WAIT_S", 0.2)
    with CG._CAPTURE_IDLE:
        CG._CAPTURE_DEPTH = 1  # another thread records, and keeps recording
    with pytest.raises(CG.CaptureRefused):
        reader.tensor("w")
    assert _EVENTS == []


def test_the_capture_waits_for_a_read_in_progress(reader, monkeypatch):
    entered: list = []
    worker = _capture_thread(entered, hold_s = 0.0)
    done: list = []

    def sync(device = None):
        _EVENTS.append(("device_sync", CG._CAPTURE_DEPTH))

    monkeypatch.setattr(torch.cuda, "synchronize", sync)

    class _Slow(_DeviceTensor):
        def to(
            self,
            where,
            non_blocking = False,
        ):
            worker.start()
            time.sleep(0.3)
            done.append(time.monotonic())
            _EVENTS.append(("copy", CG._CAPTURE_DEPTH))
            return torch.zeros(1)

    monkeypatch.setattr(CC, "_resolve_ref", lambda module, name: _Slow())
    reader.tensor("w")
    worker.join(5)
    assert entered and done and entered[0] >= done[0], (entered, done)


class _Graph:
    def __init__(self):
        self.ended_on: list = []
        self.resets = 0

    def capture_end(self):
        self.ended_on.append(_CURRENT[0])
        raise RuntimeError("CUDA error: operation failed due to a previous error during capture")

    def reset(self):
        self.resets += 1


_CURRENT: list = [None]


@pytest.fixture
def fake_streams(monkeypatch):
    capturing: dict = {}

    @contextlib.contextmanager
    def stream(s):
        before = _CURRENT[0]
        _CURRENT[0] = s
        try:
            yield
        finally:
            _CURRENT[0] = before

    def is_capturing():
        return capturing.get(_CURRENT[0], False)

    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", is_capturing)
    monkeypatch.setattr(CG, "_FAILED_GRAPHS", [])
    monkeypatch.setattr(CG, "_COLLIDED_GRAPHS", [], raising = False)
    monkeypatch.setattr(CG, "_heal_generators", lambda: None)
    monkeypatch.setattr(CG, "note_pool_retired", lambda: None)
    return capturing


def test_a_failed_capture_left_open_is_ended_on_its_own_stream(fake_streams):
    """capture_end that never reached cudaStreamEndCapture leaves the stream capturing: every eager retry then fails."""
    graph = _Graph()
    cap = object()
    fake_streams[cap] = True

    def end():
        graph.ended_on.append(_CURRENT[0])
        fake_streams[cap] = False  # cudaStreamEndCapture ran: the capture is over (with an error)
        raise RuntimeError("CUDA error: operation failed due to a previous error during capture")

    graph.capture_end = end
    CG.retire_failed_capture(
        graph, None, RuntimeError("Capture must end on the same stream it began on."), stream = cap
    )
    assert graph.ended_on == [cap]
    assert fake_streams[cap] is False


def test_an_ended_capture_is_not_ended_twice(fake_streams):
    graph = _Graph()
    cap = object()
    fake_streams[cap] = False
    CG.retire_failed_capture(graph, None, RuntimeError("invalidated"), stream = cap)
    assert graph.ended_on == []


def test_another_recordings_capture_is_never_ended(fake_streams):
    """The stream already recorded before this capture began (no ``stream``), or the pool collided: not ours."""
    graph = _Graph()
    cap = object()
    fake_streams[cap] = True
    CG.retire_failed_capture(graph, None, RuntimeError("invalidated"))
    CG.retire_failed_capture(
        graph,
        None,
        RuntimeError("beginAllocateToPool: already recording to mempool_id"),
        stream = cap,
    )
    assert graph.ended_on == []
    assert fake_streams[cap] is True


def test_capture_stream_idle_reads_the_stream_before_the_capture(fake_streams):
    idle, busy = object(), object()
    fake_streams[busy] = True
    assert CG.capture_stream_idle(idle) is True
    assert CG.capture_stream_idle(busy) is False
    assert CG.capture_stream_idle(None) is False


def test_settle_clears_an_error_left_pending_then_proves_the_card(monkeypatch):
    """The first failing launch check clears a pending error; the eager retry must not be the one that meets it."""
    calls: list = []
    real_zeros = torch.zeros

    def zeros(*a, **k):
        calls.append("launch")
        if len(calls) == 1:
            raise RuntimeError(
                "CUDA error: operation failed due to a previous error during capture"
            )
        return real_zeros(1)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: None)
    monkeypatch.setattr(torch, "zeros", zeros)
    assert CG.settle_after_failed_capture(0) is None
    assert calls == ["launch", "launch"]


def test_settle_reports_a_card_that_still_fails(monkeypatch):
    def zeros(*a, **k):
        raise RuntimeError("CUDA error: operation not permitted when stream is capturing")

    monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: None)
    monkeypatch.setattr(torch, "zeros", zeros)
    why = CG.settle_after_failed_capture(0)
    assert why is not None and "not permitted when stream is capturing" in why


def test_settle_probes_the_capture_card_not_the_current_one(monkeypatch):
    synced: list = []
    probed: list = []
    real_zeros = torch.zeros

    def zeros(
        *a,
        device = None,
        **k,
    ):
        probed.append(device)
        return real_zeros(1)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: synced.append(device))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch, "zeros", zeros)
    assert CG.settle_after_failed_capture(1) is None
    assert probed == [torch.device("cuda", 1)]
    assert synced and all(d == 1 for d in synced)


def test_a_read_cannot_sync_on_a_failed_capture_before_it_is_ended(monkeypatch):
    raw_open = threading.Event()
    reader_ready = threading.Event()
    events: list = []

    class Stream:
        def __init__(self, device = None):
            self.device = device

        def wait_stream(self, other):
            pass

        def synchronize(self):
            pass

    class DeviceTensor:
        device = torch.device("cuda", 0)

        def to(
            self,
            where,
            non_blocking = False,
        ):
            return torch.ones(1)

    class Graph:
        def capture_end(self):
            events.append(("capture_end", raw_open.is_set()))
            raw_open.clear()

        def reset(self):
            pass

    def synchronize(device = None):
        if threading.current_thread() is worker:
            events.append(("reader_sync", raw_open.is_set()))

    def read():
        reader_ready.set()
        reader.tensor("weight")

    worker = threading.Thread(target = read, daemon = True)
    capture_stream = Stream()

    @contextlib.contextmanager
    def failed_recorder(
        graph,
        pool = None,
        stream = None,
    ):
        raw_open.set()
        worker.start()
        assert reader_ready.wait(5)
        time.sleep(0.2)  # the reader is now waiting on the capture exclusion
        raise RuntimeError("Capture must end on the same stream it began on.")
        yield

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: capture_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (0, 1))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", raw_open.is_set)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(CG, "_capture_stream", lambda card: capture_stream)
    monkeypatch.setattr(CG, "_graph_with_flush", failed_recorder)
    monkeypatch.setattr(CG, "_abandon_capture_pool", lambda pool: False)
    monkeypatch.setattr(CG, "_heal_generators", lambda: None)
    monkeypatch.setattr(CG, "_retired_pools_seen", lambda: None)
    monkeypatch.setattr(CG, "note_pool_retired", lambda: None)
    monkeypatch.setattr(CG, "_FAILED_GRAPHS", [])
    real_retire = CG.retire_failed_capture

    def retire(*a, **k):
        if (
            CG._CAPTURE_DEPTH == 0
        ):  # the exclusion is already gone: let the waiting reader run first
            worker.join(2)
        return real_retire(*a, **k)

    monkeypatch.setattr(CG, "retire_failed_capture", retire)
    monkeypatch.setattr(CC, "_offload_groups", lambda module: [])
    monkeypatch.setattr(CC, "_hooked", lambda module: False)
    monkeypatch.setattr(CC, "_resolve_ref", lambda module, name: DeviceTensor())
    reader = CC._Reader(object(), lambda: None)
    monkeypatch.setattr(reader, "_kept_copy", lambda ref, name: None)
    denoiser = CG.GraphedForward(torch.nn.Identity(), warmup = 0)
    with pytest.raises(RuntimeError, match = "Capture must end"):
        denoiser._capture((), {})
    worker.join(5)
    assert not worker.is_alive()
    assert events == [("capture_end", True), ("reader_sync", False)]


def test_settle_holds_captures_off_for_the_whole_probe(monkeypatch):
    entered = threading.Event()
    leave = threading.Event()
    depths: list = []
    real_release = CG.capture_release

    def capture():
        with CG._capturing(0):
            entered.set()
            leave.wait(5)

    worker = threading.Thread(target = capture, daemon = True)

    def release():
        real_release()
        if worker.ident is None:
            worker.start()
            entered.wait(0.5)

    class Probe:
        def add_(self, value):
            depths.append(CG._CAPTURE_DEPTH)
            return self

    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device = None: depths.append(CG._CAPTURE_DEPTH)
    )
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: Probe())
    monkeypatch.setattr(CG, "capture_release", release)
    monkeypatch.setattr(CG, "_retired_pools_seen", lambda: None)
    try:
        assert CG.settle_after_failed_capture(torch.device("cuda", 0)) is None
        assert depths and all(d == 0 for d in depths)
    finally:
        leave.set()
        if worker.ident is not None:
            worker.join(5)


def test_an_unreadable_capture_state_still_ends_the_capture(monkeypatch):
    states = iter([None, False])
    ended: list = []

    class Graph:
        def capture_end(self):
            ended.append(True)

    monkeypatch.setattr(CG, "_stream_capturing", lambda stream: next(states))
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    assert CG.end_open_capture(Graph(), object()) is True
    assert ended == [True]


def test_settle_inside_held_replica_work_does_not_wait_on_a_capture_waiting_for_that_work(
    monkeypatch,
):
    """A CFG-parallel replica whose capture failed settles inside its own held work. A capture on the primary card
    waits for that hold to drain; the replica's probe must not wait for that capture in turn (a deadlock until both
    timed out, OUTSIDE_WAIT_S = 120 s in production, and the primary capture refused)."""
    monkeypatch.setattr(CG, "OUTSIDE_WAIT_S", 2.0)
    monkeypatch.setattr(CG, "RETIRED_FLUSH_WAIT_S", 2.0)
    monkeypatch.setattr(CG, "_retired_pools_seen", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: None)
    real_zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: real_zeros(1))
    in_held = threading.Event()
    waiting = threading.Event()
    out: dict = {}

    def replica():
        CG.capture_hold()
        try:
            with CG.held_work():
                in_held.set()
                assert waiting.wait(5.0)
                t0 = time.monotonic()
                out["settle"] = CG.settle_after_failed_capture(1)
                out["replica_s"] = time.monotonic() - t0
        finally:
            CG.capture_release()

    def primary():
        assert in_held.wait(5.0)

        def flag():
            while CG._CAPTURES_WAITING[0] == 0:
                time.sleep(0.002)
            waiting.set()

        threading.Thread(target = flag, daemon = True).start()
        t0 = time.monotonic()
        try:
            with CG._capturing(0):
                out["primary"] = "entered"
        except CG.CaptureRefused as exc:
            out["primary"] = f"refused: {exc}"
        out["primary_s"] = time.monotonic() - t0

    threads = [threading.Thread(target = replica), threading.Thread(target = primary)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert out.get("primary") == "entered", out
    assert out["settle"] is None and out["replica_s"] < 1.0, out
