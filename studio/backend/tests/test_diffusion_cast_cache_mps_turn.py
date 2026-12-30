# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import re
import threading
import time

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_cast_cache as CC  # noqa: E402


class _MetalQueue:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active: set = set()
        self.overlaps = 0

    @contextlib.contextmanager
    def encode(self, seconds: float = 0.0):
        me = threading.get_ident()
        with self._lock:
            if self.active - {me}:
                self.overlaps += 1
            self.active.add(me)
        try:
            time.sleep(seconds)
            yield
        finally:
            with self._lock:
                self.active.discard(me)


class _MpsTensor:
    def __init__(self, queue: _MetalQueue, log: list) -> None:
        self.device = torch.device("mps")
        self.queue = queue
        self.log = log

    def to(
        self,
        where,
        non_blocking = False,
    ):
        with self.queue.encode(0.005):
            self.log.append(time.monotonic())
        return torch.zeros(1)


class _CudaTensor:
    def __init__(self) -> None:
        self.device = torch.device("cuda", 0)

    def to(
        self,
        where,
        non_blocking = False,
    ):
        return torch.zeros(1)


def _reader(monkeypatch, tensors: dict, **kwargs):
    monkeypatch.setattr(CC, "_resolve_ref", lambda module, name: tensors[name])
    monkeypatch.setattr(CC, "_offload_groups", lambda module: [])
    monkeypatch.setattr(CC, "_hooked", lambda module: False)
    reader = CC._Reader(object(), lambda: None, **kwargs)
    monkeypatch.setattr(reader, "_kept_copy", lambda ref, name: None)
    return reader


class _Render:
    def __init__(self, lock: threading.Lock, queue: _MetalQueue) -> None:
        self.lock = lock
        self.queue = queue
        self.started = threading.Event()
        self.finish = threading.Event()
        self.ended_at = None
        self.thread = threading.Thread(target = self._run, daemon = True)

    def _run(self) -> None:
        with self.lock:
            with self.queue.encode():
                self.started.set()
                self.finish.wait(5.0)
            self.ended_at = time.monotonic()

    def __enter__(self):
        self.thread.start()
        assert self.started.wait(5.0)
        return self

    def __exit__(self, *exc):
        self.finish.set()
        self.thread.join(5.0)


def _read_in_thread(reader, name: str) -> tuple[threading.Thread, list]:
    out: list = []

    def run() -> None:
        try:
            out.append(reader.tensor(name))
        except Exception as exc:  # noqa: BLE001
            out.append(exc)

    thread = threading.Thread(target = run, daemon = True)
    thread.start()
    return thread, out


def _image_backend_turn(
    lock,
    wait = None,
    give_up = None,
):
    make = getattr(CC, "render_turn", None)
    return None if make is None else make(lock, wait = wait, give_up = give_up)


def test_control_unserialised_read_meets_the_render(monkeypatch):
    queue, log = _MetalQueue(), []
    reader = _reader(monkeypatch, {"w": _MpsTensor(queue, log)})
    with _Render(threading.Lock(), queue):
        thread, out = _read_in_thread(reader, "w")
        thread.join(5.0)
    assert out and not isinstance(out[0], Exception)
    assert queue.overlaps == 1


def test_mps_read_waits_for_the_render(monkeypatch):
    queue, log = _MetalQueue(), []
    lock = threading.Lock()
    turn = _image_backend_turn(lock)
    reader = _reader(
        monkeypatch, {"w": _MpsTensor(queue, log)}, **({"device_turn": turn} if turn else {})
    )
    with _Render(lock, queue) as render:
        thread, out = _read_in_thread(reader, "w")
        time.sleep(0.2)
    thread.join(5.0)
    assert out and not isinstance(out[0], Exception), out
    assert queue.overlaps == 0, "the cast cache write encoded an MPS copy while the render encoded"
    assert log and render.ended_at is not None and log[0] >= render.ended_at
    assert not lock.locked()


def test_mps_read_yields_to_a_queued_request(monkeypatch):
    queue, log = _MetalQueue(), []
    lock = threading.Lock()
    queued = threading.Event()
    queued.set()
    turn = CC.render_turn(lock, wait = queued.is_set)
    reader = _reader(monkeypatch, {"w": _MpsTensor(queue, log)}, device_turn = turn)
    thread, out = _read_in_thread(reader, "w")
    time.sleep(0.2)
    assert not out and not log
    queued.clear()
    thread.join(5.0)
    assert out and not isinstance(out[0], Exception)
    assert not lock.locked()


def test_mps_read_gives_up_on_a_teardown_holding_the_lock(monkeypatch):
    queue, log = _MetalQueue(), []
    lock = threading.Lock()
    teardown = threading.Event()
    turn = CC.render_turn(lock, give_up = teardown.is_set)
    reader = _reader(monkeypatch, {"w": _MpsTensor(queue, log)}, device_turn = turn)
    lock.acquire()
    try:
        thread, out = _read_in_thread(reader, "w")
        time.sleep(0.1)
        assert not out
        teardown.set()
        thread.join(2.0)
        assert not thread.is_alive()
        assert out and isinstance(out[0], RuntimeError)
        assert not log
    finally:
        lock.release()


def test_mps_read_stops_on_cancel_while_waiting(monkeypatch):
    queue, log = _MetalQueue(), []
    lock = threading.Lock()
    cancelled = threading.Event()

    def check() -> None:
        if cancelled.is_set():
            raise RuntimeError("cast cache write cancelled")

    monkeypatch.setattr(CC, "_resolve_ref", lambda module, name: _MpsTensor(queue, log))
    monkeypatch.setattr(CC, "_offload_groups", lambda module: [])
    monkeypatch.setattr(CC, "_hooked", lambda module: False)
    reader = CC._Reader(object(), check, device_turn = CC.render_turn(lock))
    monkeypatch.setattr(reader, "_kept_copy", lambda ref, name: None)
    lock.acquire()
    try:
        thread, out = _read_in_thread(reader, "w")
        cancelled.set()
        thread.join(2.0)
        assert out and isinstance(out[0], RuntimeError) and not log
    finally:
        lock.release()


def test_cpu_and_cuda_reads_never_take_the_turn(monkeypatch):
    def refuse(check):
        raise AssertionError("the MPS turn ran for a non-MPS tensor")

    monkeypatch.setattr(torch.cuda, "Stream", lambda device = None: types_stream())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device = None: None)
    cpu = torch.ones(2)
    reader = _reader(monkeypatch, {"c": cpu, "g": _CudaTensor()}, device_turn = refuse)
    assert reader.tensor("c").data_ptr() == cpu.data_ptr()
    assert reader.tensor("g").device.type == "cpu"


def types_stream():
    class _Stream:
        def synchronize(self):
            pass

    return _Stream()


def test_cast_writes_hand_the_turn_to_the_reader(monkeypatch):
    seen: list = []

    def fake_save(
        cand,
        module,
        *,
        logger = None,
        check = None,
        device_turn = None,
    ):
        seen.append(device_turn)
        return None

    class _Cand:
        key = "k"
        component = "transformer"

    class _Pipe:
        transformer = object()

    monkeypatch.setattr(CC, "save", fake_save)
    sentinel = object()
    pipe = _Pipe()
    writes = CC.CastWrites(pipe, [_Cand()], None, sentinel)
    assert writes.start()
    assert writes.wait(5.0)
    assert seen == [sentinel]


@pytest.mark.parametrize("module", ["diffusion", "video"])
def test_both_backends_pass_a_render_turn(module):
    import importlib
    import inspect

    src = inspect.getsource(importlib.import_module(f"core.inference.{module}"))
    call = src[re.search(r"cast_writes? = defer_writes\(", src).start() :][:800]
    assert "device_turn = render_turn(" in call
    assert "self._generate_lock" in call
    assert "self._teardown_waiters > 0" in call


def test_a_second_clip_never_meets_the_write_the_first_one_released(monkeypatch):
    """The first clip releases the held write while it still holds the render lock; the next clip starts at once."""
    from core.inference import video as V

    backend = V.VideoBackend()
    queue, log = _MetalQueue(), []
    turn = CC.render_turn(
        backend._generate_lock,
        wait = backend._gc_settle_busy,
        give_up = lambda: backend._teardown_waiters > 0,
    )
    reader = _reader(monkeypatch, {"w": _MpsTensor(queue, log)}, device_turn = turn)
    backend._generate_job_active = True
    with _Render(backend._generate_lock, queue):
        thread, out = _read_in_thread(reader, "w")
        time.sleep(0.1)
    with _Render(backend._generate_lock, queue) as second:
        time.sleep(0.1)
    assert not log, "the write read a tensor while a clip still had the job slot"
    backend._generate_job_active = False
    thread.join(5.0)
    assert out and not isinstance(out[0], Exception), out
    assert queue.overlaps == 0 and log[0] >= second.ended_at
