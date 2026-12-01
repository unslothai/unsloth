# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Permanent G1 guard (single runs never regress because of batching) for the video queue, the clips that share
one denoise (video_batch) and the image queue's slot turn. Any PR touching core/inference/video_batch.py,
core/inference/video_queue.py, core/inference/image_queue.py, the batch paths of core/inference/video.py or the
queue / batch code in routes/video.py must keep this file green.

G1: one request alone (an idle queue, nothing waiting behind it) is

* G1-wait: started with no seal wait, coalescing timer, condition wait or poll, and no batch policy lookup on
  the idle path;
* G1-bytes: byte-identical (initial noise, denoise call, frames) whether UNSLOTH_VIDEO_BATCH is unset (Auto),
  ``off`` or ``force``;
* G1-memory: priced as one clip (no batch rows reserved, no batch calibration key);
* G1-graphs: never routed through the eager-batch stance, the per-row decode layer or the per-row encoders, so
  no compiled or captured entry is bypassed or keyed on a batch shape.

The numeric checks reuse the tiny real Diffusers Wan pipeline of test_video_batch.py on the CPU (random weights,
no downloads)."""

from __future__ import annotations

import asyncio
import functools
import threading
import time
import types

import pytest

import core.inference.video as video_module
from core.inference import video_batch


def _load_helpers():
    """test_video_batch.py's tiny Wan backend and queue-entry helpers, loaded by path (a repo-level ``tests``
    package can shadow this one), so this guard reuses them instead of duplicating them."""
    import importlib.util
    import pathlib
    import sys

    name = "_g1_video_batch_helpers"
    if name in sys.modules:
        return sys.modules[name]
    path = pathlib.Path(__file__).with_name("test_video_batch.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_vb = _load_helpers()

_MODES = (None, "off", "force")
# The clip-saving fixture of test_video_batch.py: saved[video_id] = (frames, recipe).
saved = _vb.saved


@pytest.fixture
def few_threads():
    """The tiny renders are latency bound: oversubscribed CPU threads only slow them."""
    import torch

    before = torch.get_num_threads()
    torch.set_num_threads(min(4, before))
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _set_mode(monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv(video_batch.ENV, raising = False)
    else:
        monkeypatch.setenv(video_batch.ENV, mode)


def _instrument(monkeypatch, backend):
    """Record every batch-only hook a lone clip must never reach, the denoise call and the initial noise."""
    record = {"batch_hooks": [], "calls": [], "noise": []}

    def _spy(name, fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            record["batch_hooks"].append(name)
            return fn(*args, **kwargs)

        monkeypatch.setattr(video_batch, name, wrapper)

    for name in (
        "row_generators",
        "per_row_decode",
        "per_row_encode",
        "per_row_first_frame",
        "eager_render",
        "auto_size_decline",
        "request_decline_reason",
        "load_decline_reason",
        "request_key",
        "max_rows",
    ):
        _spy(name, getattr(video_batch, name))

    seal = backend._seal_batch_rows

    def _seal(*args, **kwargs):
        record["batch_hooks"].append("_seal_batch_rows")
        return seal(*args, **kwargs)

    monkeypatch.setattr(backend, "_seal_batch_rows", _seal)

    pipe = backend._state.pipe
    cls = type(pipe)
    original_call = cls.__call__

    @functools.wraps(original_call)
    def _call(self, *args, **kwargs):
        record["calls"].append(dict(kwargs))
        return original_call(self, *args, **kwargs)

    monkeypatch.setattr(cls, "__call__", _call)
    prepare = pipe.prepare_latents

    @functools.wraps(prepare)
    def _prepare(*args, **kwargs):
        out = prepare(*args, **kwargs)
        first = out[0] if isinstance(out, tuple) else out
        record["noise"].append(first.detach().clone())
        return out

    monkeypatch.setattr(pipe, "prepare_latents", _prepare, raising = False)
    return record


def _lone_render(saved, mode, video_id):
    # A fresh patch scope per arm: the spies of one arm never wrap (or record) another's render.
    with pytest.MonkeyPatch.context() as monkeypatch:
        backend = _vb._backend(monkeypatch)
        _set_mode(monkeypatch, mode)
        record = _instrument(monkeypatch, backend)
        stats = video_batch.counts()
        started = time.monotonic()
        _vb._solo(backend, "a red fox in tall grass", 1234, video_id)
        record["elapsed"] = time.monotonic() - started
    record["forming"] = backend._forming
    record["request_shape"] = dict(backend._last_request_shape or {})
    record["stats_delta"] = {k: video_batch.counts()[k] - stats.get(k, 0) for k in stats}
    record["frames"] = _vb._frames(saved, video_id)
    return record


def test_g1_lone_clip_is_byte_identical_and_never_touches_the_batch_path(
    monkeypatch, saved, few_threads
):
    """G1-wait, G1-bytes, G1-memory, G1-graphs on the engine: one clip alone, under Auto (env unset), ``off`` and
    ``force``, never seals, never forms a batch, never reaches a per-row / eager / batch-policy hook, passes the
    plain single prompt and single seeded generator to the pipeline, draws byte-identical initial noise and
    returns byte-identical frames, with a request shape (the calibration / pricing input) carrying no batch."""
    import torch

    runs = {mode: _lone_render(saved, mode, f"lone-{mode}") for mode in _MODES}
    for mode, run in runs.items():
        assert run["batch_hooks"] == [], (mode, run["batch_hooks"])
        assert run["forming"] is None, mode
        assert run["stats_delta"] == {"batches": 0, "rows": 0, "declined": 0}, mode
        assert "batch" not in run["request_shape"], mode
        assert len(run["calls"]) == 1, mode
        call = run["calls"][0]
        assert isinstance(call.get("prompt"), str), (mode, call.get("prompt"))
        assert isinstance(call.get("generator"), torch.Generator), (
            mode,
            type(call.get("generator")),
        )
        # No seal wait can hide in a lone render: far below the seal's bound.
        assert run["elapsed"] < video_batch.SEAL_TIMEOUT_S, (mode, run["elapsed"])

    base = runs["off"]
    for mode in (None, "force"):
        run = runs[mode]
        assert len(run["noise"]) == len(base["noise"]) >= 1
        for got, want in zip(run["noise"], base["noise"]):
            assert torch.equal(got, want), mode
        assert run["frames"].shape == base["frames"].shape
        assert (run["frames"] == base["frames"]).all(), mode
        shape = {k: v for k, v in run["request_shape"].items()}
        assert shape == base["request_shape"], mode
        plain = {
            k: v
            for k, v in run["calls"][0].items()
            if k not in ("generator", "callback_on_step_end")
        }
        plain_base = {
            k: v
            for k, v in base["calls"][0].items()
            if k not in ("generator", "callback_on_step_end")
        }
        assert sorted(plain) == sorted(plain_base), mode


def test_g1_a_drainer_sealed_batch_with_no_riders_never_waits(monkeypatch):
    """G1-wait: the seal wait is bounded by the drainer's word; once the drainer sealed (it seals in a
    ``finally`` on every pass), ``_seal_batch_rows`` returns at the first wait with no rider, no timer tick and
    no batch counted, so even a clip that opened a batch nobody joined starts its denoise at once."""
    forming = video_batch.Forming(key = ("k",), state = object())
    forming.sealed.set()
    waits: list = []
    real_wait = forming.sealed.wait

    def _wait(timeout = None):
        waits.append(timeout)
        return real_wait(0)

    forming.sealed.wait = _wait
    ticks: list = []
    monkeypatch.setattr(video_module.time, "monotonic", lambda: ticks.append(1) or 1000.0)
    fake = types.SimpleNamespace(_lock = threading.Lock(), _teardown_waiters = 0)
    stats = video_batch.counts()
    riders = video_module.VideoBackend._seal_batch_rows(fake, forming, None)
    assert riders == []
    assert len(waits) == 1
    assert video_batch.counts() == stats


# ---- routes: the idle path and a lone queued clip ------------------------------------------------


def _forbid_batch_policy(monkeypatch, routes):
    def _boom(name):
        def fail(*_a, **_k):
            raise AssertionError(f"{name} ran on the idle path")

        return fail

    monkeypatch.setattr(video_batch, "mode", _boom("video_batch.mode"))
    monkeypatch.setattr(video_batch, "max_rows", _boom("video_batch.max_rows"))
    monkeypatch.setattr(routes, "_batch_mates", _boom("_batch_mates"))
    monkeypatch.setattr(routes, "_batch_shape", _boom("_batch_shape"))
    monkeypatch.setattr(routes, "_fill_video_batch", _boom("_fill_video_batch"))
    monkeypatch.setattr(routes, "_seal_video_batch", _boom("_seal_video_batch"))


@pytest.mark.parametrize("mode", _MODES)
def test_g1_idle_direct_start_runs_before_any_batch_policy_or_timer(monkeypatch, mode):
    """G1-wait on the route: a request on an idle engine with nothing queued starts inside ``_start_now``,
    the first thing the create route does, with no batch policy read, no coalescing wait and no queue entry."""
    from routes import video as routes

    _set_mode(monkeypatch, mode)
    _forbid_batch_policy(monkeypatch, routes)
    monkeypatch.setattr(routes, "_VIDEO_QUEUE", [])
    monkeypatch.setattr(routes, "_admitting", set())
    monkeypatch.setattr(routes, "_video_engine_busy", lambda: False)
    starts: list = []

    async def _start():
        starts.append(time.monotonic())
        return "ok"

    async def scenario():
        began = time.monotonic()
        result = await routes._start_now(_start, 1)
        return began, result

    began, result = asyncio.run(scenario())
    assert result == (True, "ok")
    assert len(starts) == 1 and starts[0] - began < 1.0
    assert routes._VIDEO_QUEUE == [] and routes._admitting == set()


@pytest.mark.parametrize("mode", _MODES)
def test_g1_a_lone_queued_clip_starts_alone_without_opening_or_sealing_a_batch(monkeypatch, mode):
    """G1-wait / G1-graphs on the drainer: the only clip in the queue starts with ``batch=None`` (so the
    engine never builds a Forming, an AllCancelled or a seal wait), and no seal or join is attempted."""
    head, routes = _vb._entry("h")
    _set_mode(monkeypatch, mode)
    calls: list = []

    async def _start(entry, batch = None):
        calls.append((entry.id, batch))
        routes._VIDEO_QUEUE.remove(entry)
        return routes._QUEUE_MOVED

    sealed: list = []
    fake = types.SimpleNamespace(
        forming_batch = lambda: True, seal_batch = lambda: sealed.append(True) or 1
    )
    monkeypatch.setattr(video_module, "get_video_backend", lambda: fake)
    monkeypatch.setattr(routes, "_VIDEO_QUEUE", [head])
    monkeypatch.setattr(routes, "_admitting", set())
    monkeypatch.setattr(routes, "_ordered_queue", lambda: list(routes._VIDEO_QUEUE))
    monkeypatch.setattr(routes, "_start_queued_video", _start)
    assert asyncio.run(routes._drain_video_queue_once()) is True
    assert calls == [("h", None)]
    assert sealed == []
    assert routes._batch_kwargs(None) == {}


def test_g1_one_clip_is_priced_as_one_clip():
    """G1-memory: the batch price of one row is exactly the one-clip price (never a reserved extra row), with
    and without a recorded one-clip peak."""
    from core.inference import video_stream_residency as vsr

    key = vsr.calibration_key("wan2.2-ti2v-5b", "r", "group", "cuda:0", probe = "g1-single")
    assert vsr.batch_denoise_mib(key, 100, 1, 4096) == 4096
    vsr._PRE_DECODE[key] = {100: 6000}
    try:
        assert vsr.batch_denoise_mib(key, 100, 1, 4096) == 6000
    finally:
        vsr._PRE_DECODE.pop(key, None)
    assert video_batch.auto_size_decline(types.SimpleNamespace(family = None), 1) is None


# ---- image queue: a single job takes the slot at once --------------------------------------------


def test_g1_a_single_image_job_takes_the_slot_without_waiting(monkeypatch):
    """G1-wait on the image FIFO: with no direct run in flight, no settle window, no held multi-run sequence and
    no render on the engine, the queue's real idle gate (routes.inference._wait_for_direct_image_runs) returns
    on its first check, and the lone job is running on the next loop turn, with no sleep."""
    from core.inference.image_queue import ImageGenerationQueue
    from routes import inference as image_routes

    monkeypatch.setattr(image_routes, "_direct_image_runs", 0)
    monkeypatch.setattr(image_routes, "_diffusion_persist_active", 0)
    monkeypatch.setattr(image_routes, "_direct_image_last_end", 0.0)
    monkeypatch.setattr(image_routes, "_direct_sequences", {})
    monkeypatch.setattr(image_routes, "_engine_rendering", lambda: False)
    sleeps: list = []
    real_sleep = asyncio.sleep

    async def _sleep(delay, *args, **kwargs):
        if delay:
            sleeps.append(delay)
        return await real_sleep(0)

    monkeypatch.setattr(image_routes.asyncio, "sleep", _sleep)
    started: list = []
    release = None

    async def runner(job):
        started.append(job.request.prompt)
        await release.wait()
        return ["img"]

    async def scenario():
        nonlocal release
        release = asyncio.Event()
        queue = ImageGenerationQueue(runner, image_routes._wait_for_direct_image_runs)
        job = queue.enqueue(
            types.SimpleNamespace(account_id = "solo"), types.SimpleNamespace(prompt = "p")
        )
        for _ in range(3):
            await real_sleep(0)
        status = job.status
        release.set()
        for _ in range(3):
            await real_sleep(0)
        return status, job.status

    running, final = asyncio.run(scenario())
    assert running == "running" and started == ["p"]
    assert final == "done"
    assert sleeps == []
