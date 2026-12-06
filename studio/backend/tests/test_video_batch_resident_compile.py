# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import threading
import time
import types

import pytest

from core.inference import video_batch, video_batch_compile
from core.inference.video_families import detect_video_family


def _torch():
    return pytest.importorskip("torch")


REPLAYS = [0]


def _counting_backend(log: list):
    def backend(gm, example_inputs):
        log.append(threading.current_thread().name)

        def run(*args):
            REPLAYS[0] += 1
            return gm.forward(*args)

        return run

    return backend


def _dit(log: list):
    torch = _torch()

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)

        def forward(self, hidden_states, timestep):
            return self.proj(hidden_states) * (1 + timestep[:, None, None])

    class Dit(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block(), Block()])
            self.calls = []

        def forward(self, hidden_states, timestep):
            self.calls.append(int(hidden_states.shape[0]))
            for block in self.blocks:
                hidden_states = block(hidden_states, timestep)
            return hidden_states

    torch.manual_seed(0)
    dit = Dit().eval()
    for block in dit.blocks:
        block.compile(backend = _counting_backend(log), dynamic = False, fullgraph = True)
    return dit


def _state(dit, **fields):
    base = dict(
        family = detect_video_family("Lightricks/LTX-2.5-Diffusers"),
        engine = "diffusers",
        transformer_cache = None,
        vram_split_cards = None,
        offload_policy = "none",
        memory_mode = "auto",
        device = "cuda",
        pipe = types.SimpleNamespace(transformer = dit),
    )
    base.update(fields)
    return types.SimpleNamespace(**base)


@pytest.fixture
def resident(monkeypatch):
    from core.inference import video_ltx25

    monkeypatch.delenv(video_batch.ENV, raising = False)
    monkeypatch.delenv(video_batch_compile.ENV, raising = False)
    monkeypatch.delenv(video_ltx25.TWO_STAGE_ENV, raising = False)
    monkeypatch.setenv(video_batch_compile.IDLE_ENV, "0")
    monkeypatch.setattr(video_batch, "resident_card", lambda state: True)
    if not video_batch.eager_batch_available():
        pytest.skip(reason = "torch has no compiler.set_stance: the ready-batch stance needs it")
    _torch()._dynamo.reset()
    from core.inference.video_ltx2 import ensure_recompile_limit

    ensure_recompile_limit()
    yield
    _torch()._dynamo.reset()


def _solo(dit, frames: int = 3):
    torch = _torch()
    with torch.inference_mode():
        dit(torch.ones(1, frames, 4), torch.full((1,), 0.5))
        dit(torch.ones(1, frames * 2, 4), torch.full((1,), 0.25))


def _batch(
    dit,
    rows: int,
    frames: int = 3,
):
    torch = _torch()
    with torch.inference_mode():
        dit(torch.ones(rows, frames, 4), torch.full((rows,), 0.5))
        dit(torch.ones(rows, frames * 2, 4), torch.full((rows,), 0.25))


def _wait(shapes, timeout = 60.0):
    deadline = time.monotonic() + timeout
    while shapes.job is not None and shapes.job.compiling():
        assert time.monotonic() < deadline, shapes.describe()
        time.sleep(0.02)


KEY = video_batch.request_key(
    width = 768,
    height = 512,
    num_frames = 49,
    fps = None,
    steps = 8,
    guidance = 1.0,
    guidance_2 = None,
    flow_shift = None,
)


def _record_and_compile(state, dit):
    with video_batch_compile.recording(state, KEY):
        _solo(dit)
    video_batch_compile.release(state, None)
    shapes = video_batch_compile.shapes(state)
    assert shapes is not None
    _wait(shapes)
    return shapes


def test_a_resident_compiled_ltx25_shape_batches_only_once_compiled(resident):
    log: list = []
    dit = _dit(log)
    _solo(dit)
    state = _state(dit)
    assert video_batch.resident_compiled(state)
    assert video_batch.load_decline_reason(state) is None
    assert "not compiled yet" in video_batch_compile.shape_decline(state, KEY)
    assert video_batch_compile.batch_limit(state, KEY, 4) == 1
    assert not video_batch_compile.batch_ready(state, KEY, 2)
    shapes = video_batch_compile.shapes(state, create = True)
    shapes.note(KEY, 2, 1.0, None)
    assert video_batch_compile.shape_decline(state, KEY) is None
    assert video_batch_compile.batch_limit(state, KEY, 4) == 2
    assert video_batch_compile.batch_ready(state, KEY, 2)
    assert not video_batch_compile.batch_ready(state, KEY, 4)
    other = KEY[:2] + (97,) + KEY[3:]
    assert "not compiled yet" in video_batch_compile.shape_decline(state, other)
    shapes.note(KEY, 4, 1.0, None)
    assert video_batch_compile.batch_limit(state, KEY, 4) == 4
    assert video_batch_compile.batch_limit(state, KEY, 3) == 3
    assert video_batch_compile.batch_ready(state, KEY, 4)
    assert not video_batch_compile.batch_ready(state, KEY, 3)


def test_idle_compile_builds_the_gated_size_off_the_request_and_a_ready_batch_never_compiles(
    resident,
):
    torch = _torch()
    log: list = []
    dit = _dit(log)
    _solo(dit)
    state = _state(dit)
    solo_graphs = len(log)
    assert solo_graphs >= 2
    shapes = _record_and_compile(state, dit)
    assert video_batch_compile.ready_sizes(state, KEY) == frozenset(
        video_batch_compile.SIZES
    ), shapes.describe()
    idle = log[solo_graphs:]
    assert len(idle) == len(video_batch_compile.SIZES) * solo_graphs and all(
        name == "unsloth-diffusion-bg-compile" for name in idle
    ), idle
    ready_graphs = len(log)
    for rows in video_batch_compile.SIZES:
        replays = REPLAYS[0]
        with video_batch.eager_render(state.pipe, compiled_ready = True):
            _batch(dit, rows)
        assert REPLAYS[0] - replays == 4, rows
    assert len(log) == ready_graphs
    replays = REPLAYS[0]
    with video_batch.eager_render(state.pipe):
        _batch(dit, 2)
    assert REPLAYS[0] == replays and len(log) == ready_graphs
    for rows in (2, 3):
        with video_batch.eager_render(state.pipe, compiled_ready = True):
            _batch(dit, rows)
    assert len(log) == ready_graphs
    with torch.inference_mode():
        x, t = torch.randn(4, 3, 4), torch.rand(4)
        with video_batch.eager_render(state.pipe, compiled_ready = True):
            ready = dit(x, t)
        compiled = dit(x, t)
    assert torch.equal(ready, compiled)
    video_batch_compile.close(state)


def test_a_batch_before_its_size_is_ready_never_compiles(resident):
    log: list = []
    dit = _dit(log)
    _solo(dit)
    state = _state(dit)
    before = len(log)
    with video_batch.eager_render(state.pipe, compiled_ready = False):
        _batch(dit, 2)
    assert len(log) == before


def test_a_failed_or_cancelled_solo_render_records_nothing(resident):
    log: list = []
    dit = _dit(log)
    _solo(dit)
    state = _state(dit)
    with pytest.raises(RuntimeError):
        with video_batch_compile.recording(state, KEY):
            _solo(dit)
            raise RuntimeError("cancelled")
    video_batch_compile.release(state, None)
    shapes = video_batch_compile.shapes(state)
    assert shapes.job is None and not shapes.calls and not shapes.queue
    assert video_batch_compile.ready_sizes(state, KEY) == frozenset()


def test_the_idle_compile_waits_for_idle_and_a_render_stops_it(resident, monkeypatch):
    monkeypatch.setenv(video_batch_compile.IDLE_ENV, "0.4")
    log: list = []
    dit = _dit(log)
    _solo(dit)
    state = _state(dit)
    solo_graphs = len(log)
    with video_batch_compile.recording(state, KEY):
        _solo(dit)
    video_batch_compile.release(state, None)
    shapes = video_batch_compile.shapes(state)
    assert shapes.job is not None and shapes.job.compiling()
    from core.inference import diffusion_bg_compile

    assert diffusion_bg_compile.any_compiling()
    held = video_batch_compile.hold(state)
    assert held is not None and held[1] is True
    assert not diffusion_bg_compile.any_compiling()
    log_before = len(log)
    with video_batch.eager_render(state.pipe, compiled_ready = False):
        _batch(dit, 2)
    assert len(log) == log_before
    time.sleep(0.8)
    assert len(log) == solo_graphs
    assert video_batch_compile.ready_sizes(state, KEY) == frozenset()
    video_batch_compile.release(state, held)
    _wait(shapes)
    assert video_batch_compile.ready_sizes(state, KEY) == frozenset(video_batch_compile.SIZES)
    assert shapes.describe()["holds"] == 1


def test_unload_cancels_a_pending_idle_compile(resident, monkeypatch):
    monkeypatch.setenv(video_batch_compile.IDLE_ENV, "30")
    log: list = []
    dit = _dit(log)
    _solo(dit)
    state = _state(dit)
    solo_graphs = len(log)
    with video_batch_compile.recording(state, KEY):
        _solo(dit)
    video_batch_compile.release(state, None)
    shapes = video_batch_compile.shapes(state)
    job = shapes.job
    assert job is not None and job.compiling()
    started = time.monotonic()
    video_batch_compile.close(state)
    assert time.monotonic() - started < 10.0
    assert not job.compiling()
    assert len(log) == solo_graphs
    assert video_batch_compile.ready_sizes(state, KEY) == frozenset()
    with video_batch_compile.recording(state, KEY):
        _solo(dit)
    video_batch_compile.release(state, None)
    assert shapes.job is None and not shapes.queue


def test_the_kill_switch_keeps_resident_loads_serial_and_records_nothing(resident, monkeypatch):
    log: list = []
    dit = _dit(log)
    _solo(dit)
    monkeypatch.setenv(video_batch_compile.ENV, "0")
    state = _state(dit)
    assert not video_batch.resident_compiled(state)
    assert "compiled" in video_batch.load_decline_reason(state)
    assert video_batch_compile.shape_decline(state, KEY) is None
    assert video_batch_compile.batch_limit(state, KEY, 4) == 4
    with video_batch_compile.recording(state, KEY):
        _solo(dit)
    video_batch_compile.release(state, None)
    assert video_batch_compile.shapes(state) is None


def test_only_the_measured_load_is_a_candidate(resident, monkeypatch):
    from core.inference import video_ltx25

    log: list = []
    dit = _dit(log)
    assert video_batch.resident_compiled(_state(dit))
    for fields in (
        dict(memory_mode = "low_vram", offload_policy = "streaming"),
        dict(offload_policy = "group"),
        dict(family = detect_video_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers")),
        dict(pipe = types.SimpleNamespace(transformer = dit, _unsloth_cuda_graphs = [object()])),
        dict(pipe = types.SimpleNamespace(transformer = dit, _unsloth_ltx25_dev = True)),
        dict(transformer_cache = "fbcache"),
        dict(pipe = types.SimpleNamespace(transformer = _torch().nn.Linear(2, 2))),
    ):
        assert not video_batch.resident_compiled(_state(dit, **fields)), fields
    monkeypatch.setattr(video_batch, "resident_card", lambda state: False)
    assert not video_batch.resident_compiled(_state(dit))
    monkeypatch.setattr(video_batch, "resident_card", lambda state: True)
    monkeypatch.setenv(video_ltx25.TWO_STAGE_ENV, "0")
    assert not video_batch.resident_compiled(_state(dit))
    assert "compiled" in video_batch.load_decline_reason(_state(dit))
    monkeypatch.delenv(video_ltx25.TWO_STAGE_ENV)
    for chosen in ("force", "off"):
        monkeypatch.setenv(video_batch.ENV, chosen)
        assert not video_batch.resident_compiled(_state(dit)), chosen
        assert video_batch_compile.shape_decline(_state(dit), KEY) is None
    monkeypatch.setenv(video_batch.ENV, "force")
    assert video_batch.load_decline_reason(_state(dit)) is None
    monkeypatch.setenv(video_batch.ENV, "off")
    assert video_batch.load_decline_reason(_state(dit)) == f"{video_batch.ENV}=off"
    # A compiled Low VRAM LTX-2.5 load keeps #21718's eager batch.
    monkeypatch.delenv(video_batch.ENV)
    low = _state(dit, memory_mode = "low_vram", offload_policy = "streaming")
    assert video_batch.load_decline_reason(low) is None
    assert video_batch_compile.shape_decline(low, KEY) is None
    assert video_batch_compile.batch_limit(low, KEY, 4) == 4


def test_the_idle_compile_starts_no_call_while_another_request_is_in_flight(resident, monkeypatch):
    busy = [1]
    monkeypatch.setattr(video_batch_compile, "_work_in_flight", lambda: busy[0])
    log: list = []
    dit = _dit(log)
    _solo(dit)
    state = _state(dit)
    solo_graphs = len(log)
    with video_batch_compile.recording(state, KEY):
        _solo(dit)
    video_batch_compile.release(state, None)
    shapes = video_batch_compile.shapes(state)
    time.sleep(0.8)
    assert len(log) == solo_graphs and video_batch_compile.ready_sizes(state, KEY) == frozenset()
    busy[0] = 0
    _wait(shapes)
    assert video_batch_compile.ready_sizes(state, KEY) == frozenset(video_batch_compile.SIZES)


def test_only_sizes_that_passed_the_gate_compile_and_others_render_one_at_a_time(resident):
    assert video_batch_compile.SIZES == (4,)
    log: list = []
    dit = _dit(log)
    _solo(dit)
    state = _state(dit)
    shapes = _record_and_compile(state, dit)
    assert video_batch_compile.ready_sizes(state, KEY) == frozenset({4}), shapes.describe()
    assert video_batch_compile.batch_limit(state, KEY, 4) == 4
    assert video_batch.auto_size_decline(state, 4, KEY) is None
    for rows in (2, 3):
        assert video_batch.auto_size_decline(state, rows, KEY) is not None, rows
        assert not video_batch_compile.batch_ready(state, KEY, rows)
    other = KEY[:2] + (97,) + KEY[3:]
    assert "not 4" in video_batch.auto_size_decline(state, 4, other)
    low = _state(dit, memory_mode = "low_vram", offload_policy = "streaming")
    assert video_batch.auto_size_decline(low, 2, KEY) is None
    video_batch_compile.close(state)


def test_a_failed_idle_compile_schedule_never_fails_the_render(resident, monkeypatch):
    state = _state(_dit([]))
    found = video_batch_compile.shapes(state, create = True)

    def boom(logger = None):
        raise RuntimeError("no thread")

    monkeypatch.setattr(found, "schedule", boom)
    video_batch_compile.release(state, None, None)
    video_batch_compile.close(state)


def test_a_render_stops_an_idle_compile_waiting_on_other_work_without_freeze(resident, monkeypatch):
    from core.inference import diffusion_bg_compile

    monkeypatch.setenv(diffusion_bg_compile.FREEZE_ENV, "0")
    busy = [1]
    monkeypatch.setattr(video_batch_compile, "_work_in_flight", lambda: busy[0])
    log: list = []
    dit = _dit(log)
    _solo(dit)
    state = _state(dit)
    with video_batch_compile.recording(state, KEY):
        _solo(dit)
    video_batch_compile.release(state, None)
    shapes = video_batch_compile.shapes(state)
    time.sleep(0.3)
    held: list = []
    holder = threading.Thread(
        target = lambda: held.append(video_batch_compile.hold(state)), daemon = True
    )
    holder.start()
    holder.join(5.0)
    try:
        assert not holder.is_alive() and held and held[0][1] is True
    finally:
        busy[0] = 0
        holder.join(5.0)
    video_batch_compile.release(state, held[0] if held else None)
    _wait(shapes)
    assert video_batch_compile.ready_sizes(state, KEY) == frozenset(video_batch_compile.SIZES)


def test_work_arriving_during_the_idle_grace_still_holds_the_compile(resident, monkeypatch):
    monkeypatch.setenv(video_batch_compile.IDLE_ENV, "0.4")
    busy = [0]
    monkeypatch.setattr(video_batch_compile, "_work_in_flight", lambda: busy[0])
    log: list = []
    dit = _dit(log)
    _solo(dit)
    state = _state(dit)
    solo_graphs = len(log)
    with video_batch_compile.recording(state, KEY):
        _solo(dit)
    video_batch_compile.release(state, None)
    shapes = video_batch_compile.shapes(state)
    time.sleep(0.1)
    busy[0] = 1
    time.sleep(1.0)
    assert len(log) == solo_graphs and video_batch_compile.ready_sizes(state, KEY) == frozenset()
    busy[0] = 0
    _wait(shapes)
    assert video_batch_compile.ready_sizes(state, KEY) == frozenset(video_batch_compile.SIZES)
