# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A resident, compiled LTX-2.5 load batches concurrent clips only at (shape, batch size) pairs compiled in idle
time (video_batch_compile): a solo render records its DiT calls, an idle-only background thread replays them at 2
and 4 rows, a render stops that thread, and nothing compiles on a user's request. Until a size is ready the clips
render one at a time, as before; UNSLOTH_VIDEO_BATCH_RESIDENT_COMPILE=0 turns it all off."""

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
    """Records each graph compiled (by thread) and counts every replay of a compiled graph."""

    def backend(gm, example_inputs):
        log.append(threading.current_thread().name)

        def run(*args):
            REPLAYS[0] += 1
            return gm.forward(*args)

        return run

    return backend


def _dit(log: list):
    """A tiny DiT with one compiled repeated block (static shapes, like the LTX-2.5 regional compile)."""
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
    """Auto, the kill switch on, two stages, a CUDA card with set_stance; no idle wait."""
    from core.inference import video_ltx25

    monkeypatch.delenv(video_batch.ENV, raising = False)
    monkeypatch.delenv(video_batch_compile.ENV, raising = False)
    monkeypatch.delenv(video_ltx25.TWO_STAGE_ENV, raising = False)
    monkeypatch.setenv(video_batch_compile.IDLE_ENV, "0")
    monkeypatch.setattr(video_batch, "resident_card", lambda state: True)
    if not video_batch.eager_batch_available():
        pytest.skip("torch has no compiler.set_stance")
    _torch()._dynamo.reset()
    from core.inference.video_ltx2 import ensure_recompile_limit

    # What every LTX-2.5 render thread sets (2 blocks x several shapes here).
    ensure_recompile_limit()
    yield
    _torch()._dynamo.reset()


def _solo(dit, frames: int = 3):
    """One clip's two stages: two DiT call shapes."""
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
    """Readiness gates each (shape, batch size): none ready = one clip at a time, as before."""
    log: list = []
    dit = _dit(log)
    _solo(dit)
    state = _state(dit)
    assert video_batch.resident_compiled(state)
    # The load itself no longer refuses for being compiled or resident ...
    assert video_batch.load_decline_reason(state) is None
    # ... but this shape is not compiled at any batch size yet.
    assert "not compiled yet" in video_batch_compile.shape_decline(state, KEY)
    assert video_batch_compile.batch_limit(state, KEY, 4) == 1
    assert not video_batch_compile.batch_ready(state, KEY, 2)
    shapes = video_batch_compile.shapes(state, create = True)
    shapes.note(KEY, 2, 1.0, None)
    assert video_batch_compile.shape_decline(state, KEY) is None
    assert video_batch_compile.batch_limit(state, KEY, 4) == 2
    assert video_batch_compile.batch_ready(state, KEY, 2)
    assert not video_batch_compile.batch_ready(state, KEY, 4)
    # Another shape is still not compiled.
    other = KEY[:2] + (97,) + KEY[3:]
    assert "not compiled yet" in video_batch_compile.shape_decline(state, other)
    shapes.note(KEY, 4, 1.0, None)
    assert video_batch_compile.batch_limit(state, KEY, 4) == 4
    assert video_batch_compile.batch_limit(state, KEY, 3) == 3
    assert video_batch_compile.batch_ready(state, KEY, 4)
    assert not video_batch_compile.batch_ready(state, KEY, 3)


def test_idle_compile_builds_sizes_2_and_4_off_the_request_and_a_ready_batch_never_compiles(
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
    # Two call shapes (the stages) at each idle size, all compiled on the idle thread.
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
        # Every block call replayed a graph the idle compile built (2 blocks x 2 stages).
        assert REPLAYS[0] - replays == 4, rows
    assert len(log) == ready_graphs
    # Not ready: the batch runs eager (no replay, no compile).
    replays = REPLAYS[0]
    with video_batch.eager_render(state.pipe):
        _batch(dit, 2)
    assert REPLAYS[0] == replays and len(log) == ready_graphs
    # A guard miss under the ready stance runs eager instead of compiling (3 rows, and 2: never compiled).
    for rows in (2, 3):
        with video_batch.eager_render(state.pipe, compiled_ready = True):
            _batch(dit, rows)
    assert len(log) == ready_graphs
    # The batch replays the idle compile's graphs: same numbers as a compiled call at that size.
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
    """Scheduled after a render, it starts only after the idle grace; a render that starts holds it; unload ends it."""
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

    # Compiling (here: waiting out the idle grace): a process-wide stance must stay off.
    assert diffusion_bg_compile.any_compiling()
    # A render arrives inside the idle grace: the compile stays stopped while it runs.
    held = video_batch_compile.hold(state)
    assert held is not None and held[1] is True
    # Held, it starts no frame: that render's batch may take the process-wide stance (process_stance).
    assert not diffusion_bg_compile.any_compiling()
    log_before = len(log)
    with video_batch.eager_render(state.pipe, compiled_ready = False):
        _batch(dit, 2)
    assert len(log) == log_before
    time.sleep(0.8)
    assert len(log) == solo_graphs
    assert video_batch_compile.ready_sizes(state, KEY) == frozenset()
    # The render ends: the compile resumes once Studio has stayed idle for the grace.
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
    # A closed load records and schedules nothing more.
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
    """Low VRAM, one stage, Wan, CUDA graphs, the dev DiT, a non-CUDA card, an eager DiT, force and off: unchanged."""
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
        # Each reads as before: force batches eager, off never batches.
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
    """Idle means no request at all: an image render or a chat request in flight keeps it waiting."""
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
    """Size 4 passed the paired quality gate on this path, size 2 did not: a sealed batch of 2 or 3 renders one clip
    at a time even when 4 is ready; other loads keep their own size rules."""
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
    # A Low VRAM load: only the family's gated sizes, as before.
    low = _state(dit, memory_mode = "low_vram", offload_policy = "streaming")
    assert video_batch.auto_size_decline(low, 2, KEY) is None
    video_batch_compile.close(state)
