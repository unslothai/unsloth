# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The T4 native W8A8 tile race of a shape with no stored verdict runs between renders, never inside one (CPU, fakes).

Before, ``native_prepare`` raced every (N, K) of the DiT inside its first forward, so the first denoise step of the
first render after a cache miss paid for every race. A render now runs those shapes on the stock ``_int_mm`` path
(``native_tile`` None) and the race runs on the deferred-race thread once Studio is idle, one shape per unit; its
verdict is the one an inline race stores, and a later process reads it back without racing."""

from __future__ import annotations

import contextlib
import threading
import time

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")

_DEV = torch.device("cuda", 0)
_TILES = {m: (2 if m >= 4096 else None) for m in cut._NATIVE_RACE_M}
_P = len(cut._NATIVE_RACE_M)


class _Wq:
    """A CUDA-looking int8 weight (shape and card only)."""

    is_cuda = True
    device = _DEV

    def __init__(self, n, k):
        self.shape = (n, k)


@pytest.fixture
def env(monkeypatch):
    for env_ in (
        cut.CUTLASS_ENV,
        cut.CUTLASS_LIB_ENV,
        cut.SUSTAINED_ENV,
        defer.DEFER_ENV,
        defer.MAX_RENDERS_ENV,
    ):
        monkeypatch.delenv(env_, raising = False)
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    defer._reset_for_tests()
    cut._NATIVE_PLAN.clear()
    cut._NATIVE_RACES.clear()
    cut._NATIVE_DEFERRED.clear()
    cut._NATIVE_INLINE.clear()
    table: dict = {}
    raced: list = []
    gate: list = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda *a_: contextlib.nullcontext())
    monkeypatch.setattr(cut, "probed_tiles", lambda index: (1, 2, 3))
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: "T4|ck")
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: {k_: dict(v) for k_, v in table.items()})
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: (table.clear(), table.update(t)))
    to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, *a_, **k_: self
        if a_ and isinstance(a_[0], torch.device)
        else to(self, *a_, **k_),
    )

    def fake_race(
        index,
        w,
        ws,
        bias,
        xs_dt,
        today,
        m,
        epilogue = cut.EPI_TORCHAO,
    ):
        for fn in gate:
            fn(w.shape, m)
        raced.append((w.shape, m, threading.current_thread().name))
        return {"tile": _TILES[m], "us": {}}

    monkeypatch.setattr(cut, "race", fake_race)
    yield table, raced, gate
    defer._reset_for_tests()
    cut._NATIVE_PLAN.clear()
    cut._NATIVE_RACES.clear()
    cut._NATIVE_DEFERRED.clear()
    cut._NATIVE_INLINE.clear()


def _wait_state(*states, timeout = 10.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        st = defer.status()
        if st["state"] in states and not st["running"]:
            return st
        time.sleep(0.01)
    raise AssertionError(f"deferred race stuck: {defer.status()}")


def _render(*weights):
    """One image render: the forward of each layer calls the request-path hook, as NativeWeightOnlyLinear does."""
    with defer.allow():
        refresh = defer.render_begin()
        for w in weights:
            cut.native_prepare_or_defer(w, torch.float16, False)
        return refresh


def test_the_request_path_never_runs_the_tile_race(env):
    table, raced, _ = env
    w1, w2 = _Wq(3072, 3072), _Wq(9216, 3072)
    _render(w1, w2)
    assert raced == []  # the first step runs the stock _int_mm path
    assert (0, 3072, 3072) not in cut._NATIVE_PLAN and (0, 9216, 3072) not in cut._NATIVE_PLAN
    assert defer.status()["state"] == "pending" and defer.status()["shapes"] == 2
    time.sleep(0.2)
    assert raced == []  # nothing races while the render runs
    # the next forward of the same render queues nothing twice
    with defer.allow():
        cut.native_prepare_or_defer(w1, torch.float16, False)
    assert defer.status()["shapes"] == 2
    defer.render_end()
    _wait_state("done")


def test_idle_runs_the_race_and_the_next_render_re_records_on_its_tiles(env):
    table, raced, _ = env
    w1, w2 = _Wq(3072, 3072), _Wq(9216, 3072)
    _render(w1, w2)
    defer.render_end()
    _wait_state("done")
    assert [(s, m) for s, m, _t in raced] == [
        (s, m) for s in ((3072, 3072), (9216, 3072)) for m in cut._NATIVE_RACE_M
    ]
    assert all(t == "unsloth-int8-cutlass-defer" for _s, _m, t in raced)
    assert (
        cut._NATIVE_PLAN[(0, 3072, 3072)] == _TILES and cut._NATIVE_PLAN[(0, 9216, 3072)] == _TILES
    )
    assert not cut._NATIVE_DEFERRED
    # a tile won: the next render drops its CUDA graphs and records them on the tile
    assert _render(w1, w2) is True
    defer.render_end()


def test_the_deferred_verdict_is_the_inline_one(env):
    """Same race, same inputs, same pick: only where it runs moves (``UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER=0``)."""
    table, raced, _ = env
    cut.native_prepare(_Wq(3072, 3072), torch.float16, False)  # not armed: inline, as before
    inline = dict(cut._NATIVE_PLAN)
    inline_table = {k_: dict(v) for k_, v in table.items()}
    cut._NATIVE_PLAN.clear()
    table.clear()
    w = _Wq(3072, 3072)  # the layer holds its weight
    _render(w)
    defer.render_end()
    _wait_state("done")
    assert cut._NATIVE_PLAN == inline and table == inline_table


def test_a_request_arriving_mid_race_waits_for_one_unit_only(env):
    table, raced, gate = env
    release = threading.Event()
    racing = threading.Event()

    def hold(shape, m):
        if shape == (3072, 3072) and m == 512:
            racing.set()
            assert release.wait(10)

    gate.append(hold)
    w1, w2, w3 = _Wq(3072, 3072), _Wq(9216, 3072), _Wq(3072, 12288)
    _render(w1, w2, w3)
    defer.render_end()
    assert racing.wait(10)
    began = threading.Event()
    t = threading.Thread(target = lambda: (_render(w1, w2, w3), began.set()))
    t.start()
    time.sleep(0.2)
    assert not began.is_set()  # the shape in flight finishes first
    release.set()
    assert began.wait(10)
    t.join()
    time.sleep(0.3)
    # only the unit in flight ran; the other shapes wait for the render to end
    assert [s for s, _m, _t in raced] == [(3072, 3072)] * _P
    assert defer.status()["waits"] == 1
    defer.render_end()
    _wait_state("done")
    assert len(raced) == 3 * _P


def test_a_back_to_back_client_waits_for_nothing_in_its_first_renders(env, monkeypatch):
    """Before ``_NATIVE_TRICKLE_AFTER`` back-to-back renders no queued shape races (a render waits only for one in
    flight)."""
    table, raced, gate = env
    monkeypatch.setenv(defer.IDLE_ENV, "600")  # no idle spell between renders
    w1 = _Wq(3072, 3072)
    gate.append(
        lambda shape, m: pytest.fail("raced with a render waiting")
        if defer._STATE["active"]
        else None
    )
    for _ in range(cut._NATIVE_TRICKLE_AFTER - 1):
        _render(w1)
        defer.render_end()
    time.sleep(0.3)
    assert raced == [] and defer.status()["drains"] == 0
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    with defer._COND:
        defer._COND.notify_all()
    _wait_state("done")
    assert len(raced) == _P


def test_a_never_idle_client_still_converges_one_shape_per_render(env, monkeypatch):
    table, raced, _ = env
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    w1, w2 = _Wq(3072, 3072), _Wq(9216, 3072)
    for _ in range(cut._NATIVE_TRICKLE_AFTER - 1):
        _render(w1, w2)
        defer.render_end()
    time.sleep(0.3)
    assert raced == []
    _render(w1, w2)
    defer.render_end()  # the Nth: its end races one shape
    _render(w1, w2)  # waits for it, if still in flight
    assert [s for s, _m, _t in raced] == [(3072, 3072)] * _P
    defer.render_end()
    _wait_state("done")
    assert len(raced) == 2 * _P and defer.status()["drains"] == 0
    assert (
        cut._NATIVE_PLAN[(0, 3072, 3072)] == _TILES and cut._NATIVE_PLAN[(0, 9216, 3072)] == _TILES
    )
    assert _render(w1, w2) is True  # re-records its CUDA graphs on the winners
    defer.render_end()


def test_a_weight_offloaded_at_idle_races_inline_in_the_next_forward(env):
    table, raced, _ = env
    w = _Wq(3072, 3072)
    _render(w)
    w.is_cuda = False  # group offload parked it on the host
    defer.render_end()
    _wait_state("done")
    assert raced == [] and (0, 3072, 3072) in cut._NATIVE_INLINE
    w.is_cuda = True  # onloaded for the next forward
    _render(w)
    assert len(raced) == _P and cut._NATIVE_PLAN[(0, 3072, 3072)] == _TILES
    defer.render_end()
    g8.cancel_deferred_race()
    assert not cut._NATIVE_INLINE


def test_a_card_that_is_not_sm75_never_probes_tiles(env, monkeypatch):
    table, raced, _ = env
    probes = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    monkeypatch.setattr(cut, "probed_tiles", lambda index: probes.append(index) or (1, 2, 3))
    _render(_Wq(3072, 3072))
    defer.render_end()
    assert probes == [] and raced == [] and cut._NATIVE_PLAN[(0, 3072, 3072)] == {}
    assert defer.status()["state"] == "none"


def test_the_verdict_persists_and_a_fresh_process_races_nothing(env):
    table, raced, _ = env
    w = _Wq(3072, 3072)
    _render(w)
    defer.render_end()
    _wait_state("done")
    assert table == {
        "T4|ck|native|auto|vs-eager": {"3072x3072": {str(m): t for m, t in _TILES.items()}}
    }
    # a fresh process
    cut._NATIVE_PLAN.clear()
    defer._reset_for_tests()
    del raced[:]
    _render(_Wq(3072, 3072))
    assert raced == [] and cut._NATIVE_PLAN[(0, 3072, 3072)] == _TILES  # served from render 1
    assert defer.status()["state"] == "none"  # nothing queued
    defer.render_end()


def test_a_load_that_is_not_armed_races_inline_as_before(env, monkeypatch):
    table, raced, _ = env
    cut.native_prepare_or_defer(_Wq(3072, 3072), torch.float16, False)  # video / no image load arm
    assert len(raced) == _P and cut._NATIVE_PLAN[(0, 3072, 3072)] == _TILES
    monkeypatch.setenv(defer.DEFER_ENV, "0")
    with defer.allow():
        cut.native_prepare_or_defer(_Wq(9216, 3072), torch.float16, False)
    assert len(raced) == 2 * _P and defer.status()["state"] == "none"


def test_unload_drops_the_queued_race_and_a_later_load_queues_it_again(env):
    table, raced, _ = env
    _render(_Wq(3072, 3072))
    g8.cancel_deferred_race()
    assert not cut._NATIVE_DEFERRED and (0, 3072, 3072) not in cut._NATIVE_PLAN
    defer.render_end()
    time.sleep(0.3)
    assert raced == []
    w = _Wq(3072, 3072)
    _render(w)
    assert defer.status()["state"] == "pending"
    defer.render_end()
    _wait_state("done")
    assert len(raced) == _P


def test_a_freed_weight_races_nothing(env):
    table, raced, _ = env
    w = _Wq(3072, 3072)
    _render(w)
    del w
    defer.render_end()
    _wait_state("done")
    assert raced == [] and not cut._NATIVE_DEFERRED and (0, 3072, 3072) not in cut._NATIVE_PLAN


def test_a_capture_recording_on_the_card_holds_the_unit_off(env, monkeypatch):
    table, raced, _ = env
    from core.inference import diffusion_cuda_graph as cg

    held = [True]

    @contextlib.contextmanager
    def hold(index):
        yield not held[0]

    monkeypatch.setattr(cg, "hold_device_off_capture", hold)
    w = _Wq(3072, 3072)
    _render(w)
    defer.render_end()
    time.sleep(0.3)
    # retried every _RETRY_S, never run while the card records
    assert (
        raced == []
        and (0, 3072, 3072) in cut._NATIVE_DEFERRED
        and defer.status()["pending_units"] == 1
    )
    held[0] = False
    _wait_state("done")
    assert len(raced) == _P


def test_the_layer_forward_calls_the_request_path_hook():
    import inspect

    from core.inference import diffusion_native_quant as nq

    src = inspect.getsource(nq)
    assert "_cut.native_prepare_or_defer(self.weight_q" in src
    assert "_cut.native_prepare(self.weight_q" not in src


def test_host_offloaded_cpu_int8_weight_stages_temporarily_during_idle_race(env, monkeypatch):
    """Streamed sm75 weights sit on CPU between renders: idle defer stages one weight onto the card,
    populates _NATIVE_PLAN before render 2 (no inline stall), and respects the kill switch & VRAM guard."""
    table, raced, _ = env
    monkeypatch.delenv(cut.NATIVE_DEFER_STAGE_ENV, raising = False)

    # Real CPU int8 weight (simulates group offload returning weight_q to CPU after render 1).
    cpu_w = torch.zeros((64, 64), dtype = torch.int8, device = "cpu")
    staged_calls = []

    def fake_stage(card, wq):
        staged_calls.append((card, tuple(wq.shape), wq.device.type))
        return _Wq(*wq.shape)

    monkeypatch.setattr(cut, "_native_stage_weight", fake_stage)
    # Queue as if render 1 saw weight_q on cuda:0, then offloaded it back to CPU before idle.
    key = (0, 64, 64)
    cut._NATIVE_DEFERRED[key] = 0
    import weakref
    from functools import partial

    defer.schedule(
        0,
        [partial(cut._native_defer_unit, key, weakref.ref(cpu_w), torch.float16)],
        None,
        before = cut._native_defer_before,
        after = cut._native_defer_after,
        owner = 0,
        drain = False,
        promote_after = cut._NATIVE_TRICKLE_AFTER,
    )
    defer.render_end()
    _wait_state("done")
    assert staged_calls == [(0, (64, 64), "cpu")]
    assert len(raced) == _P
    assert cut._NATIVE_PLAN[key] == _TILES
    assert key not in cut._NATIVE_INLINE
    assert cpu_w.device.type == "cpu"

    # Kill switch restores the pre-fix _NATIVE_INLINE fallback cleanly.
    cut._NATIVE_PLAN.clear()
    cut._NATIVE_RACES.clear()
    raced.clear()
    staged_calls.clear()
    monkeypatch.setenv(cut.NATIVE_DEFER_STAGE_ENV, "0")
    cut._NATIVE_DEFERRED[key] = 0
    defer.schedule(
        0,
        [partial(cut._native_defer_unit, key, weakref.ref(cpu_w), torch.float16)],
        None,
        before = cut._native_defer_before,
        after = cut._native_defer_after,
        owner = 0,
        drain = False,
        promote_after = cut._NATIVE_TRICKLE_AFTER,
    )
    defer.render_end()
    _wait_state("done")
    assert staged_calls == []
    assert raced == []
    assert key in cut._NATIVE_INLINE


def test_native_stage_fits_checks_free_vram_headroom(monkeypatch):
    w = torch.zeros((4096, 4096), dtype = torch.int8)  # 16 MiB
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda card = 0: (512 << 20, 16 << 30))
    import sys
    import types

    fake_hw = types.SimpleNamespace(trusted_mem_get_info = lambda dev: (512 << 20, 16 << 30))
    monkeypatch.setitem(sys.modules, "utils.hardware", fake_hw)
    assert cut._native_stage_fits(0, w) is True
    fake_hw.trusted_mem_get_info = lambda dev: (100 << 20, 16 << 30)
    assert cut._native_stage_fits(0, w) is False
