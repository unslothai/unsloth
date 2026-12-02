# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The sustained whole-step check hands the card to a request within ~2 short units (CPU, modelled card).

``time_round_us`` runs on a modelled CUDA stream (``_Card``): each launch queues device work on a fake clock, events
complete when the stream reaches them, and ``time.perf_counter`` reads the same clock. Before this change the check
submitted its whole 1 s settle + 1 s measure per arm with no point to stop, so a request waited up to ~2 s per arm."""

from __future__ import annotations

import threading
import time

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer

torch = pytest.importorskip("torch")


class _Card:
    """One CUDA stream on a fake clock: ``now`` is host time, ``tail`` when the queued device work ends."""

    def __init__(self, launch_s: float = 1e-5):
        self.now = 0.0
        self.tail = 0.0
        self.launch_s = launch_s  # host cost of one launch

    def run(self, device_s: float) -> None:
        self.now += self.launch_s
        self.tail = max(self.tail, self.now) + device_s

    def wait(self, t: float) -> None:
        self.now = max(self.now, t)

    def patch(self, mp) -> None:
        card = self

        class Event:
            def __init__(self, enable_timing = False):
                self.t = None

            def record(self, stream = None):
                card.now += card.launch_s
                self.t = max(card.tail, card.now)

            def query(self):
                return self.t is not None and card.now >= self.t

            def synchronize(self):
                card.wait(self.t)

            def elapsed_time(self, other):
                return (other.t - self.t) * 1000.0

        def sleep(s):
            card.now += s

        mp.setattr(torch.cuda, "Event", Event)
        mp.setattr(torch.cuda, "synchronize", lambda *a, **k: card.wait(card.tail))
        mp.setattr(time, "perf_counter", lambda: card.now)
        mp.setattr(time, "sleep", sleep)
        mp.setattr(cut, "_clock_power", lambda index: (1500.0, 280.0))


def _round(card: _Card, part_s: list):
    """One step round of launches taking ``part_s`` device seconds each."""
    parts = [(lambda d = d: card.run(d)) for d in part_s]

    def run():
        for p in parts:
            p()

    run.parts = parts
    return run


# an H3-Image-like round: 24 large-row GEMMs, 3 to 8 ms each (~130 ms a round)
_PARTS = [0.003, 0.005, 0.008, 0.006] * 6


@pytest.mark.parametrize("arrive_s", [0.0004, 0.31, 0.97, 1.02, 1.5, 1.93])
def test_a_request_mid_check_gets_the_card_within_100_ms(monkeypatch, arrive_s):
    card = _Card()
    card.patch(monkeypatch)
    with pytest.raises(cut.StepYield):
        cut.time_round_us(_round(card, _PARTS), 0, stop = lambda: card.now >= arrive_s)
    # the card is idle (nothing of the check left queued) and the host is back
    assert card.tail <= card.now
    wait = card.now - arrive_s
    assert 0.0 <= wait < 0.1, wait


def test_an_uninterrupted_round_times_the_same_and_the_verdict_holds(monkeypatch):
    """Same device timings, no request: the per-round time is the round's device time (no gap between units is
    timed), the window is still ~``measure_s``, and the verdict over the pairs is the one the timings give."""
    pairs = []
    for c_parts, t_parts in (
        ([x * 1.03 for x in _PARTS], _PARTS),
        ([x * 1.02 for x in _PARTS], _PARTS),
        ([x * 1.04 for x in _PARTS], _PARTS),
    ):
        got = []
        for parts in (c_parts, t_parts):
            card = _Card()
            with monkeypatch.context() as mp:
                card.patch(mp)
                t0 = card.now
                out = cut.time_round_us(_round(card, parts), 0, stop = lambda: False)
                total = card.now - t0
            assert out["us"] == pytest.approx(sum(parts) * 1e6, rel = 1e-4)
            assert out["mhz"] == 1500 and out["w"] == 280.0
            # 1 s settle + ~1 s measured, as before
            assert 1.9 < total < 2.3, total
            got.append(out["us"])
        pairs.append(tuple(got))
    v = cut.step_verdict(pairs)
    assert v == {"keep": False, "ratio": 1.03}


def test_a_request_through_the_real_queue_waits_one_unit_not_the_arm(monkeypatch):
    """Real ``schedule`` / worker / ``render_begin``: a unit timing a round (wall clock, CPU stand-in for the card)
    yields to a render that arrives mid measurement; the render waits ~one unit, and the unit is retried later."""
    monkeypatch.setattr(defer, "_JOBS", {})
    monkeypatch.setattr(defer, "_STATUS", dict(defer._STATUS))
    monkeypatch.setattr(defer, "_STATE", dict(defer._STATE, thread = None))
    monkeypatch.setattr(defer, "idle_seconds", lambda: 0.0)
    monkeypatch.setattr(defer, "_RETRY_S", 60.0)

    class Event:
        def __init__(self, enable_timing = False):
            self.t = None

        def record(self, stream = None):
            self.t = time.perf_counter()

        def query(self):
            return True

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return (other.t - self.t) * 1000.0

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(cut, "_clock_power", lambda index: (None, None))
    started, results = threading.Event(), []

    def part():
        started.set()
        time.sleep(0.005)  # a 5 ms launch, run synchronously on the host

    def unit():
        run = lambda: [p() for p in run.parts]  # noqa: E731
        run.parts = [part] * 24
        try:
            results.append(cut.time_round_us(run, 0, stop = defer.should_yield))
        except cut.StepYield:
            results.append("yielded")
            return False
        return 0

    defer.schedule(0, [unit], None, before = lambda: 0, after = lambda: 0, owner = 1, drain = False)
    defer.render_end()  # an earlier render ended: the idle spell starts now
    assert started.wait(5.0)
    time.sleep(0.3)  # mid settle
    t0 = time.perf_counter()
    defer.render_begin()
    waited = time.perf_counter() - t0
    try:
        assert results == ["yielded"], results
        assert waited < 0.1, waited
        assert (
            defer.status()["pending_units"] == 1
        )  # the dropped unit runs again in a later idle spell
    finally:
        defer.cancel(timeout = 5.0)
        defer.render_end()
        defer.cancel(timeout = 5.0)
