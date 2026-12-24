# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Timing for kernel races whose winner is stored on disk.

A card that idled a few seconds starts at low clocks, and its memory clock comes back last: on an RTX 5090 only after
0.26 to 0.33 s of work. A race timed before that can name the slower kernel, and storing that verdict keeps the slower
kernel at every later start. Qwen-Image-2.1 attention at 4096 tokens there: 5.35 ms INT8 against 4.23 ms torch,
normally 0.76 against 1.62; 46 of 81 logged races."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

# the card's own work, without a longer break than GAP_S, after which every clock is up; a loss timed earlier does not count
AWAKE_S = 0.4
GAP_S = 0.5
# work before the first timed call of a race that ``settle`` may repeat
BURST_S = 0.08
# a race that is still unsteady or implausible after this much work, and a second try, is not stored
DOUBT_S = 1.0
# wall clock after which a race stops waiting and is not stored: a host that stalls longer than GAP_S between samples
# restarts the count of unbroken work each time
LIMIT_S = 3.0
ROUNDS = 4
# both halves of a race agree within this factor
STEADY = 1.15
# arms shorter than this are timed several calls at a time
MIN_SAMPLE_MS = 0.5
MAX_REPS = 8

# card -> (seconds of work since its last long break, perf_counter at the end of that work)
_WORK: dict = {}


class Times(dict):
    """Best ms per arm. ``steady``: the card had worked for the asked time, did not idle since, and both halves agree;
    ``awake_s``: unbroken work up to the last sample; ``settled``: may be stored."""

    steady = True
    settled = True
    awake_s = math.inf


def _agree(a: dict, b: dict) -> bool:
    return all(max(a[name], b[name]) <= STEADY * min(a[name], b[name]) for name in a)


def _card() -> int:
    import torch
    try:
        return int(torch.cuda.current_device())
    except Exception:  # noqa: BLE001 -- no card (tests)
        return -1


def time_arms(
    fns: dict,
    burst_s: float = AWAKE_S,
    rounds: int = ROUNDS,
    stream: Any = None,
    check: Callable[[], None] = lambda: None,
) -> Times:
    """Best CUDA-event ms per callable over ``rounds`` rounds in alternating order (A B, B A, ...), once the card has
    worked for ``burst_s`` without a break. ``stream``: the arms' stream (default: the current one). ``check`` runs
    before every sample and may raise to give up the race."""
    import torch

    card = _card()
    best: dict = {}
    slept = False

    def awake() -> float:
        return _WORK[card][0]

    def once(name: str, calls: int) -> float:
        nonlocal slept
        check()
        begin = time.perf_counter()
        a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        a.record(stream) if stream is not None else a.record()
        for _ in range(calls):
            fns[name]()
        b.record(stream) if stream is not None else b.record()
        b.synchronize()
        end = time.perf_counter()
        ms = a.elapsed_time(b) / calls
        # a first call may compile on the host, and a stalled host leaves the card idle: neither is work
        best[name], worked = min(ms, best.get(name, ms)), 0.0
        if passes:
            worked = min(end - begin, 2.0 * calls * best[name] / 1000.0)
        before, last = _WORK.get(card, (0.0, begin))
        if not 0.0 <= begin - last <= GAP_S or end - begin - worked > GAP_S:
            before, slept = 0.0, True
        _WORK[card] = (before + worked, end)
        return ms

    passes, limit = 0, time.perf_counter() + LIMIT_S
    while passes < 2 or (awake() < burst_s and time.perf_counter() < limit):
        now = {name: once(name, 1) for name in fns}
        passes += 1
    waited, slept = awake() >= burst_s, False
    calls = {
        name: max(1, min(MAX_REPS, math.ceil(MIN_SAMPLE_MS / max(ms, 1e-6))))
        for name, ms in now.items()
    }
    halves: list = [{}, {}]
    names = list(fns)
    for r in range(rounds):
        half = halves[2 * r // rounds]
        for name in names if r % 2 == 0 else names[::-1]:
            half[name] = min(half.get(name, math.inf), once(name, calls[name]))
    out = Times({name: min(halves[0][name], halves[1][name]) for name in names})
    out.steady, out.awake_s = waited and not slept and _agree(*halves), awake()
    return out


def settle(
    measure: Callable[[bool], dict],
    wins: Callable[[dict], bool],
    plausible: Callable[[dict], bool] = lambda ms: True,
) -> Times:
    """Repeat ``measure(first)`` (flat ``{arm: ms}``) until its verdict may be stored, keeping each arm's best.

    One steady race is enough when the new kernel wins everywhere (``wins``): low clocks slow it down more. A loss
    counts once the card has worked for ``AWAKE_S``. A result that is still implausible or unsteady after ``DOUBT_S``
    of work, or ``LIMIT_S`` of wall clock, is not settled: it decides for this process only."""
    best, limit = Times(), time.perf_counter() + LIMIT_S
    while True:
        # one race of a slow kernel can use up DOUBT_S while the clocks still rise: it gets a second try
        again = bool(best)
        got = measure(not again)
        best = Times({name: min(ms, best.get(name, ms)) for name, ms in got.items()})
        awake = getattr(got, "awake_s", math.inf)
        best.settled = (
            getattr(got, "steady", True) and plausible(best) and (wins(best) or awake >= AWAKE_S)
        )
        if best.settled or (again and awake >= DOUBT_S) or time.perf_counter() >= limit:
            return best


__all__: list[Any] = ["Times", "settle", "time_arms"]
