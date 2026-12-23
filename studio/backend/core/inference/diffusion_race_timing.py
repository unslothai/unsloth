# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Timing for kernel races whose winner is stored on disk.

A card that idled runs its first milliseconds at idle clocks, and another thread may be using it. A race timed then can
name the slower kernel, and storing that verdict keeps the slower kernel at every later start. RTX 5090, Qwen-Image-2.1
attention at 4096 tokens: 5.35 ms INT8 against 4.23 ms torch, normally 0.76 against 1.62; 46 of 81 logged races."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

# real work before the first timed call: at least this long, then until a pass is no longer faster than the one before
BURST_S = 0.08
BURST_MAX_S = 0.2
ROUNDS = 4
# both halves of a race, and two races of one arm, agree within this factor
STEADY = 1.15
# arms shorter than this are timed several calls at a time
MIN_SAMPLE_MS = 0.5
MAX_REPS = 8
TRIES = 3
# no further try starts once the tries after the first would take longer than this
RETRY_S = 0.3
# a race that kept the card busy this long raised its clocks by itself: a loss needs no second one
SUSTAINED_MS = 300.0


class Times(dict):
    """Best ms per arm. ``steady``: both halves agree; ``busy_ms``: timed GPU work; ``settled``: may be stored."""

    steady = True
    settled = True
    busy_ms = 0.0


def _agree(a: dict, b: dict) -> bool:
    return all(max(a[name], b[name]) <= STEADY * min(a[name], b[name]) for name in a)


def time_arms(
    fns: dict,
    burst: bool = True,
    rounds: int = ROUNDS,
    stream: Any = None,
    check: Callable[[], None] = lambda: None,
) -> Times:
    """Best CUDA-event ms per callable over ``rounds`` rounds in alternating order (A B, B A, ...), after a burst of
    the same work. ``burst`` False: the caller has just timed other arms on this card. ``stream``: the arms' stream
    (default: the current one). ``check`` runs before every sample and may raise to give up the race."""
    import torch

    busy = [0.0]

    def once(fn: Callable, calls: int) -> float:
        check()
        a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        a.record(stream) if stream is not None else a.record()
        for _ in range(calls):
            fn()
        b.record(stream) if stream is not None else b.record()
        b.synchronize()
        ms = a.elapsed_time(b)
        busy[0] += ms
        return ms / calls

    start, last, passes = time.perf_counter(), None, 0
    while True:
        now = {name: once(fn, 1) for name, fn in fns.items()}
        passes += 1
        spent = time.perf_counter() - start
        level = last is not None and all(now[name] >= 0.9 * last[name] for name in now)
        if passes >= 2 and (not burst or spent >= BURST_MAX_S or (spent >= BURST_S and level)):
            break
        last = now
    calls = {
        name: max(1, min(MAX_REPS, math.ceil(MIN_SAMPLE_MS / max(ms, 1e-6))))
        for name, ms in now.items()
    }
    halves: list = [{}, {}]
    names = list(fns)
    for r in range(rounds):
        half = halves[2 * r // rounds]
        for name in names if r % 2 == 0 else names[::-1]:
            half[name] = min(half.get(name, math.inf), once(fns[name], calls[name]))
    out = Times({name: min(halves[0][name], halves[1][name]) for name in names})
    out.steady, out.busy_ms = _agree(*halves), busy[0]
    return out


def settle(
    measure: Callable[[bool], dict],
    wins: Callable[[dict], bool],
    plausible: Callable[[dict], bool] = lambda ms: True,
) -> Times:
    """Repeat ``measure(first)`` (flat ``{arm: ms}``) until its verdict may be stored, keeping each arm's best.

    One steady race is enough when the new kernel wins everywhere (``wins``). A loss counts once a second race agrees
    with it, or the race alone kept the card busy for ``SUSTAINED_MS``. An implausible or unsteady result is never
    settled: it decides for this process only."""
    best = Times()
    spent = 0.0
    for attempt in range(TRIES):
        start = time.perf_counter()
        got = measure(attempt == 0)
        took = time.perf_counter() - start
        again = attempt > 0 and _agree(got, best)
        best = Times({name: min(ms, best.get(name, ms)) for name, ms in got.items()})
        steady = getattr(got, "steady", True)
        sure = again or getattr(got, "busy_ms", 0.0) >= SUSTAINED_MS
        best.settled = steady and plausible(best) and (wins(best) or sure)
        if best.settled:
            break
        spent += took if attempt else 0.0
        if spent + took > RETRY_S:
            break
    return best


__all__: list[Any] = ["Times", "settle", "time_arms"]
