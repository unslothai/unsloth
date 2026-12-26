# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import math
import time
from typing import Any, Callable, Optional

# seconds of work, without a break over GAP_S, after which every clock is up
AWAKE_S = 0.4
GAP_S = 0.5
BURST_S = 0.08
DOUBT_S = 1.0
# Wall-clock cap on a race, after which it is not stored; host stalls over GAP_S restart the work count.
LIMIT_S = 3.0
ROUNDS = 4
STEADY = 1.15
NOISY_TRIES = 3
NOISY_KEEP_S = 7 * 86400.0
MIN_SAMPLE_MS = 0.5
MAX_REPS = 8

# card -> (seconds of unbroken work, perf_counter at its end)
_WORK: dict = {}


class Times(dict):
    """``settled``: may be stored; ``slept``: the card idled during the race."""

    steady = True
    settled = True
    slept = False
    awake_s = math.inf
    tries: tuple = ()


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
    from . import card_room_ahead

    card_room_ahead.settle()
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
        # a first call may compile, and a stalled host leaves the card idle: neither is work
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
    waited, dozed, slept = awake() >= burst_s, slept, False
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
    out.slept = slept or dozed
    return out


def settle(
    measure: Callable[[bool], dict],
    wins: Callable[[dict], bool],
    plausible: Callable[[dict], bool] = lambda ms: True,
    clash: Callable[[tuple], bool] = lambda tries: False,
) -> Times:
    """A win needs one steady race (low clocks slow the new kernel more); a loss needs ``AWAKE_S`` of work."""
    best, begin = Times(), time.perf_counter()
    limit = begin + LIMIT_S
    tries: list = []
    worked = _WORK.get(_card(), (0.0, 0.0))[0]
    while True:
        again = bool(best)
        got = measure(not again)
        best = Times({name: min(ms, best.get(name, ms)) for name, ms in got.items()})
        awake = getattr(got, "awake_s", math.inf)
        if getattr(got, "slept", False) or awake < worked:
            tries = []
        elif worked >= AWAKE_S:
            tries.append(dict(got))
        worked = awake
        best.settled = (
            getattr(got, "steady", True) and plausible(best) and (wins(best) or awake >= AWAKE_S)
        )
        now = time.perf_counter()
        enough = (
            len(tries) >= NOISY_TRIES
            or not plausible(best)
            or now - begin >= DOUBT_S
            or clash(tuple(tries))
        )
        if best.settled or (again and awake >= DOUBT_S and enough) or now >= limit:
            if not best.settled and awake >= DOUBT_S and plausible(best):
                best.tries = tuple(tries)
            return best


def noisy_win(tries: tuple, new: Any, old: Any, margin: float) -> Optional[bool]:
    """None: unclear, time it again at the next start."""
    if len(tries) < NOISY_TRIES:
        return None
    won = [ms[new] < margin * ms[old] for ms in tries]
    if all(won):
        return True
    a, b = (min(ms[arm] for ms in tries) for arm in (new, old))
    return False if not any(won) or max(a, b) <= STEADY * min(a, b) else None


def contradict(tries: tuple, new: Any, old: Any, margin: float) -> bool:
    return bool(tries) and noisy_win(tries * NOISY_TRIES, new, old, margin) is None


def keep_until() -> float:
    return time.time() + NOISY_KEEP_S


def expired(until: Any) -> bool:
    if until is None:
        return False
    if isinstance(until, bool) or not isinstance(until, (int, float)):
        return True
    return not 0.0 < until - time.time() <= NOISY_KEEP_S


__all__: list[Any] = [
    "Times",
    "contradict",
    "expired",
    "keep_until",
    "noisy_win",
    "settle",
    "time_arms",
]
