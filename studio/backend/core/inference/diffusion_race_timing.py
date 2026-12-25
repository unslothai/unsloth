# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Timing for kernel races whose winner is stored on disk.

A card that idled a few seconds starts at low clocks, and its memory clock comes back last: on an RTX 5090 only after
0.26 to 0.33 s of work. A race timed before that can name the slower kernel, and storing that verdict keeps the slower
kernel at every later start. Qwen-Image-2.1 attention at 4096 tokens there: 5.35 ms INT8 against 4.23 ms torch,
normally 0.76 against 1.62; 46 of 81 logged races.

On a Radeon 8060S with Windows no race ever got steady: 0 of 3 later starts of Qwen-Image-2.1 found a stored result,
and each spent about 2 s on the race again. ``noisy_win`` settles those from many races, for ``NOISY_KEEP_S`` only."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Optional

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
# races at working clocks a decision needs when no single one is steady, and how long that decision is kept
NOISY_TRIES = 3
NOISY_KEEP_S = 7 * 86400.0
# arms shorter than this are timed several calls at a time
MIN_SAMPLE_MS = 0.5
MAX_REPS = 8

# card -> (seconds of work since its last long break, perf_counter at the end of that work)
_WORK: dict = {}


class Times(dict):
    """Best ms per arm. ``steady``: the card had worked for the asked time, did not idle since, and both halves agree;
    ``awake_s``: unbroken work up to the last sample; ``slept``: the card idled during the race; ``settled``: may be
    stored; ``tries``: every race at working clocks, when none was steady on a card that kept working."""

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
    """Best CUDA-event ms per callable over ``rounds`` rounds in alternating order (A B, B A, ...), once the card has
    worked for ``burst_s`` without a break. ``stream``: the arms' stream (default: the current one). ``check`` runs
    before every sample and may raise to give up the race."""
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
    """Repeat ``measure(first)`` (flat ``{arm: ms}``) until its verdict may be stored, keeping each arm's best.

    One steady race is enough when the new kernel wins everywhere (``wins``): low clocks slow it down more. A loss
    counts once the card has worked for ``AWAKE_S``. A result that is still implausible or unsteady after ``DOUBT_S``
    of work, or ``LIMIT_S`` of wall clock, is not settled: it decides for this process only, unless its ``tries``
    agree (``noisy_win``). ``clash``: the tries so far already contradict each other, so more of them are a waste."""
    best, begin = Times(), time.perf_counter()
    limit = begin + LIMIT_S
    tries: list = []
    worked = _WORK.get(_card(), (0.0, 0.0))[0]
    while True:
        # one race of a slow kernel can use up DOUBT_S while the clocks still rise: it gets a second try
        again = bool(best)
        got = measure(not again)
        best = Times({name: min(ms, best.get(name, ms)) for name, ms in got.items()})
        awake = getattr(got, "awake_s", math.inf)
        if getattr(got, "slept", False) or awake < worked:
            tries = []
        elif worked >= AWAKE_S:  # the clocks were up before this race began
            tries.append(dict(got))
        worked = awake
        best.settled = (
            getattr(got, "steady", True) and plausible(best) and (wins(best) or awake >= AWAKE_S)
        )
        now = time.perf_counter()
        # a race right after another one starts with ``DOUBT_S`` of work behind it: it still gets its own tries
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
    """Whether arm ``new`` replaces ``old`` on a card whose times never get steady; None: unclear, time it again at the
    next start. True only if it won every race; a loss in every race, or a tie within ``STEADY``, keeps ``old``."""
    if len(tries) < NOISY_TRIES:
        return None
    won = [ms[new] < margin * ms[old] for ms in tries]
    if all(won):
        return True
    a, b = (min(ms[arm] for ms in tries) for arm in (new, old))
    return False if not any(won) or max(a, b) <= STEADY * min(a, b) else None


def contradict(tries: tuple, new: Any, old: Any, margin: float) -> bool:
    """The races so far name different winners and are no tie."""
    return bool(tries) and noisy_win(tries * NOISY_TRIES, new, old, margin) is None


def keep_until() -> float:
    """When a decision from noisy times ends: a wrong one must not slow down every later start."""
    return time.time() + NOISY_KEEP_S


def expired(until: Any) -> bool:
    """``until`` of a stored decision (None: from a steady race, no end) has passed, or cannot be right."""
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
