# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A stored kernel race survives a card at idle clocks: simulated card with a clock that rises under load. CPU only."""

from __future__ import annotations

import contextlib
import random

import pytest
import torch

from core.inference import diffusion_int8_attention as I
from core.inference import diffusion_int8_attention_dispatch as D
from core.inference import diffusion_probe_cache as pc

KEY = ("cuda:0", torch.bfloat16, 32, 128)
NAME = "dispatch:_native_cudnn:strided"
# (torch, INT8) ms at 4096 and 1024 tokens on the RTX 5090 at its working clocks
NORMAL = {4096: (1.6217, 0.7575), 1024: (0.1723, 0.1407)}
# every wrong race that PC logged for Qwen-Image-2.1, same order: INT8 lost at 4096 tokens
WRONG = [
    (2.0264, 2.5864, 0.1681, 0.1363),
    (2.0713, 2.5671, 0.2233, 0.2012),
    (2.1069, 2.3974, 0.2244, 0.1964),
    (2.1598, 2.6493, 0.2061, 0.2012),
    (2.1846, 2.5905, 0.2096, 0.1756),
    (2.2609, 2.6980, 0.3181, 0.2304),
    (2.4263, 3.0757, 0.2356, 0.2048),
    (2.4867, 2.7672, 0.2204, 0.1934),
    (4.1247, 4.6388, 0.2165, 0.1848),
    (4.1738, 5.4229, 0.1683, 0.1343),
    (4.2284, 5.3534, 0.1853, 0.1408),
    (4.3034, 5.5469, 0.2544, 0.3033),
    (4.3447, 5.3761, 0.3005, 0.2028),
    (4.6376, 5.5008, 0.2727, 0.2377),
]
# races other cards really lost (24 heads) or won only at the large size
REAL = [
    (2.3312, 2.2990, 0.2548, 0.6211),
    (2.6386, 2.9523, 0.3712, 1.2502),
    (2.6748, 3.0679, 0.3764, 1.4010),
    (1.6630, 1.6671, 0.2284, 0.2888),
    (3.6524, 3.2409, 0.3794, 0.5997),
    (0.8543, 0.6053, 0.1097, 0.1256),
]


def _ms(row):
    a, b, c, d = row
    return {4096: {"incumbent": a, "int8": b}, 1024: {"incumbent": c, "int8": d}}


class Card:
    """A GPU in simulated time: kernels cost ``cost(name, tokens, now)`` ms, the race's own CUDA events time them."""

    def __init__(self, monkeypatch, cost):
        self.now, self.cost, self.calls = 0.0, cost, 0
        card = self

        class Event:
            def __init__(self, enable_timing = False):
                self.at = 0.0

            def record(self, stream = None):
                self.at = card.now

            def synchronize(self):
                pass

            def elapsed_time(self, other):
                return other.at - self.at

        def probe_inputs(
            device,
            dtype,
            tokens,
            heads,
            head_dim,
            seed = 0,
            **kw,
        ):
            return tuple(torch.zeros(1, tokens) for _ in "qkv")

        monkeypatch.setattr(torch.cuda, "Event", Event)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
        monkeypatch.setattr(torch.cuda, "device", lambda index: contextlib.nullcontext())
        monkeypatch.setattr("time.perf_counter", lambda: card.now / 1000.0)
        monkeypatch.setattr(I, "probe_inputs", probe_inputs)
        monkeypatch.setattr(I, "int8_attention", lambda q, k, v: card.run("int8", q))
        monkeypatch.setattr(I, "implementation", lambda index, hd: "cuda")

    def run(self, name, q):
        tokens = q.shape[1]
        if tokens > 1000:  # smaller: the accuracy probe
            self.calls += 1
            self.now += self.cost(name, tokens, self.now)
        return q

    def race(self):
        """The timed half of ``_check``."""
        return I._check(
            "cuda:0",
            torch.bfloat16,
            32,
            128,
            lambda q, k, v: self.run("incumbent", q),
            True,
            "cuda",
        )


@pytest.fixture(autouse = True)
def exact(monkeypatch):
    """The accuracy half of ``_check`` passes without a card; only the race runs."""
    good = {"cos": 1.0, "rel_l1": 0.0, "finite": True}
    monkeypatch.setattr(I, "_device_index", lambda d: 0)
    monkeypatch.setattr(I, "accuracy", lambda *a, **k: dict(good))
    monkeypatch.setattr(I, "reference_attention", lambda *a, **k: torch.zeros(1))
    monkeypatch.setattr(I, "_long_check", lambda *a, **k: None)
    monkeypatch.setattr(I, "_LONG_CHECKS", {})
    monkeypatch.setattr(I, "_VERIFIED", set())


def _waking(
    row,
    wake_ms,
    noise = 0.0,
    seed = 0,
):
    """The logged slow times until ``wake_ms`` of work, then the normal ones; ``noise`` is added to every call."""
    slow, rng = {4096: row[:2], 1024: row[2:]}, random.Random(seed)

    def cost(name, tokens, now):
        ms = (slow if now < wake_ms else NORMAL)[tokens][name == "int8"]
        return ms * (1.0 + abs(rng.gauss(0.0, noise)))

    return cost


def _fixed(row):
    return lambda name, tokens, now: row[(0 if tokens == 4096 else 2) + (name == "int8")]


def _stored(found):
    return I._storable(dict(found, timed = True))


@pytest.mark.parametrize("row", WRONG)
@pytest.mark.parametrize("wake_ms", [30, 100, 200, 330, 600])
def test_a_race_that_starts_at_idle_clocks_still_picks_int8(monkeypatch, row, wake_ms):
    card = Card(monkeypatch, _waking(row, wake_ms, noise = 0.03, seed = wake_ms))
    found = card.race()
    assert found["ok"] and found["min_tokens"] == 0, found
    assert _stored(found)


@pytest.mark.parametrize("row", WRONG)
def test_a_card_that_stays_slow_is_never_stored(monkeypatch, row):
    """The logged times for the whole race: this start keeps the old kernel, the next start times again."""
    found = Card(monkeypatch, _fixed(row)).race()
    assert found["ok"] and found["min_tokens"] is None
    assert not _stored(found)


@pytest.mark.parametrize("row", REAL)
def test_a_real_result_is_stored(monkeypatch, row):
    card = Card(monkeypatch, _fixed(row))
    found = card.race()
    wins = row[1] < I.RACE_MARGIN * row[0]
    assert (found["min_tokens"] is not None) == wins
    assert _stored(found)


@pytest.mark.parametrize("seed", range(40))
def test_noise_never_stores_a_wrong_pick(monkeypatch, seed):
    """Another load on the card: random slow spells of 5 to 80 ms that hit either kernel by a factor of 1.3 to 7."""
    rng = random.Random(seed)
    spells, at = [], 0.0
    while at < 2000.0:
        at += rng.uniform(5.0, 120.0)
        end = at + rng.uniform(5.0, 80.0)
        spells.append((at, end, rng.uniform(1.3, 7.0), rng.uniform(1.3, 7.0)))
        at = end

    def cost(name, tokens, now):
        ms = NORMAL[tokens][name == "int8"]
        for start, end, slow, slow8 in spells:
            if start <= now < end:
                ms *= slow8 if name == "int8" else slow
        return ms

    found = Card(monkeypatch, cost).race()
    assert found["min_tokens"] == 0 or not _stored(found)


@pytest.mark.parametrize(
    "cost, limit",
    [
        (_fixed((1.6217, 0.7575, 0.1723, 0.1407)), 150.0),
        (_fixed(REAL[1]), 500.0),
        (_waking(WRONG[10], 330), 500.0),
        (_fixed(WRONG[10]), 1300.0),
    ],
    ids = ["int8 wins", "int8 loses", "idle clocks", "disturbed"],
)
def test_the_race_stays_short(monkeypatch, cost, limit):
    card = Card(monkeypatch, cost)
    card.race()
    assert card.now < limit


def test_a_slow_card_is_timed_once(monkeypatch):
    """60 ms per call wakes the card by itself: a loss is believed without a second race."""
    card = Card(monkeypatch, _fixed((55.0, 60.0, 5.0, 6.0)))
    found = card.race()
    assert found["min_tokens"] is None and _stored(found)
    assert card.now < 1.35 * 7 * (55.0 + 60.0 + 5.0 + 6.0)


@pytest.fixture
def disk(monkeypatch):
    monkeypatch.setattr(pc, "fingerprint", lambda card: {"torch": "fake", "card": card})
    monkeypatch.delenv("UNSLOTH_DIFFUSION_PROBE_CACHE", raising = False)

    def new_process():
        monkeypatch.setattr(I, "_PERSISTED", [None])
        for module, name in ((I, "_VERDICTS"), (I, "_CUDA_FAILED"), (D, "_LONG_VERDICTS")):
            monkeypatch.setattr(module, name, {})

    monkeypatch.setattr(I, "_warm", lambda *a: None)
    new_process()
    return new_process


def test_a_wrong_stored_result_is_dropped_and_timed_again_once(monkeypatch, disk):
    card = Card(monkeypatch, _fixed((1.6217, 0.7575, 0.1723, 0.1407)))
    torch_attention = lambda q, k, v: card.run("incumbent", q)  # noqa: E731
    key = (0, "torch.bfloat16", 32, 128, NAME, True, "cuda")
    old = {"ok": True, "impl": "cuda", "cos": 1.0, "min_tokens": None, "ms": _ms(WRONG[10])}
    assert I.persisted().put(I.card_name(0), I._verdict_key(key), old)
    assert I.verdict(*KEY, torch_attention, NAME)["min_tokens"] == 0
    calls = card.calls
    assert calls
    disk()
    again = I.verdict(*KEY, torch_attention, NAME)
    assert again["persisted"] and again["min_tokens"] == 0 and card.calls == calls


@pytest.mark.parametrize("row", REAL)
def test_a_real_stored_result_is_kept(monkeypatch, disk, row):
    card = Card(monkeypatch, _fixed(row))
    key = (0, "torch.bfloat16", 32, 128, NAME, True, "cuda")
    old = {"ok": True, "impl": "cuda", "cos": 1.0, "min_tokens": None, "ms": _ms(row)}
    assert I.persisted().put(I.card_name(0), I._verdict_key(key), old)
    assert I.verdict(*KEY, None, NAME)["persisted"] and not card.calls


def test_a_long_race_is_stored_only_once_it_settles(monkeypatch, disk):
    """The extra races (2048, 8192, 16384 tokens) store a plain yes / no: an unsteady one stays in this process."""
    unsteady = lambda name, tokens, now: 5.0 + now / 10.0 + (name == "int8")  # noqa: E731

    card = Card(monkeypatch, unsteady)
    args = (*KEY, lambda q, k, v: card.run("incumbent", q), NAME, 16384)
    assert not D._race_wins(*args)
    disk()
    card.cost = lambda name, tokens, now: 5.0 if name == "int8" else 10.0
    assert D._race_wins(*args)
    calls = card.calls
    disk()
    assert D._race_wins(*args) and card.calls == calls


def test_a_loss_at_low_memory_clock_is_not_stored_before_the_card_is_awake(monkeypatch, disk):
    """The long races have no second size to compare with: only enough work tells a slow clock from a slow kernel."""
    card = Card(
        monkeypatch,
        lambda name, tokens, now: 3.0
        if now < 330 and name == "int8"
        else 2.0
        if name != "int8"
        else 1.0,
    )
    assert D._race_wins(*KEY, lambda q, k, v: card.run("incumbent", q), NAME, 16384)


def test_a_race_without_repeats_waits_for_every_clock(monkeypatch):
    """The VAE races store their first result."""
    from core.inference.diffusion_race_timing import time_arms

    card = Card(monkeypatch, _waking(WRONG[10], 330))
    x = torch.zeros(1, 4096)
    fns = {name: (lambda name = name: card.run(name, x)) for name in ("incumbent", "int8")}
    ms = time_arms(fns)
    assert ms.steady and ms["int8"] < 0.6 * ms["incumbent"]
    card.now += 200.0  # a short break: the clocks stay up
    before = card.now
    time_arms(fns)
    assert card.now - before < 40.0
    card.now += 5000.0  # idle again
    before = card.now
    time_arms(fns)
    assert card.now - before > 400.0


def test_a_race_can_be_given_up_between_two_calls(monkeypatch):
    from core.inference.diffusion_race_timing import time_arms

    card = Card(monkeypatch, _fixed(REAL[0]))

    def check():
        if card.calls >= 3:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        time_arms({"a": lambda: card.run("incumbent", torch.zeros(1, 4096))}, check = check)
    assert card.calls == 3


@pytest.mark.parametrize("stall_ms", [600.0, 2000.0])
@pytest.mark.parametrize("row", [NORMAL[4096] + NORMAL[1024], REAL[1]], ids = ["wins", "loses"])
def test_a_host_that_keeps_stalling_ends_the_race_unstored(monkeypatch, disk, row, stall_ms):
    """Every break restarts the count of unbroken work: only the wall clock ends the race."""
    from core.inference import diffusion_race_timing as T

    timed = _fixed(row)
    card = Card(monkeypatch, timed)
    event = torch.cuda.Event

    class Stalling(event):
        def record(self, stream = None):
            super().record(stream)
            assert card.now < 120_000.0, "the race never ends"

        def elapsed_time(self, other):
            ms = super().elapsed_time(other)
            card.now += stall_ms
            return ms

    monkeypatch.setattr(torch.cuda, "Event", Stalling)
    found = card.race()
    assert found["ok"] and (found["min_tokens"] is not None) == (row[1] < row[0])
    assert not _stored(found)
    # the limit, then at most the samples every race takes: 12 per size
    assert card.now < 1000.0 * T.LIMIT_S + 2 * 24 * (stall_ms + 10.0)

    begin = card.now
    fns = {name: (lambda name = name: card.run(name, torch.zeros(1, 4096))) for name in ("a", "int8")}
    assert not T.time_arms(fns).steady
    assert card.now - begin < 1000.0 * T.LIMIT_S + 14 * (stall_ms + 10.0)

    args = (*KEY, lambda q, k, v: card.run("incumbent", q), NAME, 16384)
    D._race_wins(*args)
    disk()
    calls = card.calls
    D._race_wins(*args)
    assert card.calls > calls


def test_a_very_slow_card_stores_its_loss_past_the_limit(monkeypatch):
    """0.9 s per call takes longer than the limit without any stall: still one race, still stored."""
    card = Card(monkeypatch, _fixed((900.0, 950.0, 60.0, 70.0)))
    found = card.race()
    assert found["min_tokens"] is None and _stored(found)


@pytest.mark.parametrize("load_ms", [0.0, 30.0])
def test_a_real_loss_is_timed_once_for_all_later_starts(monkeypatch, disk, load_ms):
    card = Card(monkeypatch, _fixed(REAL[1]))
    card.now = load_ms
    attention = lambda q, k, v: card.run("incumbent", q)  # noqa: E731
    assert I.verdict(*KEY, attention, NAME)["min_tokens"] is None
    assert not D._race_wins(*KEY, attention, NAME, 16384)
    calls = card.calls
    disk()
    assert I.verdict(*KEY, attention, NAME)["persisted"]
    assert not D._race_wins(*KEY, attention, NAME, 16384)
    assert card.calls == calls


@pytest.mark.parametrize("at", [1, 9, 40])
def test_out_of_memory_in_the_longer_race_is_raised_and_not_stored(monkeypatch, disk, at):
    def cost(name, tokens, now):
        if card.calls == at:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return REAL[1][(0 if tokens == 4096 else 2) + (name == "int8")]

    card = Card(monkeypatch, cost)
    attention = lambda q, k, v: card.run("incumbent", q)  # noqa: E731
    with pytest.raises(torch.OutOfMemoryError):
        I.verdict(*KEY, attention, NAME)
    assert I._RACE.path is None
    calls = card.calls
    assert not I.verdict(*KEY, attention, NAME).get("persisted") and card.calls > calls


def test_the_stores_follow_the_shared_timer():
    from core.inference import diffusion_vae_fold_race as fold
    from core.inference import diffusion_vae_winograd as wino
    for module in (I.PERSIST_SOURCES, fold._SOURCES, wino._SOURCES):
        assert "diffusion_race_timing.py" in module


@pytest.mark.parametrize("every_call", [False, True], ids = ["compile", "stalls"])
@pytest.mark.parametrize("host_ms", [300.0, 450.0, 600.0])
def test_host_time_inside_a_sample_does_not_count_as_work(monkeypatch, disk, host_ms, every_call):
    """A first call that compiles, or a stall in every fifth call: the card idles at low clocks meanwhile."""
    seen, busy = {}, [0.0]

    def cost(name, tokens, now):
        seen[name, tokens] = seen.get((name, tokens), 0) + 1
        first = seen[name, tokens] == 1
        host = host_ms if first or (every_call and card.calls % 5 == 0) else 0.0
        ms = (
            (3.0 if name == "int8" else 2.0)
            if busy[0] < 330.0
            else (1.0 if name == "int8" else 2.0)
        )
        busy[0] += ms
        return host + ms

    card = Card(monkeypatch, cost)
    attention = lambda q, k, v: card.run("incumbent", q)  # noqa: E731
    won = D._race_wins(*KEY, attention, NAME, 16384)
    calls = card.calls
    disk()
    again = D._race_wins(*KEY, attention, NAME, 16384)
    assert won or card.calls > calls, "a loss at low clocks was stored"
    if not every_call:
        assert won and again


@pytest.mark.parametrize(
    "sample, inside", [(n, True) for n in range(7)] + [(n, False) for n in range(1, 7)]
)
def test_a_card_that_idles_during_the_timed_rounds_gives_no_steady_race(
    monkeypatch, sample, inside
):
    """The VAE races store every steady result: a 5 s stall after the wait puts the clocks back down."""
    from core.inference import diffusion_race_timing as T

    monkeypatch.setattr(T, "_WORK", {})
    state = {"timed": False, "samples": 0}

    def cost(name, tokens, now):
        host = 0.0
        if T._WORK.get(-1, (0.0,))[0] >= T.AWAKE_S or state["timed"]:
            state["timed"] = True
            host = 5000.0 if inside and state["samples"] == sample else 0.0
            state["samples"] += 1
        return host + (30.0 if name == "int8" else 20.0)

    card = Card(monkeypatch, cost)
    x = torch.zeros(1, 4096)

    def check():
        if not inside and state["timed"] and state["samples"] == sample:
            card.now += 5000.0

    fns = {name: (lambda name = name: card.run(name, x)) for name in ("incumbent", "int8")}
    assert not T.time_arms(fns, check = check).steady
    assert card.now > 5000.0


@pytest.mark.parametrize("wins", [True, False])
def test_a_slow_kernel_whose_clocks_rise_during_the_race_is_stored_at_the_first_start(
    monkeypatch, disk, wins
):
    """8192 tokens on a Radeon 8060S: one race takes over 1 s, its halves disagree while the clocks rise."""

    def cost(name, tokens, now):
        ms = 80.0 if (name == "int8") == wins else 120.0
        return ms * (1.5 if now < 1200.0 else 1.0)

    card = Card(monkeypatch, cost)
    args = (*KEY, lambda q, k, v: card.run("incumbent", q), NAME, 8192)
    assert D._race_wins(*args) == wins
    calls = card.calls
    disk()
    assert D._race_wins(*args) == wins and card.calls == calls


# (torch, INT8) ms at 4096 and 1024 tokens that a Radeon 8060S with Windows logged for Qwen-Image-2.1, one row per
# start; none of these races was steady and none was stored
RADEON = [
    (17.9506, 9.0227, 0.7882, 0.8356),
    (16.1219, 9.1637, 0.8134, 0.7303),
    (16.4885, 9.1705, 0.7965, 0.7807),
    (17.3787, 9.2135, 0.8146, 0.8606),
    (16.3860, 9.2348, 0.8290, 0.7971),
    (18.4530, 9.2906, 0.8204, 0.8018),
    (17.2661, 9.1642, 0.7780, 0.8531),
]


def _wobbly(row, seed):
    """The logged times, every call up to 1.3 times as long."""
    rng, fixed = random.Random(seed), _fixed(row)
    return lambda name, tokens, now: fixed(name, tokens, now) * rng.uniform(1.0, 1.3)


def _never_steady(monkeypatch):
    from core.inference import diffusion_race_timing as T
    monkeypatch.setattr(T, "_agree", lambda a, b: False)
    return T


@pytest.mark.parametrize("row", RADEON)
@pytest.mark.parametrize("seed", range(3))
def test_a_card_that_never_gets_steady_races_once(monkeypatch, disk, row, seed):
    _never_steady(monkeypatch)
    card = Card(monkeypatch, _wobbly(row, seed))
    attention = lambda q, k, v: card.run("incumbent", q)  # noqa: E731
    first = I.verdict(*KEY, attention, NAME)
    # INT8 wins at 4096 tokens in every race; 1024 is a tie or a loss, which keeps torch's attention there
    assert first["ok"] and first["min_tokens"] in (0, 2560), first
    calls = card.calls
    disk()
    again = I.verdict(*KEY, attention, NAME)
    assert again.get("persisted") and card.calls == calls
    assert again["min_tokens"] == first["min_tokens"]
    assert "stored for a week" in I.race_note(again)


def test_a_longer_race_that_never_gets_steady_is_stored_too(monkeypatch, disk):
    _never_steady(monkeypatch)
    card = Card(monkeypatch, _wobbly(RADEON[0], 1))
    args = (*KEY, lambda q, k, v: card.run("incumbent", q), NAME, 2048)
    won = D._race_wins(*args)
    calls = card.calls
    disk()
    assert D._race_wins(*args) == won and card.calls == calls


def test_an_unsteady_result_is_timed_again_after_a_week(monkeypatch, disk):
    """A wrong one must not slow down every later start; a clock set back does not keep it either."""
    T = _never_steady(monkeypatch)
    clock = [1_000_000.0]
    monkeypatch.setattr("time.time", lambda: clock[0])
    card = Card(monkeypatch, _wobbly(RADEON[0], 2))
    attention = lambda q, k, v: card.run("incumbent", q)  # noqa: E731

    def raced():
        disk()
        calls = card.calls
        found = I.verdict(*KEY, attention, NAME)
        D._race_wins(*KEY, attention, NAME, 2048)
        assert bool(found.get("persisted")) == (card.calls == calls)
        return card.calls > calls

    assert raced() and not raced()
    clock[0] += T.NOISY_KEEP_S - 1.0
    assert not raced()
    clock[0] += 2.0
    assert raced() and not raced()
    clock[0] -= 2.0 * T.NOISY_KEEP_S
    assert raced()


def test_an_unsteady_result_ends_with_the_driver_or_torch(monkeypatch, disk):
    _never_steady(monkeypatch)
    card = Card(monkeypatch, _wobbly(RADEON[0], 3))
    attention = lambda q, k, v: card.run("incumbent", q)  # noqa: E731
    I.verdict(*KEY, attention, NAME)
    for changed in ("torch", "driver", "gpu_uuid", "triton"):
        monkeypatch.setattr(
            pc, "fingerprint", lambda card, changed = changed: {"card": card, changed: "new"}
        )
        disk()
        calls = card.calls
        assert not I.verdict(*KEY, attention, NAME).get("persisted") and card.calls > calls


def test_races_that_contradict_each_other_are_not_stored(monkeypatch, disk):
    """INT8 is twice as fast in one race and twice as slow in the next: no tie, so the next start times again."""
    _never_steady(monkeypatch)

    def cost(name, tokens, now):
        fast = int(now // 150.0) % 2 == 0
        return (10.0 if fast else 20.0) if name == "int8" else (20.0 if fast else 10.0) * 1.2

    card = Card(monkeypatch, cost)
    attention = lambda q, k, v: card.run("incumbent", q)  # noqa: E731
    assert not _stored(card.race())
    D._race_wins(*KEY, attention, NAME, 16384)
    calls = card.calls
    disk()
    D._race_wins(*KEY, attention, NAME, 16384)
    assert card.calls > calls


@pytest.mark.parametrize("row", WRONG)
def test_low_clocks_are_not_stored_as_unsteady_times(monkeypatch, row):
    _never_steady(monkeypatch)
    found = Card(monkeypatch, _fixed(row)).race()
    assert found["min_tokens"] is None and not _stored(found)


def test_noisy_win():
    from core.inference.diffusion_race_timing import noisy_win

    def of(*rows):
        return noisy_win(tuple({"new": a, "old": b} for a, b in rows), "new", "old", 0.98)

    assert of((1.0, 2.0), (1.5, 2.0), (1.1, 1.2)) is True
    assert of((2.0, 1.0), (2.0, 1.5), (1.2, 1.2)) is False
    assert of((1.0, 1.1), (1.2, 1.1), (1.05, 1.1)) is False  # a tie keeps the old kernel
    assert of((1.0, 2.0), (1.0, 2.0), (3.0, 2.0)) is None
    assert of((1.0, 2.0), (1.0, 2.0)) is None  # too few races


def _races_on_an_awake_card(monkeypatch, cost):
    T = _never_steady(monkeypatch)
    monkeypatch.setattr(T, "_WORK", {-1: (2.0 * T.DOUBT_S, 0.0)})
    card, races = Card(monkeypatch, cost), []
    race_ms = I._race_ms
    monkeypatch.setattr(I, "_race_ms", lambda *a, **k: races.append(1) or race_ms(*a, **k))
    D._race_wins(*KEY, lambda q, k, v: card.run("incumbent", q), NAME, 2048)
    return len(races)


def test_races_that_contradict_each_other_add_no_time_to_a_start(monkeypatch, disk):
    """An awake card had two races before unsteady results could be stored; a third only helps one that can be stored."""
    calls = [0]

    def cost(name, tokens, now):
        calls[0] += 1
        if calls[0] <= 12:
            return 2.0 if name == "int8" else 1.0
        return 0.5 if name == "int8" else 2.0

    assert _races_on_an_awake_card(monkeypatch, cost) == 2


def test_an_awake_card_needs_one_more_race_to_store_an_unsteady_result(monkeypatch, disk):
    assert (
        _races_on_an_awake_card(monkeypatch, lambda name, *_: 1.0 if name == "int8" else 2.0) == 3
    )


def test_a_card_that_idles_before_the_timed_rounds_has_slept(monkeypatch):
    from core.inference import diffusion_race_timing as T

    monkeypatch.setattr(T, "_WORK", {-1: (2.0 * T.AWAKE_S, 0.0)})
    card = Card(monkeypatch, lambda *_: 100.0)
    x = torch.zeros(1, 4096)

    def check():
        if card.calls == 1:
            card.now += 5000.0

    fns = {name: (lambda name = name: card.run(name, x)) for name in ("incumbent", "int8")}
    assert T.time_arms(fns, 0.0, check = check).slept
    assert not T.time_arms(fns, 0.0).slept
