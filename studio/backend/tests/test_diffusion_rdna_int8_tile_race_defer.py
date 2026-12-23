# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The RDNA int8 tile race runs between renders, not on the request path (CPU, fake launches and timings).

Before, the first large call of each key raced every tile inline: on gfx1151 Qwen-Image-2.1 that added 5.75 s to the
first render. On an image render the request now serves today's tile and queues the key; the deferred race thread
races it on synthetic operands once Studio is idle and publishes the winner before the next render."""

from __future__ import annotations

import contextlib
import threading
import time

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_cuda_graph as cuda_graph
import core.inference.diffusion_int8_cutlass_defer as defer
import core.inference.diffusion_rdna_int8_tile_race as race

TODAY = (128, 128, 128, 8, 8, 2)
FAST, SLOW = race.RACE_TILES[0], race.RACE_TILES[1]
KEY = "256x512|m4096|torch.bfloat16|bias0|today128x128x128x8x8x2"
IKEY = "cuda:0|" + KEY


class _Store:
    def __init__(self, table = None):
        self.table = dict(table or {})
        self.puts = []

    def get(self, card, key):
        return self.table.get((card, key))

    def put(self, card, key, value):
        self.table[(card, key)] = value
        self.puts.append((card, key, value))
        return True


@pytest.fixture
def env(monkeypatch):
    for name in (
        race.TILE_RACE_ENV,
        race.DEFER_ENV,
        defer.DEFER_ENV,
        defer.RACE_IDLE_ENV,
        defer.PER_RENDER_ENV,
    ):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv(defer.IDLE_ENV, "0")
    defer._reset_for_tests()
    race.reset()
    store = _Store()
    monkeypatch.setattr(race, "_store", lambda: store)
    monkeypatch.setattr(race, "_arch_ok", lambda index: True)
    monkeypatch.setattr(race, "_card_arch", lambda index: "gfx1151")
    monkeypatch.setattr(race, "_unit_device", lambda _torch, card: torch.device("cpu"))
    monkeypatch.setattr(race, "_free_bytes", lambda _torch, card: 1 << 40)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    box = {
        "store": store,
        "ms": {},
        "launches": [],
        "threads": set(),
        "wrong": set(),
        "time_hook": None,
    }

    def fake_time(
        _torch,
        fns,
        stop = None,
        got = None,
    ):
        hook = box["time_hook"]
        if hook is not None:
            hook(stop)
        if stop is not None and stop():
            raise race._Preempted()
        return {nm: box["ms"].get(nm, 10.0) for nm in fns}

    monkeypatch.setattr(race, "_time_ms", fake_time)

    def launch(cfg, xq, xs, wq, ws, bias, out, m, n, k):
        cfg = tuple(cfg)
        box["launches"].append(cfg)
        box["threads"].add(threading.current_thread().name)
        out.fill_(1.0)
        if cfg in box["wrong"]:
            out[0, 0] = 2.0

    box["launch"] = launch
    yield box
    defer._reset_for_tests()
    race.reset()


def _call(
    box,
    m = 4118,
    n = 256,
    k = 512,
    bias = None,
):
    xq = torch.zeros(m, k, dtype = torch.int8)
    out = torch.empty(m, n, dtype = torch.bfloat16)
    return race.pick(0, box["launch"], TODAY, xq, None, None, None, bias, out, m, n, k)


def _render(
    box,
    calls = ((4118, 256, 512),),
    cancel = None,
):
    """One image render: the request path's picks inside ``render_begin`` / ``allow`` / ``render_end``."""
    refresh = defer.render_begin(cancel = cancel)
    got = []
    with defer.allow():
        for m, n, k in calls:
            got.append(_call(box, m, n, k))
    defer.render_end()
    return refresh, got


def _wait(pred, timeout = 10.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def _idle_done():
    return _wait(lambda: not defer.pending() and not defer.status()["running"])


def test_request_path_never_races_or_validates(env, monkeypatch):
    request = threading.current_thread().name

    def no_request_race(real):
        def wrapped(*a, **kw):
            assert threading.current_thread().name != request, "raced on the request thread"
            return real(*a, **kw)

        return wrapped

    monkeypatch.setattr(race, "_race", no_request_race(race._race))
    monkeypatch.setattr(race, "_validate", no_request_race(race._validate))
    env["ms"] = {"today": 10.0, FAST: 8.0}
    defer.render_begin()
    with defer.allow():
        assert _call(env) is None
        assert _call(env, 8300, 256, 512) is None  # another row bucket: another key
    assert env["launches"] == []  # nothing ran on the request path, not even today's reference
    assert race.report()["deferred"] == 2 and race.report()["races"] == 0
    assert race.report()["keys"][IKEY]["source"] == "deferred"
    defer.render_end()
    assert _idle_done()
    assert request not in env["threads"]
    assert race.report()["races"] == 2


def test_first_render_serves_today_and_an_idle_spell_stores_and_publishes(env):
    env["ms"] = {"today": 10.0, FAST: 8.0, SLOW: 9.0}
    refresh, got = _render(env)
    assert got == [None] and not refresh
    assert _idle_done()
    ((card, key, rec),) = env["store"].puts
    assert (card, key) == ("cuda:0", KEY) and rec["pick"] == list(FAST) and rec["m"] == 4118
    info = race.report()["keys"][IKEY]
    assert info["deferred"] is True and info["thread"] != threading.current_thread().name
    assert race.report()["published"] == 1
    # the next render re-records its CUDA graphs once, then serves the winner without racing again
    assert defer.refresh_pending()
    n = len(env["launches"])
    refresh, got = _render(env)
    assert refresh is True and got == [FAST] and len(env["launches"]) == n
    refresh, got = _render(env)
    assert refresh is False


def test_unit_races_synthetic_operands_of_the_key_shape(env):
    seen = []

    def launch(cfg, xq, xs, wq, ws, bias, out, m, n, k):
        seen.append(
            (
                xq.shape,
                xq.dtype,
                xs.shape,
                xs.dtype,
                wq.shape,
                ws.shape,
                None if bias is None else (bias.shape, bias.dtype),
                out.shape,
                out.dtype,
                (m, n, k),
            )
        )
        assert float(xs.min()) > 0 and float(ws.min()) > 0
        out.fill_(1.0)

    env["launch"] = launch
    defer.render_begin()
    with defer.allow():
        bias = torch.zeros(256, dtype = torch.bfloat16)
        xq = torch.zeros(4118, 512, dtype = torch.int8)
        out = torch.empty(4118, 256, dtype = torch.bfloat16)
        assert race.pick(0, launch, TODAY, xq, None, None, None, bias, out, 4118, 256, 512) is None
    defer.render_end()
    assert _idle_done()
    assert seen and all(
        s
        == (
            torch.Size([4118, 512]),
            torch.int8,
            torch.Size([4118, 1]),
            torch.float32,
            torch.Size([256, 512]),
            torch.Size([256]),
            (torch.Size([256]), torch.bfloat16),
            torch.Size([4118, 256]),
            torch.bfloat16,
            (4118, 256, 512),
        )
        for s in seen
    )


def test_render_arriving_mid_unit_stops_it_and_nothing_is_stored(env):
    env["ms"] = {"today": 10.0, FAST: 8.0}
    started, release = threading.Event(), threading.Event()

    def hook(stop):
        if not release.is_set():
            started.set()
            assert release.wait(10)

    env["time_hook"] = hook
    _render(env)
    assert started.wait(10)  # the idle-spell unit is timing
    done = threading.Event()
    box = {}

    def second():
        box["refresh"] = defer.render_begin()
        done.set()

    t = threading.Thread(target = second)
    t.start()
    assert _wait(lambda: defer._STATE["active"] == 1)
    release.set()  # its next timing check sees the render
    assert done.wait(10)
    t.join()
    assert env["store"].puts == [] and race.report()["keys"][IKEY]["source"] == "deferred"
    assert race._STATE["picks"][next(iter(race._STATE["picks"]))] is None
    assert defer.status()["yields"] == 1 and defer.pending()
    defer.render_end()
    assert _idle_done()  # it runs again in the next idle spell
    assert [p[2]["pick"] for p in env["store"].puts] == [list(FAST)]


def test_render_waits_for_at_most_the_unit_in_flight(env, monkeypatch):
    monkeypatch.setenv(
        defer.RACE_IDLE_ENV, "0"
    )  # idle units run to the end: a render waits for the one in flight
    env["ms"] = {"today": 10.0, FAST: 8.0}
    started, release = threading.Event(), threading.Event()
    timed = []

    def hook(stop):
        timed.append(1)
        if len(timed) == 1:
            started.set()
            assert release.wait(10)

    env["time_hook"] = hook
    _render(env, calls = ((4118, 256, 512), (4118, 512, 512), (4118, 1024, 512)))
    assert started.wait(10)
    done = threading.Event()
    t = threading.Thread(target = lambda: (defer.render_begin(), done.set()))
    t.start()
    assert not done.wait(0.2)  # waits for the unit in flight
    release.set()
    assert done.wait(10)
    t.join()
    assert len(timed) == 1  # and only that one: the rest wait for the next idle spell
    assert defer.pending()
    defer.render_end()
    assert _idle_done() and len(timed) == 3


def test_stored_winner_rechecks_in_a_unit_and_serves_today_until_it_passes(env):
    env["store"].table[("cuda:0", KEY)] = {
        "m": 4118,
        "today": list(TODAY),
        "ms": {},
        "pick": list(FAST),
    }
    refresh, got = _render(env)
    assert got == [None] and env["launches"] == []
    assert race.report()["keys"][IKEY]["kind"] == "recheck"
    assert _idle_done()
    assert race.report()["races"] == 0 and env["launches"] == [TODAY, FAST]
    assert race.report()["keys"][IKEY]["recheck_equal"] is True
    refresh, got = _render(env)
    assert refresh is True and got == [FAST]


def test_recheck_failure_never_serves_the_stored_tile(env):
    env["store"].table[("cuda:0", KEY)] = {
        "m": 4118,
        "today": list(TODAY),
        "ms": {},
        "pick": list(FAST),
    }
    env["wrong"].add(FAST)
    env["ms"] = {"today": 10.0, FAST: 1.0, SLOW: 9.9}  # SLOW inside the margin: today's
    _render(env)
    assert _idle_done()
    assert race._STATE["picks"] == {(0, 256, 512, 4096, "torch.bfloat16", False): None}
    assert race.report()["races"] == 1 and env["store"].table[("cuda:0", KEY)]["pick"] is None
    refresh, got = _render(env)
    assert got == [None]


def test_stored_loss_serves_at_once_and_queues_nothing(env):
    env["store"].table[("cuda:0", KEY)] = {"m": 4118, "today": list(TODAY), "ms": {}, "pick": None}
    _, got = _render(env)
    assert got == [None] and not defer.pending() and race.report()["deferred"] == 0
    assert race.report()["keys"][IKEY]["source"] == "stored"


def test_preraced_keys_still_short_circuit_when_armed(env, monkeypatch):
    monkeypatch.setattr(race, "PRERACED_TODAY", {"gfx1151": frozenset({KEY})})
    _, got = _render(env)
    assert got == [None] and not defer.pending() and race.report()["deferred"] == 0
    assert race.report()["keys"][IKEY] == {"pick": None, "source": "preraced"}


def test_defer_kill_switch_restores_the_inline_race(env, monkeypatch):
    monkeypatch.setenv(race.DEFER_ENV, "0")
    env["ms"] = {"today": 10.0, FAST: 8.0}
    _, got = _render(env)
    assert got == [FAST] and not defer.pending() and race.report()["races"] == 1


def test_unarmed_callers_race_inline(env):
    env["ms"] = {"today": 10.0, FAST: 8.0}
    assert _call(env) == FAST and not defer.pending()


def test_race_kill_switch_queues_nothing(env, monkeypatch):
    monkeypatch.setenv(race.TILE_RACE_ENV, "0")
    _, got = _render(env)
    assert got == [None] and not defer.pending() and env["launches"] == []


def test_kill_switch_set_while_queued_publishes_nothing(env, monkeypatch):
    defer.render_begin()
    with defer.allow():
        _call(env)
    monkeypatch.setenv(race.TILE_RACE_ENV, "0")
    defer.render_end()
    assert _idle_done()
    assert env["launches"] == [] and race.report()["published"] == 0


def test_cancelled_unit_is_queued_again_by_the_next_load(env):
    env["ms"] = {"today": 10.0, FAST: 8.0}
    defer.render_begin()
    with defer.allow():
        _call(env)
    defer.cancel()  # an unload drops the queued unit
    defer.render_end()
    assert _idle_done() and env["launches"] == []
    # the next load's first call queues the key again (today's tile meanwhile), and its idle spell publishes it
    _, got = _render(env)
    assert got == [None] and race.report()["deferred"] == 2
    assert _idle_done()
    _, got = _render(env)
    assert got == [FAST]


def test_capture_on_the_card_holds_the_unit_off(env, monkeypatch):
    holds = []

    @contextlib.contextmanager
    def held(card):
        holds.append(card)
        yield len(holds) > 1  # a capture records during the first try

    monkeypatch.setattr(cuda_graph, "hold_device_off_capture", held)
    env["ms"] = {"today": 10.0, FAST: 8.0}
    _render(env)
    assert _idle_done()
    assert len(holds) >= 2 and race.report()["published"] == 1


def test_short_memory_skips_the_unit_and_keeps_today(env, monkeypatch):
    monkeypatch.setattr(race, "_free_bytes", lambda _torch, card: 1 << 20)
    _render(env)
    assert _idle_done()
    assert env["launches"] == [] and env["store"].puts == []
    assert "skipped" in race.report()["keys"][IKEY]["error"]


def test_failed_unit_keeps_today_and_stores_nothing(env):
    def launch(cfg, *a):
        raise RuntimeError("Triton Error [HIP]: Code: 2, Messsage: out of memory")

    env["launch"] = launch
    _, got = _render(env)
    assert _idle_done()
    assert got == [None] and env["store"].puts == []
    assert "out of memory" in race.report()["keys"][IKEY]["error"]
    _, got = _render(env)
    assert got == [None]


def test_time_ms_checks_the_stop_between_rounds(monkeypatch):
    class _Ev:
        def record(self, *_a):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, _o):
            return 1.0

    class _Stream:
        def synchronize(self):
            pass

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _Stream())
    monkeypatch.setattr(torch.cuda, "Event", lambda **kw: _Ev())
    calls = []
    fns = {"today": lambda: calls.append(1)}
    assert race._time_ms(torch, fns) == {"today": 1.0 / race._REPS}
    rounds = []

    def stop():
        rounds.append(1)
        return len(rounds) > 1

    with pytest.raises(race._Preempted):
        race._time_ms(torch, fns, stop)
    assert len(rounds) == 2


def test_every_cancelled_key_is_queued_again_by_the_next_load(env):
    env["ms"] = {"today": 10.0, FAST: 8.0}
    calls = ((4118, 256, 512), (4118, 384, 512))
    defer.render_begin()
    with defer.allow():
        for m, n, k in calls:
            _call(env, m, n, k)
    defer.cancel()
    defer.render_end()
    assert _idle_done() and env["launches"] == []
    _, got = _render(env, calls)
    assert got == [None, None] and race.report()["deferred"] == 4
    assert _idle_done()
    _, got = _render(env, calls)
    assert got == [FAST, FAST]


def _busy_client(
    env,
    monkeypatch,
    step_s,
    spans = None,
):
    """Back-to-back renders until the queued key is decided; every check and timing round sleeps ``step_s``. Returns
    (waits of the renders, steps run, last result); ``spans`` collects each step's and each wait's (start, end)."""
    steps: list = []
    ran, waited = ([], []) if spans is None else spans

    def work():
        t0 = time.perf_counter()
        time.sleep(step_s)
        ran.append((t0, time.perf_counter()))

    monkeypatch.setenv(defer.IDLE_ENV, "600")

    def validate(_torch, _launch, tile, *a, **k):
        steps.append(tile)
        work()
        return True

    def rounds(
        _torch,
        fns,
        stop = None,
        got = None,
    ):
        got = {} if got is None else got
        for r in range(len(got), race._ROUNDS):
            if stop is not None and stop():
                raise race._Preempted()
            work()
            steps.append(r)
            got[r] = True
        return {nm: 1.0 if nm == FAST else 10.0 for nm in fns}

    monkeypatch.setattr(race, "_validate", validate)
    monkeypatch.setattr(race, "_time_ms", rounds)
    waits = []
    for _ in range(60):
        t0 = time.perf_counter()
        defer.render_begin()
        waited.append((t0, time.perf_counter()))
        waits.append(waited[-1][1] - t0)
        with defer.allow():
            got = _call(env)
        time.sleep(0.01)
        defer.render_end()
        if got == FAST:
            break
        time.sleep(0.03)  # an HTTP client's gap (0.1 s and more)
    return waits, steps, got


def test_a_back_to_back_client_waits_a_moment_and_the_race_goes_on_later(env, monkeypatch):
    step = 0.12
    ran, waited = [], []
    waits, steps, got = _busy_client(env, monkeypatch, step, (ran, waited))
    assert got == FAST  # it converges
    total = (len(race.RACE_TILES) + race._ROUNDS) * step
    assert (
        max(waits) < defer._QUOTA_SLICE_S + 2 * step < total
    )  # before: one render waited for all of it
    # The gaps between renders do part of the work. Only time inside a step counts: a slow machine's own
    # overhead between steps can push the plain sum of the waits past the sum of the steps.
    in_wait = sum(max(0.0, min(b, d) - max(a, c)) for a, b in ran for c, d in waited)
    assert in_wait < 0.97 * sum(b - a for a, b in ran)
    assert sorted(map(str, steps)) == sorted(
        map(str, [*race.RACE_TILES, *range(race._ROUNDS)])
    )  # no step twice
    assert defer.status()["slices"] >= 2 and defer.status()["gave_up"] == 0


def test_a_race_that_fits_the_moment_ends_in_one_go(env, monkeypatch):
    waits, steps, got = _busy_client(env, monkeypatch, 0.002)
    assert got == FAST and defer.status()["slices"] == 0
    assert len(waits) <= race._DEFER_TRICKLE_AFTER + 2


def test_unloading_drops_the_kept_steps(env, monkeypatch):
    monkeypatch.setenv(defer.IDLE_ENV, "600")
    for _ in range(race._DEFER_TRICKLE_AFTER - 1):
        _render(env)
    defer.cancel()
    assert not defer.pending()
    _render(env)
    assert race.report()["deferred"] == 2  # queued again from the start


def test_time_ms_goes_on_from_the_rounds_it_finished(monkeypatch):
    class _Event:
        def __init__(self, **k):
            pass

        def record(self, *a):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return 3.0

    class _Stream:
        def synchronize(self):
            pass

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: _Stream())
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    calls, kept, asked = [], {}, [0]

    def stop():
        asked[0] += 1
        return asked[0] == 3  # after two rounds

    fns = {"today": lambda: calls.append("today"), FAST: lambda: calls.append("fast")}
    with pytest.raises(race._Preempted):
        race._time_ms(torch, fns, stop, kept)
    assert {len(v) for v in kept.values()} == {2}
    calls.clear()
    got = race._time_ms(torch, fns, lambda: False, kept)
    assert got == {"today": 1.0, FAST: 1.0}
    assert len(calls) == 2 + 2 * race._REPS  # a warm-up call each, then the one round left


def test_a_stopped_unit_does_not_recheck_the_stored_tile_again(env):
    env["store"].table[("cuda:0", KEY)] = {"pick": list(FAST), "ms": {}}
    env["wrong"].add(FAST)
    asked = [0]

    def hook(_stop):
        asked[0] += 1
        if asked[0] == 1:
            raise race._Preempted()

    env["time_hook"] = hook
    _render(env)
    assert _idle_done()
    assert asked[0] == 2
    assert env["launches"].count(FAST) == 2  # the recheck and the race's own check
