# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""RDNA W8A8 int8 GEMM tile race: dispatch, race verdicts, fallbacks (CPU, fake launches and timings), and every
race tile against today's tile and the reference maths in the Triton interpreter."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_w8a8_rdna as rdna
import core.inference.diffusion_rdna_int8_tile_race as race

BACKEND = Path(__file__).resolve().parents[1]
TODAY = (128, 128, 128, 8, 8, 2)
FAST, SLOW = race.RACE_TILES[0], race.RACE_TILES[1]
KEY = "256x512|m4096|torch.bfloat16|bias0|today128x128x128x8x8x2"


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
    race.reset()
    store = _Store()
    monkeypatch.setattr(race, "_store", lambda: store)
    monkeypatch.setattr(race, "_arch_ok", lambda index: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.delenv(race.TILE_RACE_ENV, raising = False)
    box = {
        "store": store,
        "ms": {},
        "launches": [],
        "wrong": set(),
        "raise": set(),
        "skip": set(),
        "oom": set(),
    }

    def fake_time(_torch, fns):
        return {nm: box["ms"].get(nm, 10.0) for nm in fns}

    monkeypatch.setattr(race, "_time_ms", fake_time)

    def launch(cfg, xq, xs, wq, ws, bias, out, m, n, k):
        cfg = tuple(cfg)
        box["launches"].append(cfg)
        if cfg in box["raise"]:
            raise RuntimeError("out of resource: shared memory")
        if cfg in box["oom"]:
            raise RuntimeError("Triton Error [HIP]: Code: 2, Messsage: out of memory")
        if cfg in box["skip"]:
            out[1:].fill_(1.0)  # leaves row 0 unwritten
            return
        out.fill_(1.0)
        if cfg in box["wrong"]:
            out[0, 0] = 2.0

    box["launch"] = launch
    yield box
    race.reset()


def _call(
    box,
    m = 4118,
    n = 256,
    k = 512,
    bias = None,
    index = 0,
):
    xq = torch.zeros(m, k, dtype = torch.int8)
    out = torch.empty(m, n, dtype = torch.bfloat16)
    return race.pick(index, box["launch"], TODAY, xq, None, None, None, bias, out, m, n, k)


def test_faster_bit_identical_tile_wins_and_is_reused(env):
    env["ms"] = {"today": 10.0, FAST: 8.0, SLOW: 9.0}
    assert _call(env) == FAST
    n = len(env["launches"])
    assert _call(env) == FAST and len(env["launches"]) == n  # decided once per key
    assert race.report()["races"] == 1
    ((_, key, rec),) = env["store"].puts
    assert key == KEY and rec["pick"] == list(FAST)


def test_tile_whose_output_differs_never_wins(env):
    env["ms"] = {"today": 10.0, FAST: 5.0, SLOW: 9.0}
    env["wrong"].add(FAST)
    assert _call(env) == SLOW
    assert race.report()["keys"]["cuda:0|" + KEY]["equal"]["x".join(map(str, FAST))] is False


def test_win_inside_the_margin_keeps_today(env):
    env["ms"] = {"today": 10.0, FAST: 9.9, SLOW: 9.95}
    assert _call(env) is None


def test_candidate_that_fails_to_build_is_dropped(env):
    env["ms"] = {"today": 10.0, FAST: 5.0, SLOW: 8.0}
    env["raise"].add(FAST)
    assert _call(env) == SLOW
    assert (
        "RuntimeError" in race.report()["keys"]["cuda:0|" + KEY]["equal"]["x".join(map(str, FAST))]
    )


def test_every_candidate_failing_keeps_today(env):
    env["raise"].update(race.RACE_TILES)
    assert _call(env) is None


def test_kill_switch_never_races(env, monkeypatch):
    monkeypatch.setenv(race.TILE_RACE_ENV, "0")
    env["ms"] = {"today": 10.0, FAST: 1.0}
    assert _call(env) is None
    assert env["launches"] == []


def test_other_rdna_cards_keep_today_unless_forced(env, monkeypatch):
    monkeypatch.setattr(race, "_arch_ok", lambda index: False)
    env["ms"] = {"today": 10.0, FAST: 1.0}
    assert _call(env) is None and env["launches"] == []


def test_arch_gate_reads_the_card(monkeypatch):
    import core.inference.rocm_bf16 as rb

    monkeypatch.delenv(race.TILE_RACE_ENV, raising = False)
    monkeypatch.setattr(race.sys, "platform", "linux")
    monkeypatch.setattr(rb, "_device_gfx_arch", lambda _t, i: {0: "gfx1151", 1: "gfx1100"}[i])
    assert race._arch_ok(0) is True
    assert race._arch_ok(1) is False
    monkeypatch.setenv(race.TILE_RACE_ENV, "1")
    assert race._arch_ok(1) is True


def test_windows_keeps_today_unless_forced(monkeypatch):
    import core.inference.rocm_bf16 as rb

    monkeypatch.delenv(race.TILE_RACE_ENV, raising = False)
    monkeypatch.setattr(rb, "_device_gfx_arch", lambda _t, i: "gfx1151")
    monkeypatch.setattr(race.sys, "platform", "win32")
    assert race._arch_ok(0) is False
    monkeypatch.setenv(race.TILE_RACE_ENV, "1")
    assert race._arch_ok(0) is True


def test_small_rows_cpu_tensors_and_the_probe_never_race(env):
    env["ms"] = {"today": 10.0, FAST: 1.0}
    assert _call(env, m = 1023) is None
    assert _call(env, index = None) is None
    with race.suspended():
        assert _call(env) is None
    assert env["launches"] == []
    assert _call(env) == FAST  # after the probe, the same key races


def test_capture_defers_the_race(env, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    env["ms"] = {"today": 10.0, FAST: 1.0}
    assert _call(env) is None and env["launches"] == []
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert _call(env) == FAST


def test_keys_split_by_bucket_dtype_bias(env):
    env["ms"] = {"today": 10.0, FAST: 1.0}
    _call(env, m = 4118)
    _call(env, m = 4200)  # same 4096 bucket
    _call(env, m = 8300)
    _call(env, bias = torch.zeros(256))
    assert race.report()["races"] == 3
    assert race.row_bucket(4118) == race.row_bucket(4200) == 4096 and race.row_bucket(8300) == 8192


def test_stored_winner_serves_after_an_equality_recheck(env):
    key = KEY
    env["store"].table[("cuda:0", key)] = {
        "m": 4118,
        "today": list(TODAY),
        "ms": {},
        "pick": list(SLOW),
    }
    assert _call(env) == SLOW
    assert race.report()["races"] == 0
    assert set(env["launches"]) == {TODAY, SLOW}


def test_stored_winner_that_no_longer_matches_is_raced_again(env):
    key = KEY
    env["store"].table[("cuda:0", key)] = {
        "m": 4118,
        "today": list(TODAY),
        "ms": {},
        "pick": list(SLOW),
    }
    env["wrong"].add(SLOW)
    env["ms"] = {"today": 10.0, FAST: 8.0, SLOW: 1.0}
    assert _call(env) == FAST
    assert race.report()["races"] == 1


def test_stored_loss_and_foreign_tiles(env):
    key = KEY
    env["store"].table[("cuda:0", key)] = {"m": 4118, "today": list(TODAY), "ms": {}, "pick": None}
    assert _call(env) is None and env["launches"] == []
    race.reset()
    env["store"].table[("cuda:0", key)] = {
        "pick": [1, 2, 3, 4, 5, 6]
    }  # not a race tile: raced again
    env["ms"] = {"today": 10.0, FAST: 1.0}
    assert _call(env) == FAST


def test_oom_during_the_race_keeps_today_and_stores_nothing(env, monkeypatch):
    def oom(*a, **k):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(race, "_race", oom)
    assert _call(env) is None
    assert env["store"].puts == []


def test_launch_mm_dispatches_the_raced_tile(monkeypatch):
    seen = []
    monkeypatch.setattr(rdna, "_launch_tile", lambda cfg, *a: seen.append(tuple(cfg)))
    race.reset()
    monkeypatch.setattr(race, "pick", lambda *a, **k: FAST)
    xq = torch.zeros(4118, 4096, dtype = torch.int8)
    out = torch.empty(4118, 64, dtype = torch.bfloat16)
    rdna._launch_mm(xq, None, None, None, None, out, 4118, 64, 4096)
    monkeypatch.setattr(race, "pick", lambda *a, **k: None)
    rdna._launch_mm(xq, None, None, None, None, out, 4118, 64, 4096)
    assert seen == [FAST, rdna._mm_cfg(4118, 4096)]
    assert rdna.race_report()["tile_calls"] == 1 and rdna.race_report()["today_calls"] == 1
    race.reset()


def test_tile_that_leaves_output_unwritten_never_wins(env):
    # the scratch it writes into held the previous candidate's correct output: still rejected
    env["ms"] = {"today": 10.0, FAST: 9.0, SLOW: 5.0}
    env["skip"].add(SLOW)
    assert _call(env) == FAST


def test_validation_compares_bits_not_values():
    a = torch.tensor([0.0, 1.0], dtype = torch.bfloat16)
    b = torch.tensor([-0.0, 1.0], dtype = torch.bfloat16)
    assert torch.equal(a, b)  # a float compare would admit this
    assert not torch.equal(race._bits(torch, a), race._bits(torch, b))
    n = torch.tensor([float("nan")], dtype = torch.bfloat16)
    assert torch.equal(race._bits(torch, n), race._bits(torch, n.clone()))


def test_candidate_error_race_is_not_stored(env):
    env["ms"] = {"today": 10.0, FAST: 5.0, SLOW: 8.0}
    env["raise"].add(FAST)
    assert _call(env) == SLOW
    assert env["store"].puts == []


def test_wrapped_hip_oom_keeps_today_and_stores_nothing(env):
    env["oom"].add(FAST)
    env["ms"] = {"today": 10.0, SLOW: 1.0}
    assert _call(env) is None
    assert env["store"].puts == []
    assert "out of memory" in race.report()["keys"]["cuda:0|" + KEY]["error"]


def test_kill_switch_overrides_an_earlier_pick(env, monkeypatch):
    env["ms"] = {"today": 10.0, FAST: 1.0}
    assert _call(env) == FAST
    monkeypatch.setenv(race.TILE_RACE_ENV, "0")
    assert _call(env) is None


def test_unanswerable_capture_query_does_not_race(env, monkeypatch):
    def boom():
        raise RuntimeError("operation not permitted when stream is capturing")

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", boom)
    env["ms"] = {"today": 10.0, FAST: 1.0}
    assert _call(env) is None and env["launches"] == []


def test_failed_raced_tile_falls_back_to_today_not_the_stock_path(monkeypatch):
    seen, rejected = [], []

    def launch(cfg, *a):
        seen.append(tuple(cfg))
        if tuple(cfg) == FAST:
            raise RuntimeError("hipErrorLaunchFailure")

    monkeypatch.setattr(rdna, "_launch_tile", launch)
    race.reset()
    monkeypatch.setattr(race, "pick", lambda *a, **k: FAST)
    monkeypatch.setattr(race, "reject", lambda index, tile, *a: rejected.append(tile))
    xq = torch.zeros(4118, 4096, dtype = torch.int8)
    out = torch.empty(4118, 64, dtype = torch.bfloat16)
    rdna._launch_mm(xq, None, None, None, None, out, 4118, 64, 4096)
    assert seen == [FAST, rdna._mm_cfg(4118, 4096)] and rejected == [FAST]
    assert race.report()["today_calls"] == 1 and race.report()["tile_calls"] == 0
    assert rdna._STATE["broken"] is None
    race.reset()


def test_reject_drops_only_that_pick(env):
    env["ms"] = {"today": 10.0, FAST: 1.0}
    assert _call(env) == FAST
    out = torch.empty(4118, 256, dtype = torch.bfloat16)
    race.reject(0, SLOW, out, 4118, 256, 512, None)  # not the key's pick: no change
    assert _call(env) == FAST
    race.reject(0, FAST, out, 4118, 256, 512, None)
    assert _call(env) is None and race.report()["rejected"] == 1


def test_race_tiles_are_valid_configs():
    for t in race.RACE_TILES:
        bm, bn, bk, gm, warps, stages = t
        assert all(v > 0 for v in t)
        assert bm % 16 == 0 and bn % 16 == 0 and bk % 16 == 0
        assert (bm + bn) * bk * max(1, stages - 1) <= 65536  # one workgroup's LDS on RDNA
    assert len(set(race.RACE_TILES)) == len(race.RACE_TILES)


def test_nvidia_dispatch_does_not_reach_the_race():
    inf = BACKEND / "core" / "inference"
    users = sorted(
        p.name
        for p in inf.glob("*.py")
        if "diffusion_rdna_int8_tile_race" in p.read_text(encoding = "utf-8")
        and p.name != "diffusion_rdna_int8_tile_race.py"
    )
    # the GEMM with an adapter only suspends it around its card check
    assert users == ["diffusion_native_w8a8_rdna.py", "diffusion_rdna_lora.py"]


_INTERP = textwrap.dedent(
    """
    import contextlib, os, sys
    os.environ["TRITON_INTERPRET"] = "1"
    sys.path.insert(0, sys.argv[1])
    import torch
    from core.inference import diffusion_native_w8a8_rdna as r
    from core.inference import diffusion_rdna_int8_tile_race as race
    torch.cuda.device = lambda d: contextlib.nullcontext()
    torch.manual_seed(0)
    # 1040 rows: a partial last 256-row block; K 384: a partial 128-deep step is not taken (EVEN_K) and 320 is
    for m, n, k in ((1040, 256, 384), (1040, 128, 320)):
        xq = torch.randint(-127, 128, (m, k), dtype = torch.int8)
        xs = torch.rand(m, 1) * 1e-2 + 1e-4
        wq = torch.randint(-127, 128, (n, k), dtype = torch.int8)
        ws = torch.rand(n) * 1e-2 + 1e-4
        for bias in (torch.randn(n).half(), None):
            ref = r.reference_mm(xq, xs, wq, ws, bias, torch.float16)
            today = torch.empty(m, n, dtype = torch.float16)
            try:
                r._launch_tile(r._mm_cfg(m, k), xq, xs, wq, ws, bias, today, m, n, k)
            except Exception as exc:
                # the shipped tile itself does not run in this Triton's interpreter: nothing here can be compared
                print("INTERP_UNSUPPORTED", type(exc).__name__, str(exc)[:200])
                sys.exit(0)
            assert torch.equal(today, ref), ("today", m, n, k)
            for t in race.RACE_TILES:
                out = torch.empty(m, n, dtype = torch.float16)
                r._launch_tile(t, xq, xs, wq, ws, bias, out, m, n, k)
                assert torch.equal(out, today), (t, m, n, k, bias is None)
    print("INTERP_OK")
    """
)


def test_race_tiles_match_today_in_interpreter(tmp_path):
    pytest.importorskip("triton")
    script = tmp_path / "interp.py"
    script.write_text(_INTERP)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "")
    proc = subprocess.run(
        [sys.executable, str(script), str(BACKEND)],
        capture_output = True,
        text = True,
        timeout = 1200,
        env = env,
    )
    if (
        "INTERP_OK" not in proc.stdout
        and "interpreter" in proc.stderr.lower()
        and "not supported" in proc.stderr.lower()
    ):
        pytest.skip("Triton interpreter unavailable")
    if "INTERP_UNSUPPORTED" in proc.stdout:
        # Triton 3.6's interpreter rejects today's large tile too (gfx1151 Studio venv); 3.8's runs every tile
        pytest.skip(proc.stdout.strip()[-300:])
    assert "INTERP_OK" in proc.stdout, proc.stderr[-3000:]


def test_this_suite_imports_its_own_tree():
    for module in (rdna, race):
        assert Path(module.__file__).resolve().is_relative_to(BACKEND), module.__file__


_HIP_OOM = "Triton Error [HIP]: Code: 2, Messsage: out of memory"


def test_wrapped_hip_oom_on_the_serving_tile_reaches_the_oom_path(monkeypatch):
    """HIP OOM on a raced tile surfaces as OutOfMemoryError: no reject, no fallback launch."""
    seen, rejected = [], []

    def launch(cfg, *a):
        seen.append(tuple(cfg))
        raise RuntimeError(_HIP_OOM)

    monkeypatch.setattr(rdna, "_launch_tile", launch)
    race.reset()
    monkeypatch.setattr(race, "pick", lambda *a, **k: FAST)
    monkeypatch.setattr(race, "reject", lambda index, tile, *a: rejected.append(tile))
    xq = torch.zeros(4118, 4096, dtype = torch.int8)
    out = torch.empty(4118, 64, dtype = torch.bfloat16)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        rdna._launch_mm(xq, None, None, None, None, out, 4118, 64, 4096)
    assert seen == [FAST] and rejected == []
    race.reset()


def test_wrapped_hip_oom_does_not_mark_the_int8_gemm_broken(monkeypatch):
    """The same OOM on today's tile must not switch the process to stock int8 maths for good."""

    def launch(*a):
        raise RuntimeError(_HIP_OOM)

    monkeypatch.setattr(rdna, "_launch_mm", launch)
    monkeypatch.setitem(rdna._STATE, "broken", None)
    xq = torch.zeros(8, 16, dtype = torch.int8)
    xs = torch.ones(8, 1)
    wq = torch.zeros(4, 16, dtype = torch.int8)
    ws = torch.ones(4)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        rdna._mm_launch(xq, xs, wq, ws, None, torch.bfloat16)
    assert rdna._STATE["broken"] is None


def test_preraced_keys_keep_today_without_a_race(env, monkeypatch):
    # gfx1151 ships "today's tile" verdicts for the FLUX.3 Klein shapes: no candidate runs, nothing is stored
    monkeypatch.setattr(race, "_card_arch", lambda index: "gfx1151")
    monkeypatch.setitem(race.PRERACED_TODAY, "gfx1151", frozenset({KEY}))
    env["ms"] = {"today": 10.0, FAST: 5.0}
    assert _call(env) is None
    assert env["launches"] == [] and env["store"].puts == []
    rep = race.report()
    assert rep["races"] == 0 and rep["keys"]["cuda:0|" + KEY]["source"] == "preraced"


def test_preraced_keys_are_per_arch_and_per_key(env, monkeypatch):
    monkeypatch.setitem(race.PRERACED_TODAY, "gfx1151", frozenset({KEY}))
    env["ms"] = {"today": 10.0, FAST: 5.0}
    monkeypatch.setattr(race, "_card_arch", lambda index: "gfx1201")
    assert _call(env) == FAST  # another arch races
    race.reset()
    monkeypatch.setattr(race, "_card_arch", lambda index: "gfx1151")
    assert _call(env, n = 512) == FAST  # another shape races


@pytest.mark.parametrize(
    "n, k, m",
    [
        (n, k, m)
        for n, k in ((7168, 5376), (5376, 7168), (28672, 5376), (5376, 14336))
        for m in (8192, 9600, 16384, 24000)
    ]
    # LTX-2.5, 1280x704, 121 frames: half size and full size
    + [(16384, 4096, 3520), (16384, 4096, 14080), (4096, 16384, 14080)],
)
def test_video_shapes_skip_the_inline_race_on_gfx1151(env, monkeypatch, n, k, m):
    monkeypatch.setattr(race, "_card_arch", lambda index: "gfx1151")
    monkeypatch.setattr(race, "_defer_armed", lambda: False)
    env["ms"] = {"today": 10.0, FAST: 5.0}
    today = rdna._mm_cfg(m, k, "gfx1151")
    xq = torch.zeros(1, 1, dtype = torch.int8)
    out = torch.empty(0, n, dtype = torch.bfloat16)
    assert race.pick(0, env["launch"], today, xq, None, None, None, None, out, m, n, k) is None
    assert env["launches"] == [] and env["store"].puts == []
    rep = race.report()
    assert rep["races"] == 0
    (info,) = rep["keys"].values()
    assert info["source"] == "preraced"


@pytest.mark.parametrize("m", [1024, 2048])
def test_h3_video_shapes_outside_the_measured_rows_still_race(env, monkeypatch, m):
    monkeypatch.setattr(race, "_card_arch", lambda index: "gfx1151")
    monkeypatch.setattr(race, "_defer_armed", lambda: False)
    env["ms"] = {"today": 10.0, FAST: 5.0}
    n, k = 5376, 7168
    today = rdna._mm_cfg(m, k, "gfx1151")
    xq = torch.zeros(1, 1, dtype = torch.int8)
    out = torch.empty(0, n, dtype = torch.bfloat16)
    assert race.pick(0, env["launch"], today, xq, None, None, None, None, out, m, n, k) == FAST


def test_forced_race_ignores_the_preraced_table(env, monkeypatch):
    monkeypatch.setattr(race, "_card_arch", lambda index: "gfx1151")
    monkeypatch.setitem(race.PRERACED_TODAY, "gfx1151", frozenset({KEY}))
    monkeypatch.setenv(race.TILE_RACE_ENV, "1")
    env["ms"] = {"today": 10.0, FAST: 5.0}
    assert _call(env) == FAST


def test_shipped_preraced_keys_name_todays_gfx1151_tile():
    # each shipped key carries the tile gfx1151 builds today for its shape, so the verdict keeps the default build
    keys = race.PRERACED_TODAY["gfx1151"]
    assert len(keys) == 22
    flux3 = ((3072, 3072), (18432, 3072), (3072, 9216))
    h3_video = ((7168, 5376), (5376, 7168), (28672, 5376), (5376, 14336))
    h3_text = ((7168, 5376), (5376, 7168), (5376, 14336))
    ltx25 = ((16384, 4096, "m2048"), (16384, 4096, "m8192"), (4096, 16384, "m8192"))
    for skey in keys:
        nk, mb, dt, b, today = skey.split("|")
        n, k = (int(v) for v in nk.split("x"))
        if (n, k) in flux3:
            assert mb in ("m4096", "m8192")
        elif (n, k) == (5376, 5120):  # the context embedder, the only one with a bias
            assert mb in ("m4096", "m8192") and b == "bias1"
        elif 4096 in (n, k):
            assert (n, k, mb) in ltx25
        elif mb == "m4096":
            assert (n, k) in h3_text
        else:
            assert (n, k) in h3_video and mb in ("m8192", "m16384")
        assert dt == "torch.bfloat16" and b == f"bias{int(k == 5120)}"
        cfg = rdna._mm_cfg(int(mb[1:]), k, "gfx1151")
        live = race._skey((0, n, k, int(mb[1:]), "torch.bfloat16", k == 5120), cfg)
        # the short-K tile runs with redirected lanes by default; _preraced_today matches without that suffix
        assert live.removesuffix("|zero_tail") == skey


# Rows of real MiniMax-H3 clips: 1344x768 without a reference, 864x480 with one and with two 5 s reference videos.
LONG_ROWS = (37_727, 58_815, 102_213)
H3_VIDEO_SHAPES = ((7168, 5376), (5376, 7168), (28672, 5376), (5376, 14336))


def _long_call(
    launch,
    m,
    n = 256,
    k = 512,
    index = 0,
):
    # expanded: the shape of a real call without its memory
    xq = torch.zeros(1, 1, dtype = torch.int8).expand(m, k)
    xs = torch.ones(1, 1).expand(m, 1)
    out = torch.zeros(1, 1, dtype = torch.bfloat16).expand(m, n)
    return race.pick(index, launch, TODAY, xq, xs, None, None, None, out, m, n, k)


@pytest.mark.parametrize("m", LONG_ROWS)
def test_a_long_clip_races_on_16384_rows_and_its_last_partial_tile(env, m):
    seen = []

    def launch(cfg, xq, xs, wq, ws, bias, out, rows, n, k):
        seen.append((rows, xq.shape[0], xs.shape[0], out.shape[0]))
        env["launch"](cfg, xq, xs, wq, ws, bias, out, rows, n, k)

    env["ms"] = {"today": 10.0, FAST: 8.0}
    assert _long_call(launch, m) == FAST
    want = 16384 + m % 128
    assert seen and set(seen) == {(want,) * 4}
    ((_, key, rec),) = env["store"].puts
    assert "|m16384|" in key and rec["m"] == want


def test_a_reference_added_to_the_clip_does_not_race_again(env):
    env["ms"] = {"today": 10.0, FAST: 8.0}
    assert _call(env, m = 16500) == FAST
    done = len(env["launches"])
    assert [_long_call(env["launch"], m) for m in LONG_ROWS] == [FAST] * 3
    assert len(env["launches"]) == done and race.report()["races"] == 1


def test_calls_below_32768_rows_race_on_all_their_rows(env):
    env["ms"] = {"today": 10.0, FAST: 8.0}
    assert _call(env, m = 29_987) == FAST
    ((_, key, rec),) = env["store"].puts
    assert "|m16384|" in key and rec["m"] == 29_987


def test_the_row_limit_can_be_switched_off(env, monkeypatch):
    monkeypatch.setenv(race.MAX_ROWS_ENV, "0")
    env["ms"] = {"today": 10.0, FAST: 8.0}
    assert _call(env, m = 37_727) == FAST
    ((_, key, rec),) = env["store"].puts
    assert "|m32768|" in key and rec["m"] == 37_727


@pytest.mark.parametrize("m", LONG_ROWS)
def test_h3_video_never_races_its_long_clips_on_gfx1151(env, monkeypatch, m):
    ran = []

    def launch(
        *a,
    ):  # ends a race at its first launch: its outputs would take up to 11.7 GB here too
        ran.append(a[7:])
        raise RuntimeError("raced")

    monkeypatch.setattr(race, "_card_arch", lambda index: "gfx1151")
    for n, k in H3_VIDEO_SHAPES:
        assert _long_call(launch, m, n, k) is None
    assert ran == []


def test_a_queued_unit_gets_the_limited_rows(env, monkeypatch):
    got = []
    monkeypatch.setattr(race, "_defer_armed", lambda: True)
    monkeypatch.setattr(race, "_defer", lambda *a: got.append(a[6]))
    assert _long_call(env["launch"], 58_815) is None
    assert got == [16384 + 58_815 % 128]


def test_the_layer_writes_every_row_after_a_limited_race(env, monkeypatch):
    """Through the layer's own GEMM entry, with the reference maths behind every tile."""
    rows = []

    def tile(cfg, xq, xs, wq, ws, bias, out, m, n, k):
        rows.append(m)
        out.copy_(rdna.reference_mm_stock(xq[:m], xs[:m], wq, ws, bias, out.dtype))

    pick = race.pick
    monkeypatch.setattr(race, "pick", lambda index, *a: pick(0, *a))
    monkeypatch.setattr(rdna, "_launch_tile", tile)
    monkeypatch.setitem(rdna._STATE, "broken", None)
    env["ms"] = {"today": 10.0, FAST: 8.0}
    gen = torch.Generator().manual_seed(0)
    m, n, k = 37_727, 8, 16
    xq = torch.randint(-127, 128, (m, k), generator = gen, dtype = torch.int8)
    wq = torch.randint(-127, 128, (n, k), generator = gen, dtype = torch.int8)
    xs, ws = torch.rand(m, 1, generator = gen), torch.rand(n, generator = gen)
    out = rdna._mm_launch(xq, xs, wq, ws, None, torch.bfloat16)
    assert torch.equal(out, rdna.reference_mm_stock(xq, xs, wq, ws, None, torch.bfloat16))
    assert rows[-1] == m and set(rows[:-1]) == {16384 + m % 128}
