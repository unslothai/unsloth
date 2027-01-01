# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import logging
import pathlib
import sys

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_cutlass_preraced as pre
from core.inference import diffusion_int8_gemm as g8

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_diffusion_int8_cutlass_defer import (  # noqa: F401 - the shared fixture resets the race state
    _call,
    _clean,
    _key,
    _rec,
)  # noqa: E402
from test_diffusion_int8_cutlass_preraced import (  # noqa: F401 - the shipped-table fixture
    CKEY,
    SEED_HIT,
    SHIPPED_DIR,
    SKEY,
    _doc,
    _load,
    _restart,
    _ship,
    _ShippedW,
    card,
)  # noqa: E402

torch = pytest.importorskip("torch")


def _video_load(
    index,
    recs,
    logger = None,
):
    g8._CUT_TRITON_ON[index] = True

    @pre.video_load_scope
    def load():
        return g8._plan_or_defer(index, recs, True, False, logger)

    return load()


def test_a_video_load_serves_the_shipped_winners_without_a_load_time_race(
    monkeypatch, card, caplog
):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    raced = _load(monkeypatch, table)
    with caplog.at_level(logging.INFO):
        plan = _video_load(0, [_rec()], logger = logging.getLogger("t"))
    assert raced == [] and plan[_key()] == {512: None, 4224: 8, 16384: 2}
    assert defer.status()["state"] == "none" and not g8._CUT_DEFER_KEYS
    assert g8._cutlass_tile(0, *_call(4176)) == 8
    assert table[CKEY] == {SKEY: SEED_HIT}
    assert table[pre.provenance_key(CKEY)]["race"] == {SKEY: SEED_HIT}
    assert "video load skips their load-time race" in caplog.text


@pytest.mark.parametrize("off", ["video_env", "global_env", "no_scope"])
def test_a_video_load_races_as_before_when_switched_off(monkeypatch, card, off):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    raced = _load(monkeypatch, table)
    if off == "video_env":
        monkeypatch.setenv(pre.PRERACED_VIDEO_ENV, "0")
    if off == "global_env":
        monkeypatch.setenv(pre.PRERACED_ENV, "0")
    if off == "no_scope":
        g8._CUT_TRITON_ON[0] = True
        g8._plan_or_defer(0, [_rec()], True, False)
    else:
        _video_load(0, [_rec()])
    assert raced and pre.provenance_key(CKEY) not in table


def test_a_local_verdict_still_wins_on_a_video_load(monkeypatch, card):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    own = {"512": None, "4224": 1, "16384": 1}
    table: dict = {CKEY: {SKEY: dict(own)}, CKEY + "|rows": {SKEY: [4224]}}
    raced = _load(monkeypatch, table)
    plan = _video_load(0, [_rec()])
    assert raced == [] and plan[_key()] == {512: None, 4224: 1, 16384: 1}
    assert table[CKEY][SKEY] == own


def test_the_video_kill_switch_drops_seeds_a_video_load_made(monkeypatch, card):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    raced = _load(monkeypatch, table)
    _video_load(0, [_rec()])
    assert raced == [] and table[CKEY][SKEY] == SEED_HIT
    _restart(monkeypatch, kill = True)
    _video_load(0, [_rec()])
    assert raced and pre.provenance_key(CKEY) not in table


def test_the_video_scope_is_restored_after_the_load():
    assert not pre.in_video_load()
    with pre.video_load():
        assert pre.in_video_load()
    assert not pre.in_video_load()

    @pre.video_load_scope
    def boom():
        raise RuntimeError("load failed")

    with pytest.raises(RuntimeError):
        boom()
    assert not pre.in_video_load()


def test_the_video_backend_load_runs_inside_the_scope():
    import ast

    src = pathlib.Path(__file__).resolve().parents[1] / "core" / "inference" / "video.py"
    tree = ast.parse(src.read_text(encoding = "utf-8"))
    run_load = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_run_load"
    )
    names = [getattr(d, "id", getattr(d, "attr", None)) for d in run_load.decorator_list]
    assert "preraced_video_load_scope" in names


# The last field is the bias flag.
_H3_VIDEO = (
    (28672, 5376, False),
    (5376, 14336, False),
    (5376, 5120, True),
    (5376, 7168, False),
    (7168, 5376, False),
)
# (N, K, rows) left to the card: one 4060 Ti chose CUTLASS there, another Triton
_LEFT_OPEN = {"geforce_rtx_4060_ti_16g_572b34b08e.json": {(5376, 7168, 16384)}}


@pytest.mark.parametrize(
    "name",
    [
        "geforce_rtx_3090_24g_f51609535f.json",
        "geforce_rtx_4090_24g_0a8ba44476.json",
        "l4_24g_a0d8b9ff5f.json",
        "geforce_rtx_4070_super_12g_14c7efa954.json",
        "geforce_rtx_4070_ti_super_16g_d6b2b50fdf.json",
        "geforce_rtx_4060_8g_22b2416313.json",
        "geforce_rtx_4060_ti_16g_572b34b08e.json",
    ],
)
def test_the_tables_carry_the_minimax_h3_video_shapes(name):
    import ast

    doc = json.loads((pre._DIR / name).read_text(encoding = "utf-8"))
    race = {}
    for skey, hit in doc["race"].items():
        n, k, xs_name, ws_name, bias = ast.literal_eval(skey)
        race[(n, k, bias)] = (xs_name, ws_name, {int(m): v for m, v in hit.items()})
    for shape in _H3_VIDEO:
        assert shape in race, (name, shape)
        xs_name, ws_name, hit = race[shape]
        assert (xs_name, ws_name) == ("torch.float32", "torch.bfloat16"), (name, shape)
        # None means Triton won.
        assert set(hit) == {512, 4096, 16384}, (name, shape)
        undecided = {(*shape[:2], m) for m, v in hit.items() if v == "unseen"}
        assert undecided == {p for p in _LEFT_OPEN.get(name, ()) if p[:2] == shape[:2]}, (name, hit)
        assert all(
            v is None or (type(v) is int and v >= 0) for v in hit.values() if v != "unseen"
        ), (name, shape, hit)
    assert "extended_h3_video" in doc["source"] or "MiniMax-H3 video" in doc["source"]["note"]


def _h3_video_load(
    monkeypatch,
    table_name,
    digest = None,
    mem = None,
    scales = torch.bfloat16,
    timed = None,
    **other,
):
    """[(N, K, rows)] a first H3 video load races on table_name's card, changed by other, mem (GiB), digest"""
    from test_diffusion_int8_cutlass_preraced_builds import _card_key  # imports this file

    doc = json.loads((SHIPPED_DIR / table_name).read_text(encoding = "utf-8"))
    doc["card"].update(other)
    monkeypatch.setattr(pre, "_DIR", SHIPPED_DIR)
    monkeypatch.setattr(pre, "_mem_gib", lambda index: mem or doc["card"]["mem_gib"])
    pre.tables.cache_clear()
    if digest:
        doc["key"] = doc["key"].rsplit("|", 1)[0] + "|" + digest
    ckey = _card_key(monkeypatch, doc, "2.14.1+cu130", "13.0", "3.8.0")
    tiles = tuple(range(15))
    table: dict = {}
    _load(monkeypatch, table, stored = tiles)
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: ckey)
    monkeypatch.setattr(cut, "probed_tiles", lambda index: tiles)
    raced = []

    def race(index, w, ws, bias, xs_dt, today, m, *a_, **k_):
        raced.append((*w.shape, m))
        return {"tile": 1, "us": {"1": 1.0, "today": 2.0}, "m": m}

    monkeypatch.setattr(cut, "race", race)
    # the race's operands: shapes only
    monkeypatch.setattr(torch, "randint", lambda lo, hi, size, **k_: torch.zeros(()).expand(size))
    if timed is not None:
        monkeypatch.setattr(
            pre,
            "_slower",
            lambda index, key, dtypes, points: timed.append((key, dtypes, points))
            or (set(), set(points)),
        )
    recs = []
    for n, k, has_bias in _H3_VIDEO:
        bias = torch.zeros((), dtype = torch.bfloat16).expand(n) if has_bias else None
        module = type("M", (), {"bias": bias})()
        recs.append((module, ("v2", None, None, _ShippedW(n, k, scales), True)))
    plan = _video_load(0, recs)
    assert len(plan) == len(_H3_VIDEO)
    seeded = (table.get(pre.provenance_key(ckey)) or {}).get("table")
    return raced, seeded


_H3_ALL = {(n, k, m) for n, k, _bias in _H3_VIDEO for m in (512, 4096, 16384)}
_RTX_4060 = "geforce_rtx_4060_8g_22b2416313.json"
_RTX_4060_TI = "geforce_rtx_4060_ti_16g_572b34b08e.json"


@pytest.mark.parametrize("name", [_RTX_4060, _RTX_4060_TI])
def test_a_first_h3_video_load_on_an_rtx_4060_starts_from_its_table(monkeypatch, card, name):
    raced, seeded = _h3_video_load(monkeypatch, name)
    assert seeded == name and set(raced) == _LEFT_OPEN.get(name, set())


@pytest.mark.parametrize("name", ["geforce_rtx_4090_24g_0a8ba44476.json", _RTX_4060])
def test_weights_with_32_bit_scales_take_the_verdicts_of_the_16_bit_ones(monkeypatch, card, name):
    timed: list = []
    raced, seeded = _h3_video_load(monkeypatch, name, scales = torch.float32, timed = timed)
    assert seeded == name and raced == []
    # each lent choice is timed once with the scales it will run with, also on the build of the table
    doc = json.loads((SHIPPED_DIR / name).read_text(encoding = "utf-8"))
    for (n, k, _xs, ws_name, bias), dtypes, points in timed:
        assert ws_name == "torch.float32" and dtypes == (torch.float32, torch.float32)
        lent = doc["race"][repr(g8._cut_key(n, k, torch.float32, torch.bfloat16, bias))]
        assert points == {m: v for m, v in lent.items() if type(v) is int}


def test_16_bit_weights_store_no_lent_verdict(monkeypatch, card):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    _load(monkeypatch, table)
    _video_load(0, [_rec()])
    assert list(table[CKEY]) == [SKEY]


def test_a_file_with_32_bit_scales_is_served_after_one_with_16_bit_ones(monkeypatch, card):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    raced = _load(monkeypatch, table)
    timed: list = []
    monkeypatch.setattr(
        pre, "_slower", lambda index, key, dtypes, points: timed.append(key) or (set(), set(points))
    )
    _video_load(0, [_rec()])
    module = type("M", (), {"bias": None})()
    _video_load(0, [(module, ("v2", None, None, _ShippedW(64, 32, torch.float32), True))])
    twin = g8._cut_key(64, 32, torch.float32, torch.float32, False)
    assert raced == [] and timed == [twin] and table[CKEY][repr(twin)] == SEED_HIT


@pytest.mark.parametrize(
    "name, other",
    [
        (_RTX_4060, {"name": "NVIDIA GeForce RTX 4060 Laptop GPU"}),
        (_RTX_4060, {"name": "NVIDIA GeForce RTX 4060 Ti", "power_w": "160"}),
        (_RTX_4060, {"power_w": "90"}),
        (_RTX_4060, {"digest": "another-kernel-library"}),
        (_RTX_4060_TI, {"mem": 8}),
        (_RTX_4060_TI, {"name": "NVIDIA GeForce RTX 4060"}),
        (_RTX_4060_TI, {"power_w": "140"}),
        (_RTX_4060_TI, {"digest": "another-kernel-library"}),
    ],
)
def test_a_card_that_is_not_the_raced_one_races_every_h3_video_point(
    monkeypatch, card, name, other
):
    raced, seeded = _h3_video_load(monkeypatch, name, **other)
    assert seeded is None and sorted(raced) == sorted(_H3_ALL)
