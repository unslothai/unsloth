# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Video loads start from the shipped pre-raced CUTLASS verdicts too (CPU, fakes only).

A video load arms no deferred race, so every int8 weight shape without a stored verdict races at load. Seeding only image loads meant a table carrying the
video shapes would still never reach a video-first user. Inside the video backend's load (``video_load_scope``) an
exactly matching table now seeds them; ``PRERACED_VIDEO_ENV=0``, the global kill switch and a load outside the scope
race as before."""

from __future__ import annotations

import logging
import pathlib
import sys

import pytest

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
    SKEY,
    _doc,
    _load,
    _restart,
    _ship,
    card,
)  # noqa: E402

torch = pytest.importorskip("torch")


def _video_load(
    index,
    recs,
    logger = None,
):
    """What the video backend's load does: no ``defer.allow()``, inside ``video_load_scope``."""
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
    # nothing deferred either: a video load runs its first render on the winners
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
    # the global switch is the one that unseeds (``PRERACED_VIDEO_ENV`` only stops new video seeds)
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


# MiniMax-H3 video int8 weight shapes (bias flag last): the 1-row text stream and the 864x480 / 960x544 x 124 frame
# token counts race them at 512 and 4096 rows (16384 on the larger FFN), so a video-first load seeds all five.
_H3_VIDEO = (
    (28672, 5376, False),
    (5376, 14336, False),
    (5376, 5120, True),
    (5376, 7168, False),
    (7168, 5376, False),
)


@pytest.mark.parametrize(
    "name",
    [
        "geforce_rtx_3090_24g_f51609535f.json",
        "geforce_rtx_4090_24g_0a8ba44476.json",
        "l4_24g_a0d8b9ff5f.json",
        "geforce_rtx_4070_super_12g_14c7efa954.json",
        "geforce_rtx_4070_ti_super_16g_d6b2b50fdf.json",
    ],
)
def test_the_tables_carry_the_minimax_h3_video_shapes(name):
    import ast
    import json

    doc = json.loads((pre._DIR / name).read_text(encoding = "utf-8"))
    race = {}
    for skey, hit in doc["race"].items():
        n, k, xs_name, ws_name, bias = ast.literal_eval(skey)
        race[(n, k, bias)] = (xs_name, ws_name, {int(m): v for m, v in hit.items()})
    for shape in _H3_VIDEO:
        assert shape in race, (name, shape)
        xs_name, ws_name, hit = race[shape]
        assert (xs_name, ws_name) == ("torch.float32", "torch.bfloat16"), (name, shape)
        # a decided verdict at every race point: a tile id or None (Triton won), never a skipped / unseen marker
        assert set(hit) == {512, 4096, 16384}, (name, shape)
        assert all(v is None or (type(v) is int and v >= 0) for v in hit.values()), (
            name,
            shape,
            hit,
        )
    assert "extended_h3_video" in doc["source"] or "MiniMax-H3 video" in doc["source"]["note"]
