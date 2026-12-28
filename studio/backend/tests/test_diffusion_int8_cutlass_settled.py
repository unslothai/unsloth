# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_gemm as g8

torch = pytest.importorskip("torch")

from . import _int8_race_code as race_code
from .test_diffusion_int8_cutlass_defer_lost import _call, _clean, _env, _held, _key, _rec  # noqa: E402, F401

(_SMALL, *_), (_LARGE, _NEXT, *_) = cut._SETTLED[(8, 6)]
_TILES = (_SMALL, _LARGE, (256, 128, 64, 64, 64, 64, 5, 5))
_OFF = "UNSLOTH_DIFFUSION_INT8_CUTLASS_SETTLED"


@pytest.fixture
def card(monkeypatch):
    monkeypatch.delenv(_OFF, raising = False)
    g8._CUT_SETTLED.clear()
    table = {
        "ck": {repr(_key()): {"512": None, "4096": 2, "16384": None}}
    }  # an older build's verdict
    raced = _env(monkeypatch, table)
    monkeypatch.setattr(cut, "tiles", lambda fam: _TILES)
    monkeypatch.setattr(cut, "probed_tiles", lambda index: (0, 1, 2))
    monkeypatch.setattr(cut, "has_kernel", lambda *a: True)
    yield raced
    g8._CUT_SETTLED.clear()


def _load(
    *recs,
    image = False,
    triton = True,
):
    recs = list(recs) or [_rec()]
    with defer.allow() if image else contextlib.nullcontext():
        g8._plan_or_defer(0, recs, triton, False)


@pytest.mark.parametrize("image", [True, False])
@pytest.mark.parametrize("triton", [True, False])
def test_every_row_count_runs_the_settled_tile_without_a_race(card, image, triton):
    _load(_rec(), _rec(128, 32), image = image, triton = triton)
    assert not card and not defer.pending(0) and not _held()
    assert g8._cutlass_tile(0, *_call(77)) == 0
    for m in (2048, 4096, 4160, 6000, 16384):
        assert g8._cutlass_tile(0, *_call(m)) == 1, m
        assert g8._cutlass_tile(0, *_call(m, 128)) == 1, m


def test_a_tile_that_fails_its_probe_hands_over_to_the_next(card, monkeypatch):
    monkeypatch.setattr(cut, "tiles", lambda fam: (*_TILES, _NEXT))
    monkeypatch.setattr(cut, "probed_tiles", lambda index: (0, 2, 3))
    _load()
    assert not card
    assert g8._cutlass_tile(0, *_call(4096)) == 3


@pytest.mark.parametrize("image", [True, False])
def test_a_new_row_count_races_nothing(card, monkeypatch, image):
    _load(image = image)
    for name in ("_live_row_race", "_live_race_later"):
        monkeypatch.setattr(g8, name, lambda *a: pytest.fail("raced"))
    # a CPU tensor's device index is None
    g8._CUT_PLAN[None], g8._CUT_FAMILY[None] = g8._CUT_PLAN[0], g8._CUT_FAMILY[0]
    g8._CUT_SETTLED.update({None: g8._CUT_SETTLED[0]} if 0 in g8._CUT_SETTLED else {})
    ran = []
    monkeypatch.setattr(cut, "launch", lambda *a, **k: ran.append(a[6]) or a[0])
    g8._run(*_call(6016))
    assert ran == [1]


@pytest.mark.parametrize("why", ["switch", "forced", "probe", "library", "kernel", "card"])
def test_without_the_settled_tile_the_stored_verdict_serves(card, monkeypatch, why):
    if why == "switch":
        monkeypatch.setenv(_OFF, "0")
    elif why == "forced":
        monkeypatch.setattr(cut, "mode", lambda: "force")
    elif why == "probe":
        monkeypatch.setattr(cut, "probed_tiles", lambda index: (0, 2))
    elif why == "library":
        monkeypatch.setattr(cut, "tiles", lambda fam: (_SMALL, _TILES[2], _TILES[2]))
    elif why == "kernel":
        monkeypatch.setattr(cut, "has_kernel", lambda *a: False)
    else:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    _load()
    assert not card
    assert g8._cutlass_tile(0, *_call(4096)) == 2


def test_the_shipped_tables_of_other_cards_still_match():
    from core.inference import diffusion_int8_cutlass_preraced as pre

    names = set(g8._RACE_SOURCES["diffusion_int8_gemm"]) | set(
        g8._RACE_SOURCES["diffusion_int8_cutlass"]
    )
    assert not names & {"_settle", "settles", "settled_tiles", "settled_entry", "_SETTLED"}
    moved = race_code.moved(g8._code, g8._RACE_SOURCES, race_code.RACE)
    assert not moved, f"{', '.join(moved)}: {race_code.ADVICE}"
    assert {doc["race_code"] for _p, doc in pre.tables().values()} == {g8._sources_digest(None)}


def test_the_stored_step_checks_still_match():
    moved = race_code.moved(g8._code, g8._STEP_SOURCES, race_code.STEP)
    assert not moved, f"{', '.join(moved)}: {race_code.ADVICE}"


def test_an_edit_there_is_named(tmp_path):
    edited = tmp_path / "edited.py"

    def code(path, names):
        source = open(path, encoding = "utf-8").read()
        edited.write_text(source.replace("free, _total = ", "free, _all = "), encoding = "utf-8")
        return g8._code(str(edited), names)

    moved = race_code.moved(code, g8._RACE_SOURCES, race_code.RACE)
    assert [m.partition("=")[0] for m in moved] == ["diffusion_int8_gemm._huge_race_fits"]


@pytest.mark.parametrize("off", [False, True])
def test_the_triton_tile_race_and_the_cublas_check_are_skipped(card, monkeypatch, off):
    if off:
        monkeypatch.setenv(_OFF, "0")
    calls = []
    monkeypatch.setattr(g8, "_stored_probe", lambda index, slot, fn: True)
    monkeypatch.setattr(
        g8, "_unlisted_tile", lambda index: calls.append("race") or g8._FALLBACK_CONFIG
    )
    monkeypatch.setattr(g8, "_stored_latency", lambda *a: None)
    monkeypatch.setattr(g8, "_store_latency", lambda *a: None)
    monkeypatch.setattr(
        g8,
        "_unlisted_latency",
        lambda *a: calls.append("check") or {"fused": 1.0, "stock": 2.0},
    )
    assert g8.unlisted_config(0) == g8._FALLBACK_CONFIG
    assert calls == (["race", "check"] if off else [])
    assert g8.gemm_lost_latency(0) is False


@pytest.fixture
def unplanned(card, monkeypatch):
    """MiniMax-H3 VAE Linears reach the op on shapes no load planned."""
    monkeypatch.setattr(g8, "_stored_probe", lambda index, slot, fn: True)
    assert g8.unlisted_config(0) == g8._FALLBACK_CONFIG
    # a CPU tensor's device index is None
    g8._CUT_PLAN[None], g8._CUT_FAMILY[None] = g8._CUT_PLAN[0], g8._CUT_FAMILY[0]
    g8._CUT_SETTLED[None] = g8._CUT_SETTLED[0]
    ran = []
    monkeypatch.setattr(cut, "launch", lambda *a, **k: ran.append(a[6]) or a[0])
    monkeypatch.setattr(g8, "reference", lambda *a: ran.append("triton") or a[0])
    monkeypatch.setattr(cut, "probed_tiles", lambda index: pytest.fail("probed inside a render"))
    for name in ("_live_row_race", "_live_race_later"):
        monkeypatch.setattr(g8, name, lambda *a: pytest.fail("raced"))
    return ran


def test_a_shape_no_load_planned_runs_the_settled_tile(unplanned):
    for m in (77, 4096, 16384):
        g8._run(*_call(m, 128))
    assert unplanned == [0, 1, 1]


def test_an_unplanned_shape_without_a_kernel_is_asked_once(unplanned, monkeypatch):
    asked = []
    monkeypatch.setattr(cut, "has_kernel", lambda *a: asked.append(a))
    g8._run(*_call(4096))
    g8._run(*_call(4096))
    assert len(asked) == 1 and unplanned == ["triton"] * 2


@pytest.mark.parametrize("why", ["veto", "launch"])
def test_an_unplanned_shape_stays_off_after(unplanned, why):
    if why == "veto":
        g8._CUT_VETOED[None] = {_key()}
    else:
        g8._CUT_PLAN.pop(None)
    g8._run(*_call(4096))
    assert unplanned == ["triton"]


def test_a_plan_asked_under_a_compile_keeps_the_card_settled(card, monkeypatch):
    _load()
    monkeypatch.setattr(g8, "_thread_compiling", lambda: True)
    _load(_rec(128, 32))
    assert g8._CUT_SETTLED[0] == (0, 1)


def test_the_tiles_are_probed_once_per_load(card, monkeypatch):
    # An OOM probe keeps no verdict, so each ask reruns all of it.
    asked = []
    monkeypatch.setattr(cut, "probed_tiles", lambda index: asked.append(index) or (0, 1, 2))
    monkeypatch.setattr(g8, "_cutlass_plan", lambda *a: {})
    _load(*(_rec(64 * i, 32) for i in range(1, 9)))
    assert asked == [0]


@pytest.mark.parametrize("wins", [True, False])
def test_the_native_epilogue_keeps_the_raced_decision(card, monkeypatch, wins):
    raced = (256, 128, 128, 8, 8, 3)
    monkeypatch.setattr(g8, "_stored_probe", lambda index, slot, fn: True)
    monkeypatch.setattr(g8, "_unlisted_tile", lambda index: raced)
    monkeypatch.setattr(g8, "_stored_latency", lambda *a: (wins, {"fused": 1.0, "stock": 1.0}))
    monkeypatch.setattr(g8, "_UNLISTED_CARDS", {0})
    assert g8.native_config(0) == (raced if wins else None)
    assert g8._DEVICE_CFG[0] == g8._FALLBACK_CONFIG and not g8.gemm_lost_latency(0)


def test_the_native_epilogue_launches_the_tile_it_probed(monkeypatch):
    from core.inference import diffusion_native_w8a8_cuda as native

    raced = (256, 128, 128, 8, 8, 3)
    monkeypatch.setattr(g8, "_UNLISTED_CARDS", {0})
    monkeypatch.setitem(g8._DEVICE_CFG, 0, g8._FALLBACK_CONFIG)
    monkeypatch.setitem(native._STATE["gemm"], 0, True)
    monkeypatch.setitem(native._STATE["gemm_cfg"], 0, raced)
    assert native._gemm_tile(0, 4096, 4096, 4096) == raced
