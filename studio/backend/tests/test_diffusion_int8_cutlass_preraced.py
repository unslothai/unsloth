# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Pre-raced CUTLASS INT8 verdicts shipped per card model and build (CPU, fakes only).

A fresh install raced nothing yet, so its first renders ran the Triton kernel until the deferred race had run (an RTX
3090 FLUX.3 Klein first session paid ~4% end to end). An exactly matching shipped table now seeds the card's race
cache; a mismatch, a local verdict, a stored veto and the kill switch keep today's behaviour."""

from __future__ import annotations

import ast
import json
import logging
import pathlib
import re
import sys

import pytest

from core.inference import diffusion_int8_cutlass as cut
from core.inference import diffusion_int8_cutlass_defer as defer
from core.inference import diffusion_int8_cutlass_preraced as pre
from core.inference import diffusion_int8_gemm as g8
from utils import wheel_utils

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_diffusion_int8_cutlass_defer import (  # noqa: F401 - the shared fixture resets the race state
    _call,
    _clean,
    _cut_dicts,
    _env,
    _key,
    _rec,
    _wait_state,
)  # noqa: E402

torch = pytest.importorskip("torch")

CKEY = (
    "NVIDIA GeForce RTX 3090|8.6|power_w=350|driver=580.95.05|2.9.1+cu128|12.8|3.5.1|||sustained=True|paired=True"
    "|cutlass=auto|quick=True|fill_ties=True|today=(64, 128)+()+fix=1|abc123"
)
SKEY = repr(g8._cut_key(64, 32, torch.float32, torch.bfloat16, False))
SKEY2 = repr(g8._cut_key(96, 32, torch.float32, torch.bfloat16, False))
SEED_HIT = {"512": None, "4224": 8, "16384": 2}


def _doc(
    key,
    race = None,
    rows = None,
):
    race = race if race is not None else {SKEY: dict(SEED_HIT)}
    return {
        "format": 1,
        "key": key,
        "card": {"name": "NVIDIA GeForce RTX 3090", "power_w": "350"},
        "race": race,
        "rows": rows if rows is not None else {s: [4224] for s in race},
    }


@pytest.fixture
def card(monkeypatch, tmp_path):
    """A 24 GiB card whose race cache key is ``CKEY``, and a shipped-table dir under ``tmp_path``."""
    monkeypatch.delenv(pre.PRERACED_ENV, raising = False)
    monkeypatch.setattr(pre, "_DIR", tmp_path)
    monkeypatch.setattr(pre, "_mem_gib", lambda index: 24)
    pre.tables.cache_clear()
    yield tmp_path
    pre.tables.cache_clear()


def _ship(path, *docs):
    for i, doc in enumerate(docs):
        (path / f"t{i}.json").write_text(json.dumps(doc), encoding = "utf-8")
    pre.tables.cache_clear()


def _image_load(
    index,
    recs,
    logger = None,
):
    g8._CUT_TRITON_ON[index] = True
    with defer.allow():
        return g8._plan_or_defer(index, recs, True, False, logger)


def _load(
    monkeypatch,
    table,
    stored = (1, 2, 8),
):
    raced = _env(monkeypatch, table, stored = stored)
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: CKEY)
    return raced


def test_seed_key_drops_the_per_unit_fields_and_adds_memory():
    key = pre.seed_key(CKEY, 24)
    assert key.startswith("NVIDIA GeForce RTX 3090|8.6|mem_gib=24|2.9.1+cu128|12.8|3.5.1|")
    assert "power_w=" not in key and "driver=" not in key and key.endswith("|abc123")
    # every other field of the race cache key stays: another build or switch is another key
    assert pre.seed_key(CKEY.replace("2.9.1", "2.9.0"), 24) != key
    assert pre.seed_key(CKEY.replace("quick=True", "quick=False"), 24) != key
    assert pre.seed_key(CKEY + "|paired_rows", 24) != key


@pytest.mark.parametrize(
    "mib, gib",
    [
        (24217, 24),
        (23767, 24),
        (22563, 24),
        (15095, 16),
        (24576, 24),
        (16380, 16),
        (15360, 16),
        (40536, 40),
        (81050, 80),
        (8188, 8),
    ],
)
def test_memory_reads_as_the_even_gib_label(mib, gib):
    """CUDA reports under the label (an L4 sold as 24 GB reads ~22 GiB, a T4 ~14.7): one model keeps one key."""
    assert pre.mem_gib(mib * 2**20) == gib


def test_an_exact_match_serves_the_shipped_winners_from_the_first_image(monkeypatch, card, caplog):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    raced = _load(monkeypatch, table)
    with caplog.at_level(logging.INFO):
        plan = _image_load(0, [_rec()], logger = logging.getLogger("t"))
    # nothing races and nothing defers: the first render already runs the 4224-row winner
    assert raced == [] and plan[_key()] == {512: None, 4224: 8, 16384: 2}
    assert defer.status()["state"] == "none" and not g8._CUT_DEFER_KEYS
    assert g8._cutlass_tile(0, *_call(4176)) == 8
    assert table[CKEY] == {SKEY: SEED_HIT} and table[CKEY + "|rows"] == {SKEY: [4224]}
    assert table[pre.provenance_key(CKEY)]["race"] == {SKEY: SEED_HIT}
    assert "pre-raced" in caplog.text


@pytest.mark.parametrize("off", ["defer", "step_check", "video"])
def test_loads_without_the_whole_step_check_are_not_seeded(monkeypatch, card, off):
    """Only image loads that confirm the shipped winners on the card are seeded: a load-time race (DEFER=0, a video
    load) or a load with the whole-step check off races as before."""
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    raced = _load(monkeypatch, table)
    if off == "defer":
        monkeypatch.setenv(defer.DEFER_ENV, "0")
    if off == "step_check":
        monkeypatch.setenv(cut.STEP_CHECK_ENV, "0")
    if off == "video":
        g8._plan_or_defer(0, [_rec()], True, False)  # no defer.allow(): no render hooks
    else:
        _image_load(0, [_rec()])
    assert pre.provenance_key(CKEY) not in table
    assert raced or defer.status()["state"] == "pending"


@pytest.mark.parametrize(
    "power, seeded", [("350", True), ("330", True), ("300", False), ("", False)]
)
def test_a_power_capped_card_races_itself(monkeypatch, card, power, seeded):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    raced = _load(monkeypatch, table)
    monkeypatch.setattr(
        g8, "_cut_cache_key", lambda index: CKEY.replace("power_w=350", f"power_w={power}")
    )
    plan = _image_load(0, [_rec()])
    assert (raced == [] and plan.get(_key()) == {512: None, 4224: 8, 16384: 2}) is seeded
    assert (defer.status()["state"] == "pending") is not seeded


@pytest.mark.parametrize(
    "other",
    ["memory", "torch", "race_code", "capability", "malformed", "two_files_claim_it"],
)
def test_a_mismatch_races_as_before(monkeypatch, card, other):
    key = pre.seed_key(CKEY, 24)
    docs = {
        "memory": [_doc(pre.seed_key(CKEY, 12))],
        "torch": [_doc(key.replace("2.9.1+cu128", "2.9.0+cu128"))],
        "race_code": [_doc(key.replace("abc123", "abc124"))],
        "capability": [_doc(key.replace("|8.6|", "|8.9|"))],
        "malformed": [dict(_doc(key), race = {SKEY: {"512": "fast"}})],
        "two_files_claim_it": [_doc(key), _doc(key, race = {SKEY: {"512": None, "4224": 1}})],
    }[other]
    _ship(card, *docs)
    table: dict = {}
    raced = _load(monkeypatch, table)
    plan = _image_load(0, [_rec()])
    # base behaviour: the shape runs the Triton kernel and its race is deferred past the first image
    assert raced == [] and plan == {} and defer.status()["state"] == "pending"
    assert CKEY not in table
    defer.render_begin()
    g8._defer_note_rows(0, *_call(4176))
    defer.render_end()
    _wait_state("done")
    assert raced == [(64, 512, False), (64, 4224, False)]


def test_a_local_verdict_wins_over_the_shipped_one(monkeypatch, card):
    """A shape this card has an entry for keeps it (complete or partial); only shapes it lacks are seeded."""
    local = {"512": None, "4224": 1, "16384": 2}
    _ship(card, _doc(pre.seed_key(CKEY, 24), race = {SKEY: dict(SEED_HIT), SKEY2: dict(SEED_HIT)}))
    table = {CKEY: {SKEY: dict(local)}, CKEY + "|rows": {SKEY: [4224]}}
    raced = _load(monkeypatch, table)
    plan = _image_load(0, [_rec(), _rec(96, 32)])
    assert raced == []
    assert plan[_key()] == {512: None, 4224: 1, 16384: 2}  # the card's own race
    assert plan[_key(96, 32)] == {512: None, 4224: 8, 16384: 2}  # the shipped one
    assert table[CKEY][SKEY] == local
    assert list(table[pre.provenance_key(CKEY)]["race"]) == [SKEY2]


def test_a_partial_local_entry_is_never_filled_from_the_table(monkeypatch, card):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table = {CKEY: {SKEY: {"512": None}}}
    _load(monkeypatch, table)
    plan = _image_load(0, [_rec()])
    assert plan == {} and defer.status()["state"] == "pending"
    assert table[CKEY][SKEY] == {"512": None}


@pytest.mark.parametrize("how", ["step", "render"])
def test_a_stored_veto_still_sends_the_shipped_tiles_back(monkeypatch, card, how):
    """A stored sustained whole-step veto, or a render-check veto of this load's placement, wins over the seeded
    winners."""
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    veto = {"keep": False, "shapes": [SKEY], "tiles": [[SKEY, 4224, 8]]}
    sig = "sig"
    if how == "render":
        veto.update(render_s = [2.8, 2.9], rc = g8._render_digest(), place = "streaming")
        sig = g8._render_sig(sig, "streaming")
    table = {f"{CKEY}|step={g8._step_digest()}": {"sigs": {sig: veto}}}
    raced = _load(monkeypatch, table)
    _image_load(0, [_rec()])
    if how == "render":
        g8.note_placement("streaming", indices = [0])  # diffusion.py, before the first image
    assert raced == [] and g8._CUT_STEP[0]["how"] == "stored"
    assert g8._cutlass_tile(0, *_call(4176)) is None  # back on the Triton kernel at 4224 rows
    # the table never writes the step / render-check verdicts
    assert table[f"{CKEY}|step={g8._step_digest()}"] == {"sigs": {sig: veto}}


def test_the_kill_switch_races_and_drops_unchanged_seeds(monkeypatch, card):
    _ship(card, _doc(pre.seed_key(CKEY, 24), race = {SKEY: dict(SEED_HIT), SKEY2: dict(SEED_HIT)}))
    table: dict = {}
    _load(monkeypatch, table)
    _image_load(0, [_rec()])
    assert set(table[CKEY]) == {SKEY, SKEY2}
    # the card later re-raced one seeded shape: that entry is its own now
    table[CKEY][SKEY2] = {"512": None, "4224": 1, "16384": None}
    g8._CUT_PRERACED.clear()
    g8._CUT_PLAN.clear()
    g8._CUT_DONE.clear()
    defer._reset_for_tests()
    monkeypatch.setenv(pre.PRERACED_ENV, "0")
    plan = _image_load(0, [_rec()])
    assert plan == {} and defer.status()["state"] == "pending"
    # point by point: the re-raced points stay, the 512-row point still reading as seeded goes (and races again)
    assert table[CKEY] == {SKEY2: {"4224": 1, "16384": None}}
    assert SKEY not in table[CKEY + "|rows"] and table[CKEY + "|rows"][SKEY2] == [4224]
    assert pre.provenance_key(CKEY) not in table


def _restart(monkeypatch, kill = False):
    """A new process on the same card and cache file."""
    for d in _cut_dicts():
        d.clear()
    defer._reset_for_tests()
    if kill:
        monkeypatch.setenv(pre.PRERACED_ENV, "0")


def test_the_kill_switch_drops_seeds_after_a_lent_bucket_and_a_row_reorder(monkeypatch, card):
    """Serving a nearby row bucket from a seeded point, a live race of a new bucket and the rows record reordering
    do not make a seeded shape the card's own."""
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    _load(monkeypatch, table)
    _image_load(0, [_rec()])
    table[CKEY][SKEY]["4160"] = 8  # lent by the 4224-row point
    table[CKEY + "|inherited"] = {SKEY: {"4160": 4224}}
    table[CKEY][SKEY]["4608"] = 1  # a live race of a new bucket
    table[CKEY + "|rows"][SKEY] = [4224]
    _restart(monkeypatch, kill = True)
    plan = _image_load(0, [_rec()])
    assert plan == {} and defer.status()["state"] == "pending"
    # the seeded points and the bucket lent from one go; the live-raced bucket is the card's own
    assert table[CKEY][SKEY] == {"4608": 1} and SKEY not in table[CKEY + "|inherited"]
    assert pre.provenance_key(CKEY) not in table


def test_the_kill_switch_takes_effect_in_process(monkeypatch, card):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    _load(monkeypatch, table)
    _image_load(0, [_rec()])
    assert SKEY in table[CKEY]
    monkeypatch.setenv(pre.PRERACED_ENV, "0")
    # a reload in this process: the card's plan survives the swap reset, as in ``_swap_on``
    defer._reset_for_tests()
    g8._step_reset(0)
    assert _image_load(0, [_rec()]) == {} and SKEY not in table[CKEY]
    assert g8._cutlass_tile(0, *_call(4176)) is None


def test_the_kill_switch_takes_effect_after_an_unseeded_video_load(monkeypatch, card):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    _load(monkeypatch, table)
    _image_load(0, [_rec()])
    _restart(monkeypatch)
    g8._plan_or_defer(0, [_rec()], True, False)  # a video load in the new process: nothing to seed
    monkeypatch.setenv(pre.PRERACED_ENV, "0")
    g8._CUT_PLAN.clear()
    g8._CUT_DONE.clear()
    defer._reset_for_tests()
    _image_load(0, [_rec()])
    assert SKEY not in table[CKEY] and pre.provenance_key(CKEY) not in table


def test_the_provenance_record_stays_clear_of_the_cache_trim(monkeypatch, card):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    _load(monkeypatch, table)
    _image_load(0, [_rec()])
    monkeypatch.setattr(g8, "_CUT_CACHE_MAX", 8)
    table.update({f"other|{i}": {} for i in range(5)})
    _restart(monkeypatch)
    _image_load(0, [_rec()])
    # moved past every key written since, as the race entry itself is on each write
    order = list(table)
    assert order.index(pre.provenance_key(CKEY)) > order.index("other|4")


def test_export_skips_a_seeded_shape_after_a_lent_bucket(monkeypatch):
    table = {
        CKEY: {SKEY: dict(SEED_HIT, **{"4160": 8})},
        CKEY + "|rows": {SKEY: [4224, 4160]},
        CKEY + "|inherited": {SKEY: {"4160": 4224}},
        pre.provenance_key(CKEY): {"race": {SKEY: dict(SEED_HIT)}, "rows": {SKEY: [4224]}},
    }
    assert pre.export(table, 24) == []


def test_a_row_bucket_without_a_verdict_is_not_shippable():
    doc = _doc(pre.seed_key(CKEY, 24), rows = {SKEY: [4224, 4608]})
    assert not pre._valid(doc)


def test_export_ships_raced_points_only(monkeypatch):
    table = {
        CKEY: {SKEY: {"512": None, "4224": 8, "4608": 8, "16384": "unseen"}, SKEY2: dict(SEED_HIT)},
        CKEY + "|rows": {SKEY: [4224, 4608], SKEY2: [4224]},
        CKEY + "|inherited": {SKEY: {"4608": 4224}},
        pre.provenance_key(CKEY): {"race": {SKEY2: dict(SEED_HIT)}, "rows": {}},
        f"{CKEY}|step=x": {"sigs": {}},
        "clock|x": {"stable": True},
    }
    (doc,) = pre.export(table, 24, {"note": "t"})
    assert doc["key"] == pre.seed_key(CKEY, 24)
    assert doc["card"] == {
        "name": "NVIDIA GeForce RTX 3090",
        "capability": "8.6",
        "mem_gib": 24,
        "power_w": "350",
        "driver": "580.95.05",
    }
    # a lent bucket and a shape the card was seeded with (never raced here) stay out
    assert doc["race"] == {SKEY: {"512": None, "4224": 8, "16384": "unseen"}}
    # the lent bucket's row goes too: a fresh card would race the shape for it
    assert doc["rows"] == {SKEY: [4224]}
    assert doc["race_code"] == g8._sources_digest(None) and doc["key_code"] == pre.key_code()
    assert pre._valid(doc) and pre.stale_reasons(doc) == []


def _shipped_from(path):
    return [(p, json.loads(p.read_text(encoding = "utf-8"))) for p in sorted(path.glob("*.json"))]


def _shipped():
    return _shipped_from(pre._DIR)


def test_shipped_tables_load_and_are_packaged():
    pre.tables.cache_clear()
    files = _shipped()
    assert files, "no shipped table"
    for path, doc in files:
        assert pre._valid(doc), path.name
        fields = doc["key"].split("|")
        # the key names the card the file says it is, and the file name is that key's
        assert fields[:3] == [
            doc["card"]["name"],
            doc["card"]["capability"],
            f"mem_gib={doc['card']['mem_gib']}",
        ], path.name
        assert path.name == pre.file_name(doc), path.name
        assert not any(f.startswith(pre._LOCAL_FIELDS) for f in fields), path.name
    assert len(pre.tables()) == len(files)
    root = pathlib.Path(pre.__file__).resolve().parents[4]
    assert '"backend/core/inference/int8_cutlass_preraced/*.json"' in (
        root / "pyproject.toml"
    ).read_text(encoding = "utf-8")


def test_the_seed_module_stays_out_of_the_race_key():
    """Adding the table must not re-race every card that upgrades: the race digest covers none of it."""
    names = {n for ns in g8._RACE_SOURCES.values() for n in ns}
    assert "_plan_or_defer" not in names and "seed" not in names
    assert "diffusion_int8_cutlass_preraced" not in g8._RACE_SOURCES


def test_shipped_tables_match_this_race_code_and_tiles():
    """A race code edit (``_RACE_SOURCES``) or an arch tile table edit re-races every card and makes each shipped
    table dead weight that no card matches. Re-export the tables from a card that raced on the new code, or drop them."""
    for path, doc in _shipped():
        assert pre.stale_reasons(doc) == [], f"{path.name}: re-export or drop it"


@pytest.mark.parametrize("edit", ["race_code", "tiles", "key_code", "env", "library"])
def test_the_staleness_guard_catches_an_edit(monkeypatch, edit):
    key = pre.seed_key(
        CKEY.replace("|8.6|", "|8.9|").replace("today=(64, 128)+()", "today=X+()"), 24
    )
    doc = dict(
        _doc(key),
        race_code = g8._sources_digest(None),
        key_code = pre.key_code(),
        library = wheel_utils.I8GEMM_VERSION,
    )
    want = g8._ARCH_CONFIG[(8, 9)]
    doc["key"] = doc["key"].replace("today=X", f"today={want}")
    assert pre.stale_reasons(doc) == []
    if edit == "race_code":
        monkeypatch.setattr(g8, "_RACE_FORMAT", g8._RACE_FORMAT + 1)
        g8._sources_digest.cache_clear()
    elif edit == "tiles":
        monkeypatch.setitem(g8._ARCH_CONFIG, (8, 9), (128, 64, 64, 4, 4, 2))
    elif edit == "key_code":
        monkeypatch.setattr(pre, "key_code", lambda: "edited")
    elif edit == "library":
        monkeypatch.setattr(wheel_utils, "I8GEMM_VERSION", "9.9.9")
    else:
        # an env switch on the checking host must not hide a tile edit
        monkeypatch.setenv(g8.INT8_GEMM_ENV, "0")
        monkeypatch.setitem(g8._ARCH_CONFIG, (8, 9), (128, 64, 64, 4, 4, 2))
    try:
        assert pre.stale_reasons(doc)
    finally:
        g8._sources_digest.cache_clear()


def test_the_kill_switch_drops_seeds_after_the_card_raced_the_16384_row_point(monkeypatch, card):
    """The shipped tables carry an unseen 16384-row point; the card racing it keeps that point only."""
    _ship(
        card, _doc(pre.seed_key(CKEY, 24), race = {SKEY: {"512": None, "4224": 8, "16384": "unseen"}})
    )
    table: dict = {}
    _load(monkeypatch, table)
    _image_load(0, [_rec()])
    table[CKEY][SKEY]["16384"] = 2
    (doc,) = pre.export(table, 24) or [None]
    assert (
        doc is None
    )  # nothing raced here but the 16384-row point: no first point, nothing to ship
    _restart(monkeypatch, kill = True)
    _image_load(0, [_rec()])
    assert table[CKEY][SKEY] == {"16384": 2}


def test_the_kill_switch_applies_on_a_video_load(monkeypatch, card):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    raced = _load(monkeypatch, table)
    _image_load(0, [_rec()])
    _restart(monkeypatch, kill = True)
    g8._plan_or_defer(0, [_rec()], True, False)  # a video load races at load
    assert SKEY not in table[CKEY] or table[CKEY][SKEY] != SEED_HIT
    assert raced  # raced here, not served from the table


def test_a_marker_row_bucket_is_not_shippable():
    doc = _doc(
        pre.seed_key(CKEY, 24),
        race = {SKEY: {"512": None, "4224": 8, "16384": "unseen"}},
        rows = {SKEY: [4224, 16384]},
    )
    assert not pre._valid(doc)


@pytest.mark.parametrize("power", ["", "inf", "nan", "0"])
def test_a_table_without_a_finite_power_limit_is_not_shippable(power):
    doc = _doc(pre.seed_key(CKEY, 24))
    doc["card"]["power_w"] = power
    assert not pre._valid(doc)


@pytest.mark.parametrize("card_field", ["not-a-dict", [450], 1, {"power_w": True}])
def test_a_malformed_table_never_hides_the_good_ones(card, card_field):
    bad = _doc(pre.seed_key(CKEY, 12))
    bad["card"] = card_field
    (card / "a_bad.json").write_text(json.dumps(bad), encoding = "utf-8")
    (card / "z_good.json").write_text(json.dumps(_doc(pre.seed_key(CKEY, 24))), encoding = "utf-8")
    pre.tables.cache_clear()
    assert list(pre.tables()) == [pre.seed_key(CKEY, 24)]


def test_export_drops_a_table_without_a_power_limit():
    table = {CKEY.replace("power_w=350", "power_w="): {SKEY: dict(SEED_HIT)}}
    assert pre.export(table, 24) == []


def test_the_kill_switch_drops_a_chain_of_lent_buckets(monkeypatch, card):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    _load(monkeypatch, table)
    _image_load(0, [_rec()])
    table[CKEY][SKEY].update({"4800": 8, "5504": 8})
    table[CKEY + "|inherited"] = {SKEY: {"4800": 4224, "5504": 4800}}
    _restart(monkeypatch, kill = True)
    _image_load(0, [_rec()])
    assert SKEY not in table[CKEY] and SKEY not in table[CKEY + "|inherited"]


def test_the_kill_switch_forgets_the_seeded_plan_on_every_card_of_the_key(monkeypatch, card):
    """Two cards of one model share the race cache key: the switch drops the seeded plan on both, not only the first."""
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    table: dict = {}
    _load(monkeypatch, table)
    _image_load(0, [_rec()])
    # cuda:1 planned the same shape from the seeded entry
    g8._CUT_CKEY[1] = CKEY
    g8._CUT_PLAN[1] = {_key(): dict(g8._CUT_PLAN[0][_key()])}
    monkeypatch.setenv(pre.PRERACED_ENV, "0")
    defer._reset_for_tests()
    g8._step_reset(0)
    _image_load(0, [_rec()])
    assert SKEY not in table[CKEY]
    assert _key() not in g8._CUT_PLAN.get(0, {}) and _key() not in g8._CUT_PLAN[1]


@pytest.mark.parametrize(
    "hit, rows",
    [
        # raced only at a row bucket whose row record was lent: a fresh card asks the 4096-row point
        ({"512": None, "4224": 8, "16384": 2}, [4160]),
        # raced with the huge race off: a default card asks the 16384-row point
        ({"512": None, "4224": 8}, [4224]),
    ],
)
def test_export_skips_a_shape_a_fresh_card_would_race(hit, rows):
    table = {
        CKEY: {SKEY: dict(hit, **{"4160": 8})},
        CKEY + "|rows": {SKEY: rows},
        CKEY + "|inherited": {SKEY: {"4160": 4224}},
    }
    assert pre.export(table, 24) == []


def test_the_exporter_writes_nothing_when_it_refuses(tmp_path):
    """Two entries of one build (another driver) give one table: refused, and no file is written."""
    other = CKEY.replace("driver=580.95.05", "driver=590.1")
    raced = {"512": None, "4224": 8, "16384": "unseen"}
    table = {
        CKEY: {SKEY: dict(raced)},
        CKEY + "|rows": {SKEY: [4224]},
        other: {SKEY: dict(raced)},
        other + "|rows": {SKEY: [4224]},
    }
    src = tmp_path / "race.json"
    src.write_text(json.dumps(table), encoding = "utf-8")
    out = tmp_path / "out"
    assert pre._main([str(src), "--mem-gib", "24", "--out", str(out), "--force"]) == 2
    assert list(out.glob("*.json")) == []


def test_the_table_file_name_is_a_plain_file_name():
    doc = {"card": {"name": "NVIDIA A100-SXM4/80GB: x", "mem_gib": 80}, "key": "k"}
    name = pre.file_name(doc)
    assert "/" not in name and ":" not in name and name.startswith("a100-sxm4_80gb_x_80g_")


def test_export_keeps_a_shape_triton_won_at_16384_rows():
    """A None verdict is Triton winning the point, a real verdict a fresh card reads back."""
    hit = {"512": None, "4224": 8, "16384": None}
    table = {CKEY: {SKEY: dict(hit)}, CKEY + "|rows": {SKEY: [4224]}}
    (doc,) = pre.export(table, 24)
    assert doc["race"] == {SKEY: hit} and doc["rows"] == {SKEY: [4224]}


@pytest.mark.parametrize("mem", ["23", "0", "-2"])
def test_the_exporter_refuses_a_memory_no_card_reads(tmp_path, mem):
    src = tmp_path / "race.json"
    src.write_text(json.dumps({CKEY: {SKEY: dict(SEED_HIT)}}), encoding = "utf-8")
    with pytest.raises(SystemExit):
        pre._main([str(src), "--mem-gib", mem, "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


SHIPPED_DIR = pre._DIR


@pytest.mark.parametrize("name", [p.name for p in sorted(SHIPPED_DIR.glob("*.json"))])
def test_each_shipped_table_seeds_the_card_it_was_raced_on(monkeypatch, card, name):
    doc = json.loads((SHIPPED_DIR / name).read_text(encoding = "utf-8"))
    c = doc["card"]
    f = doc["key"].split("|")
    ckey = "|".join(f[:2] + [f"power_w={c['power_w']}", f"driver={c['driver']}"] + f[3:])
    assert pre.seed_key(ckey, c["mem_gib"]) == doc["key"]
    monkeypatch.setattr(pre, "_DIR", SHIPPED_DIR)
    monkeypatch.setattr(pre, "_mem_gib", lambda index: c["mem_gib"])
    pre.tables.cache_clear()
    table: dict = {}
    _env(monkeypatch, table)
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: ckey)
    assert pre.seed(0, image_load = True) == len(doc["race"])
    assert table[ckey] == doc["race"] and table[pre.provenance_key(ckey)]["table"] == name


class _ShippedW:
    """Zero-stride int8 weight of a shipped shape: a 27648 x 3072 shape costs no memory."""

    def __init__(self, n, k, ws_dtype):
        self.qdata = torch.zeros((), dtype = torch.int8).expand(n, k)
        self.scale = torch.ones((), dtype = ws_dtype).expand(n, 1)


@pytest.mark.parametrize("name", [p.name for p in sorted(SHIPPED_DIR.glob("*.json"))])
def test_each_shipped_shape_serves_its_first_image_without_a_race(monkeypatch, card, name):
    doc = json.loads((SHIPPED_DIR / name).read_text(encoding = "utf-8"))
    c = doc["card"]
    f = doc["key"].split("|")
    ckey = "|".join(f[:2] + [f"power_w={c['power_w']}", f"driver={c['driver']}"] + f[3:])
    monkeypatch.setattr(pre, "_DIR", SHIPPED_DIR)
    monkeypatch.setattr(pre, "_mem_gib", lambda index: c["mem_gib"])
    pre.tables.cache_clear()
    table: dict = {}
    tiles = tuple(
        sorted(
            {v for hit in doc["race"].values() for v in hit.values() if type(v) is int} | {1, 2, 8}
        )
    )
    raced = _load(monkeypatch, table, stored = tiles)
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: ckey)
    monkeypatch.setattr(cut, "probed_tiles", lambda index: tiles)
    recs, keys = [], {}
    for skey in doc["race"]:
        n, k, xs_name, ws_name, bias = ast.literal_eval(skey)
        assert xs_name == "torch.float32"
        ws_dtype = getattr(torch, ws_name.split(".")[1])
        b = torch.zeros((), dtype = torch.bfloat16).expand(n) if bias else None
        recs.append(
            (type("M", (), {"bias": b})(), ("v2", None, None, _ShippedW(n, k, ws_dtype), True))
        )
        keys[skey] = g8._cut_key(n, k, torch.float32, ws_dtype, bias)
        assert repr(keys[skey]) == skey
    plan = _image_load(0, recs)
    assert raced == [], f"{name}: raced {raced}"
    assert defer.status()["state"] == "none" and not g8._CUT_DEFER_KEYS, g8._CUT_DEFER_KEYS
    for skey, hit in doc["race"].items():
        entry = plan[keys[skey]]
        rows = doc["rows"].get(skey, [])
        large = cut.large_points(rows or None)
        for b in rows:
            if b >= cut._HUGE_M:
                continue
            if b in large:
                assert entry[b] == hit[str(b)], (name, skey, b)
            else:
                assert cut.decided_point(b, entry) is not None, (name, skey, b)
        assert entry[min(cut._RACE_M)] == hit[str(min(cut._RACE_M))]


ROOT = pathlib.Path(pre.__file__).resolve().parents[4]
_INSTALLER_SPECS = {
    "install.sh": r'^_CU130_NEW_INSTALL_TORCH="torch>=(\d+\.\d+)\.(\d+),<(\d+\.\d+)\.0"$',
    "install.ps1": r'^\s*\$script:Cu130NewInstallTorchSpec = "torch>=(\d+\.\d+)\.(\d+),<(\d+\.\d+)\.0"$',
}


def _locked_triton():
    """torch minor -> the Triton it installs, read from Studio's cu130 engine locks."""
    out = {}
    for lock in (ROOT / "studio/backend/requirements/engines").glob("*-linux-cu130*.txt"):
        text = lock.read_text(encoding = "utf-8")
        got = [
            re.search(rf"^{p}==(\d+\.\d+)(\S*)", text, re.MULTILINE) for p in ("torch", "triton")
        ]
        if all(got):
            out[got[0].group(1)] = got[1].group(1) + got[1].group(2)
    return out


def _new_install_builds(installer):
    """(torch, Triton) of every release the installer's CUDA 13.0 route can give a new home: its floor, and a later
    patch release of each minor in its window (the installer takes the newest)."""
    text = (ROOT / installer).read_text(encoding = "utf-8")
    found = re.findall(_INSTALLER_SPECS[installer], text, re.MULTILINE)
    assert (
        len(found) == 1
    ), f"{installer}: the new-install torch spec moved or changed shape: {found}"
    floor, patch, ceiling = found[0]
    major, lo = map(int, floor.split("."))
    top, hi = map(int, ceiling.split("."))
    assert top == major and hi > lo, f"{installer}: {found[0]}"
    triton = _locked_triton()
    out = []
    for torch_mm in [f"{major}.{m}" for m in range(lo, hi)]:
        assert torch_mm in triton, f"{installer} installs torch {torch_mm}, no engine lock names it"
        out += [(f"{torch_mm}.99+cu130", triton[torch_mm])]
    return [(f"{floor}.{patch}+cu130", triton[floor])] + out


def _card_key(doc, torch_version, triton_version, fix):
    """The race cache key of ``doc``'s card on another torch / Triton build."""
    c = doc["card"]
    f = doc["key"].split("|")
    f[3:6] = [torch_version, "13.0", triton_version]
    f = [x.rsplit("+fix=", 1)[0] + f"+fix={fix}" if x.startswith("today=") else x for x in f]
    return "|".join(f[:2] + [f"power_w={c['power_w']}", f"driver={c['driver']}"] + f[3:])


def _seed_shipped(monkeypatch, doc, ckey):
    monkeypatch.setattr(pre, "_DIR", SHIPPED_DIR)
    monkeypatch.setattr(pre, "_mem_gib", lambda index: doc["card"]["mem_gib"])
    pre.tables.cache_clear()
    g8._CUT_PRERACED.clear()
    table: dict = {}
    _env(monkeypatch, table)
    monkeypatch.setattr(g8, "_cut_cache_key", lambda index: ckey)
    return pre.seed(0, image_load = True), table


@pytest.mark.parametrize("installer", sorted(_INSTALLER_SPECS))
def test_every_shipped_card_has_a_table_for_the_torch_new_installs_get(
    monkeypatch, card, installer
):
    """A new default torch orphans every table without an error: the first session races again. Race the cards on the
    new build and ship those tables, or list the build in ``_SAME_KERNELS`` once a card showed the ranking holds."""
    docs = {tuple(d["key"].split("|")[:3]): d for _, d in _shipped_from(SHIPPED_DIR)}
    assert docs
    for torch_version, triton_version in _new_install_builds(installer):
        # the sm_8x prefetch fix installs from Triton 3.8 on
        fix = tuple(map(int, triton_version.split(".")[:2])) >= (3, 8)
        for who, doc in docs.items():
            ckey = _card_key(doc, torch_version, triton_version, fix)
            n, _ = _seed_shipped(monkeypatch, doc, ckey)
            assert n, (
                f"{installer} gives new homes torch {torch_version} with Triton {triton_version}: "
                f"no pre-raced table matches {who} there"
            )


@pytest.mark.parametrize("torch_version", ["2.14.0+cu130", "2.14.1+cu130"])
@pytest.mark.parametrize("name", [p.name for p in sorted(SHIPPED_DIR.glob("*.json"))])
def test_a_table_seeds_a_build_that_races_the_same_kernels(monkeypatch, card, name, torch_version):
    doc = json.loads((SHIPPED_DIR / name).read_text(encoding = "utf-8"))
    ckey = _card_key(doc, torch_version, "3.8.0", True)
    # the card's own table for this build when one ships, else the one raced on 2.13.0
    keys = [ckey, _card_key(doc, "2.13.0+cu130", "3.7.1", False)]
    docs = {d["key"]: d for _, d in _shipped_from(SHIPPED_DIR)}
    doc = next(
        docs[k] for k in (pre.seed_key(c, doc["card"]["mem_gib"]) for c in keys) if k in docs
    )
    n, table = _seed_shipped(monkeypatch, doc, ckey)
    # stored under this build's own key: the card's step check, its vetoes and the kill switch work as on any seed
    assert n == len(doc["race"]) and table[ckey] == doc["race"]
    assert set(table) == {ckey, g8._rows_cache_key(ckey), pre.provenance_key(ckey)}
    monkeypatch.setenv(pre.PRERACED_ENV, "0")
    assert pre.seed(0, image_load = True) == 0 and not table.get(ckey)


@pytest.mark.parametrize(
    "torch_version, triton_version, fix, edit",
    [
        ("2.15.0+cu130", "3.8.0", True, None),
        ("2.14.1+cu130", "3.9.0", True, None),
        ("2.14.1+cu130", "3.8.0", False, None),
        ("2.14.1+cu132", "3.8.0", True, None),
        ("2.14.1", "3.8.0", True, None),
        ("2.14.0.dev20260801+cu130", "3.8.0", True, None),
        ("2.14.1+cu130", "3.8.0", True, ("|9c9621df2de3f0f72149", "|another_library_or_race_code")),
        ("2.14.1+cu130", "3.8.0", True, ("|13.0|", "|13.2|")),
        ("2.14.1+cu130", "3.8.0", True, ("quick=True", "quick=False")),
        ("2.14.1+cu130", "3.8.0", True, ("(256, 128, 128, 8, 8, 3)", "(256, 64, 128, 8, 8, 3)")),
        ("2.14.1+cu130", "3.8.0", True, ("RTX 4090", "RTX 4080")),
    ],
)
def test_any_other_difference_still_races(
    monkeypatch, card, torch_version, triton_version, fix, edit
):
    doc = json.loads(
        (SHIPPED_DIR / "geforce_rtx_4090_24g_0a8ba44476.json").read_text(encoding = "utf-8")
    )
    ckey = _card_key(doc, torch_version, triton_version, fix)
    if edit:
        assert edit[0] in ckey
        ckey = ckey.replace(*edit)
    n, table = _seed_shipped(monkeypatch, doc, ckey)
    assert n == 0 and table == {}


def test_a_table_raced_on_the_build_itself_wins(monkeypatch, card):
    doc = json.loads(
        (SHIPPED_DIR / "geforce_rtx_4090_24g_0a8ba44476.json").read_text(encoding = "utf-8")
    )
    ckey = _card_key(doc, "2.14.1+cu130", "3.8.0", True)
    skey = next(iter(doc["race"]))
    own = dict(
        doc,
        key = pre.seed_key(ckey, 24),
        race = {skey: {"512": 1, "4096": 2, "16384": 4}},
        rows = {},
    )
    _ship(card, doc, own)
    assert pre.find(own["key"])[1]["race"] == own["race"]
    assert pre.find(doc["key"])[1]["race"] == doc["race"]


def test_every_listed_build_has_a_table():
    """An entry whose raced build ships no table does nothing."""
    built = {tuple(d["key"].split("|")[3:6]) for _, d in _shipped_from(SHIPPED_DIR)}
    for _, raced in pre._SAME_KERNELS:
        assert raced[:3] in built, raced


_FLUX2_KLEIN_4B = ((27648, 3072), (3072, 12288), (3072, 7680))
_SHARED = ((18432, 3072), (3072, 3072), (3072, 9216))


@pytest.mark.parametrize(
    "name", ["geforce_rtx_3090_24g_f51609535f.json", "geforce_rtx_4090_24g_0a8ba44476.json"]
)
def test_rtx_3090_4090_tables_cover_flux2_klein_4b_and_batch_4(name):
    doc = json.loads((SHIPPED_DIR / name).read_text(encoding = "utf-8"))
    race = {
        ast.literal_eval(s)[:2]: {int(m): v for m, v in hit.items()}
        for s, hit in doc["race"].items()
    }
    for nk in _FLUX2_KLEIN_4B + _SHARED:
        assert pre._MARKERS[1] not in race[nk].values(), (name, nk)
    for nk in _SHARED:
        assert cut.decided_point(2048, race[nk]) == 2048, (name, nk)
