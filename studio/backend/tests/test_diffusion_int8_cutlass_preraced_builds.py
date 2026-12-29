# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import re
import sys
import types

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
    SKEY2,
    _doc,
    _image_load,
    _load,
    _restart,
    _ship,
    card,
)  # noqa: E402
from test_diffusion_int8_cutlass_preraced_video import _video_load  # noqa: E402

torch = pytest.importorskip("torch")

REPO = pathlib.Path(__file__).resolve().parents[3]
TRITON_OF_TORCH = {(2, 14): "3.8.0", (2, 15): "3.9.0", (2, 16): "3.9.0"}
OTHER_BUILD = pre.seed_key(CKEY, 24).replace("2.9.1+cu128|12.8|3.5.1", "2.8.0+cu126|12.6|3.4.0")


def _installer_torch_minors() -> set:
    found = set()
    for name, patterns in {
        "install.sh": (
            r'^_CU130_NEW_INSTALL_TORCH="torch>=(\d+)\.(\d+)[^,"]*,<(\d+)\.(\d+)',
            r'^\s*TORCH_CONSTRAINT="torch>=(2)\.(15)\.0,<\$\{_KEPT_TORCH_CEILING\}"',
        ),
        "install.ps1": (
            r'\$script:Cu130NewInstallTorchSpec = "torch>=(\d+)\.(\d+)[^,"]*,<(\d+)\.(\d+)',
            r'\$script:KeptNewerTorchWindow = "torch>=(\d+)\.(\d+)[^,"]*,<(\d+)\.(\d+)',
        ),
    }.items():
        text = (REPO / name).read_text(encoding = "utf-8")
        for pattern in patterns:
            got = re.search(pattern, text, re.M)
            assert got, f"{name}: {pattern} moved, point this test at the new spelling"
            lo = (int(got[1]), int(got[2]))
            if got.re.groups == 4:
                hi = (int(got[3]), int(got[4]))
            else:
                ceiling = re.search(r'^_KEPT_TORCH_CEILING="(\d+)\.(\d+)', text, re.M)
                hi = (int(ceiling[1]), int(ceiling[2]))
            assert lo[0] == hi[0] and lo < hi, (name, lo, hi)
            found |= {(lo[0], minor) for minor in range(lo[1], hi[1])}
    return found


def _card_key(monkeypatch, doc, torch_v, cuda_v, triton_v):
    for env in [e for e in os.environ if e.startswith("UNSLOTH_DIFFUSION_INT8_")]:
        monkeypatch.delenv(env)
    c = doc["card"]
    cap = tuple(int(x) for x in c["capability"].split("."))
    monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__ = triton_v))
    monkeypatch.setattr(torch, "__version__", torch_v)
    monkeypatch.setattr(torch.version, "cuda", cuda_v)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: c["name"])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: cap)
    monkeypatch.setattr(cut, "library_path", lambda: None)
    monkeypatch.setattr(g8, "_card_power_limit_w", lambda index: c["power_w"])
    monkeypatch.setattr(g8, "_card_driver", lambda: "another")
    monkeypatch.setattr(g8, "_PREFETCH_FIX_ON", triton_v >= "3.8")
    monkeypatch.setitem(g8._DEVICE_CFG, 0, g8._ARCH_CONFIG.get(cap) or g8._FALLBACK_CONFIG)
    monkeypatch.setitem(g8._DEVICE_TILES, 0, ())
    monkeypatch.setattr(g8, "_sources_digest", lambda lib: doc["key"].split("|")[-1])
    return g8._cut_cache_key(0)


def test_the_triton_of_each_torch_is_the_locked_one():
    locks = REPO / "studio" / "backend" / "requirements" / "engines"
    seen = 0
    for lock in locks.glob("*-cu130-torch*.txt"):
        text = lock.read_text(encoding = "utf-8")
        got = (
            re.search(r"^torch==(\d+)\.(\d+)", text, re.M),
            re.search(r"^triton==(\S+)", text, re.M),
        )
        minor = (int(got[0][1]), int(got[0][2]))
        if minor in TRITON_OF_TORCH:
            assert got[1][1] == TRITON_OF_TORCH[minor], lock.name
            seen += 1
    assert seen


@pytest.mark.parametrize("name", [p.name for p in sorted(SHIPPED_DIR.glob("*.json"))])
def test_every_table_serves_the_builds_the_installers_give(monkeypatch, card, name):
    doc = json.loads((SHIPPED_DIR / name).read_text(encoding = "utf-8"))
    monkeypatch.setattr(pre, "_DIR", SHIPPED_DIR)
    monkeypatch.setattr(pre, "_mem_gib", lambda index: doc["card"]["mem_gib"])
    pre.tables.cache_clear()
    table: dict = {}
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: table)
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: None)
    monkeypatch.setattr(g8, "cutlass_wanted", lambda cap: True)
    minors = _installer_torch_minors()
    assert minors
    for minor in sorted(minors):
        assert minor in TRITON_OF_TORCH, f"the installers now give torch {minor}: add its Triton"
        cuda = "13.0" if minor <= (2, 14) else "13.4"
        torch_v = f"{minor[0]}.{minor[1]}.1+cu{cuda.replace('.', '')}"
        ckey = _card_key(monkeypatch, doc, torch_v, cuda, TRITON_OF_TORCH[minor])
        assert ckey and torch_v in ckey
        seeded = pre.seed(0, image_load = True)
        assert seeded, (
            f"no shipped table fits torch {torch_v} with Triton {TRITON_OF_TORCH[minor]}, which the installers give "
            f"now: a new install of {doc['card']['name']} races every INT8 weight shape itself"
        )
        used = table[pre.provenance_key(ckey)]["table"]
        served = json.loads((SHIPPED_DIR / used).read_text(encoding = "utf-8"))
        assert seeded == len(served["race"]) and served["card"]["name"] == doc["card"]["name"]
        assert used == name or pre._build_order(served["key"]) > pre._build_order(doc["key"])


def test_the_build_is_all_that_may_differ():
    key = pre.seed_key(CKEY, 24)
    same = pre.portable_key(key)
    assert same == pre.portable_key(OTHER_BUILD)
    old = key.replace("3.5.1", "3.7.1").replace("fix=1", "fix=False")
    new = key.replace("3.5.1", "3.8.0").replace("fix=1", "fix=True")
    assert pre.portable_key(old) == pre.portable_key(new) == same
    for a, b in (
        ("abc123", "abc124"),
        ("mem_gib=24", "mem_gib=12"),
        ("|8.6|", "|8.9|"),
        ("quick=True", "quick=False"),
        ("today=(64, 128)", "today=(64, 64)"),
    ):
        assert pre.portable_key(key.replace(a, b)) != same, b
    assert pre.portable_key(new.replace("fix=True", "fix=False")) is None
    assert pre.portable_key(key.replace("3.5.1", "none")) is None
    assert pre.portable_key("junk") is None


def test_the_exact_build_wins_then_the_newest(card):
    key = pre.seed_key(CKEY, 24)
    newer = key.replace("2.9.1+cu128|12.8|3.5.1", "2.10.0+cu128|12.8|3.10.0")
    older = key.replace("2.9.1+cu128|12.8|3.5.1", "2.9.0+cu128|12.8|3.9.0")
    _ship(card, _doc(older), _doc(key), _doc(newer))
    assert pre.find(key)[0] == "t1.json" and pre.find(key)[2] is True
    asked = key.replace("2.9.1", "2.12.0")
    assert pre.find(asked)[0] == "t2.json" and pre.find(asked)[2] is False
    assert pre.find(asked.replace("abc123", "abc124")) is None


def test_an_image_load_on_another_build_starts_from_the_table(monkeypatch, card, caplog):
    _ship(card, _doc(OTHER_BUILD))
    table: dict = {}
    raced = _load(monkeypatch, table)
    with caplog.at_level(logging.INFO):
        plan = _image_load(0, [_rec()], logging.getLogger("t"))
    assert raced == [] and plan[_key()][4224] == 8 and defer.status()["state"] == "none"
    assert g8._CUT_STEP_SESSION.get(0) and 0 in g8._CUT_MIX
    assert table[CKEY][SKEY] == {"512": None, "4224": 8, "16384": g8._CUT_UNSEEN}
    assert table[pre.provenance_key(CKEY)]["unchecked"] == {SKEY: ["4224"]}
    assert "torch 2.8.0+cu126, CUDA 12.6, Triton 3.4.0" in caplog.text


@pytest.fixture
def timed(monkeypatch):
    out = types.SimpleNamespace(points = [], slower = set(), boom = False)

    def keeps(m, tile, today):
        out.points.append(m)
        if out.boom:
            raise RuntimeError("launch failed")
        return m not in out.slower

    monkeypatch.setattr(pre, "_keeps", keeps)
    monkeypatch.setattr(cut, "eligible", lambda *a: True)
    monkeypatch.setattr(pre, "_card", lambda index: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "device", lambda dev: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return out


def test_a_video_load_on_another_build_times_the_winners_once(monkeypatch, card, timed, caplog):
    _ship(card, _doc(OTHER_BUILD))
    table: dict = {}
    raced = _load(monkeypatch, table)
    with caplog.at_level(logging.INFO):
        plan = _video_load(0, [_rec(), _rec()], logger = logging.getLogger("t"))
    assert raced == [] and plan[_key()] == {512: None, 4224: 8, 16384: 2}
    assert sorted(timed.points) == [4224, 16384]
    assert "unchecked" not in table[pre.provenance_key(CKEY)]
    assert "2 pre-raced CUTLASS verdict(s)" in caplog.text and "0 slower" in caplog.text
    _restart(monkeypatch)
    _video_load(0, [_rec()])
    assert raced == [] and len(timed.points) == 2


def test_the_exact_build_is_not_timed(monkeypatch, card, timed):
    _ship(card, _doc(pre.seed_key(CKEY, 24)))
    raced = _load(monkeypatch, {})
    _video_load(0, [_rec()])
    assert raced == [] and timed.points == []


@pytest.mark.parametrize("m", [4224, 16384])
def test_a_winner_slower_than_this_builds_triton_is_dropped_and_raced(monkeypatch, card, timed, m):
    _ship(card, _doc(OTHER_BUILD))
    table: dict = {}
    raced = _load(monkeypatch, table)
    timed.slower = {m}
    _video_load(0, [_rec()])
    assert (64, m, False) in raced
    assert str(m) not in table[pre.provenance_key(CKEY)]["race"][SKEY]
    assert str(m) in table[CKEY][SKEY]
    n = len(raced)
    _restart(monkeypatch)
    _video_load(0, [_rec()])
    assert len(raced) == n


def test_only_the_shapes_of_the_load_are_timed(monkeypatch, card, timed):
    _ship(card, _doc(OTHER_BUILD, race = {SKEY: dict(SEED_HIT), SKEY2: dict(SEED_HIT)}))
    table: dict = {}
    raced = _load(monkeypatch, table)
    _video_load(0, [_rec()])
    assert raced == [] and len(timed.points) == 2
    assert set(table[pre.provenance_key(CKEY)]["unchecked"]) == {SKEY2}


@pytest.mark.parametrize("restart", [True, False])
def test_a_picture_after_a_video_leaves_no_unchecked_point(monkeypatch, card, timed, restart):
    """Rows no whole-step check reaches: the video load timed its own shapes only."""
    _ship(card, _doc(OTHER_BUILD, race = {SKEY: dict(SEED_HIT), SKEY2: dict(SEED_HIT)}))
    table: dict = {}
    _load(monkeypatch, table)
    _video_load(0, [_rec()])
    if restart:
        _restart(monkeypatch)
    _image_load(0, [_rec(), _rec(n = 96)])
    assert table[CKEY][SKEY] == SEED_HIT  # timed on this card
    assert table[CKEY][SKEY2] == {"512": None, "4224": 8, "16384": g8._CUT_UNSEEN}
    assert table[pre.provenance_key(CKEY)]["unchecked"] == {SKEY2: ["4224"]}


def test_a_check_that_fails_races_as_without_a_table(monkeypatch, card, timed):
    _ship(card, _doc(OTHER_BUILD))
    raced = _load(monkeypatch, {})
    timed.boom = True
    _video_load(0, [_rec()])
    assert {(64, 4224, False), (64, 16384, False)} <= set(raced)


def test_what_is_stored_while_the_check_runs_stays(monkeypatch, card, timed):
    _ship(card, _doc(OTHER_BUILD))
    table: dict = {}
    raced = _load(monkeypatch, table)

    def keeps(m, tile, today):
        now = g8._cut_cache_read()
        now[CKEY + "|step=x"] = {"sigs": {"s": {"keep": False}}}
        now[CKEY][SKEY]["4224"] = 1
        g8._cut_cache_write(now)
        return m != 4224

    monkeypatch.setattr(pre, "_keeps", keeps)
    _video_load(0, [_rec()])
    assert table[CKEY + "|step=x"] == {"sigs": {"s": {"keep": False}}}
    assert table[CKEY][SKEY]["4224"] == 1 and raced == []


def test_a_failed_check_lets_go_of_its_operands(monkeypatch, card, timed):
    import weakref

    _ship(card, _doc(OTHER_BUILD, race = {SKEY: dict(SEED_HIT), SKEY2: dict(SEED_HIT)}))
    _load(monkeypatch, {})
    held, alive = [], []

    class Operand:
        pass

    def slower(index, key, dtypes, points):
        alive.append([r() is not None for r in held])
        operand = Operand()
        held.append(weakref.ref(operand))
        raise RuntimeError("out of memory")

    monkeypatch.setattr(pre, "_slower", slower)
    _video_load(0, [_rec(), _rec(n = 96)])
    assert alive == [[], [False]]


def test_a_point_without_room_waits_for_the_next_load(monkeypatch, card, timed):
    _ship(card, _doc(OTHER_BUILD))
    table: dict = {}
    raced = _load(monkeypatch, table)
    monkeypatch.setattr(g8, "_huge_race_fits", lambda *a: False)
    _video_load(0, [_rec()])
    assert raced == [] and timed.points == []
    assert sorted(table[pre.provenance_key(CKEY)]["unchecked"][SKEY]) == ["16384", "4224"]
    monkeypatch.setattr(g8, "_huge_race_fits", lambda *a: True)
    _restart(monkeypatch)
    _video_load(0, [_rec()])
    assert raced == [] and sorted(timed.points) == [4224, 16384]


def test_a_video_load_times_what_an_image_load_seeded(monkeypatch, card, timed):
    _ship(card, _doc(OTHER_BUILD))
    table: dict = {}
    raced = _load(monkeypatch, table)
    _image_load(0, [_rec()])
    assert raced == [] and timed.points == []
    timed.slower = {4224}
    _video_load(0, [_rec()])
    assert timed.points == [4224] and (64, 4224, False) in raced


def test_the_kill_switch_drops_an_unchecked_seed(monkeypatch, card, timed):
    _ship(card, _doc(OTHER_BUILD))
    table: dict = {}
    raced = _load(monkeypatch, table)
    monkeypatch.setattr(g8, "_huge_race_fits", lambda *a: False)
    _video_load(0, [_rec()])
    _restart(monkeypatch, kill = True)
    _video_load(0, [_rec()])
    assert raced and pre.provenance_key(CKEY) not in table and timed.points == []


def test_an_own_verdict_of_this_build_is_never_timed(monkeypatch, card, timed):
    _ship(card, _doc(OTHER_BUILD))
    own = {"512": None, "4224": 1, "16384": 1}
    table: dict = {CKEY: {SKEY: dict(own)}, CKEY + "|rows": {SKEY: [4224]}}
    raced = _load(monkeypatch, table)
    _video_load(0, [_rec()])
    assert raced == [] and timed.points == [] and table[CKEY][SKEY] == own


@pytest.mark.parametrize(
    "m, short, paired, keep, how",
    [
        (512, 1.005, None, True, "short"),
        (512, 1.05, None, False, "short"),
        (4096, 0.80, None, True, "short"),
        (4096, 0.97, 1.005, True, "both"),
        (4096, 0.97, 1.04, False, "both"),
        (16384, 0.70, 1.13, False, "paired"),
        (16384, 1.10, 0.95, True, "paired"),
    ],
)
def test_how_a_seeded_winner_is_timed(monkeypatch, m, short, paired, keep, how):
    asked = []
    monkeypatch.delenv(cut.SUSTAINED_ENV, raising = False)
    monkeypatch.setattr(
        cut, "time_us", lambda fns: asked.append("short") or {"today": 100.0, "tile": 100.0 * short}
    )
    monkeypatch.setattr(
        cut,
        "paired_cost_us",
        lambda fns, base: asked.append("paired") or {"today": 100.0, "tile": 100.0 * paired},
    )
    assert pre._keeps(m, None, None) is keep
    assert asked == {"short": ["short"], "paired": ["paired"], "both": ["short", "paired"]}[how]


@pytest.mark.parametrize("name", [p.name for p in sorted(SHIPPED_DIR.glob("*.json"))])
@pytest.mark.parametrize("known", [True, False])
def test_a_windows_library_with_the_same_kernels_takes_the_tables(
    monkeypatch, card, tmp_path, name, known
):
    """The tables were timed with the Linux library, whose digest is part of their key."""
    doc = json.loads((SHIPPED_DIR / name).read_text(encoding = "utf-8"))
    digest = g8._sources_digest
    _card_key(monkeypatch, doc, *pre._build(doc["key"]))
    lib = tmp_path / "unsloth_i8gemm.dll"
    lib.write_bytes(b"the Windows library")
    if known:
        monkeypatch.setitem(pre._SAME_KERNELS, pre._file_digest(str(lib)), doc["library"])
    monkeypatch.setattr(cut, "library_path", lambda: str(lib))
    monkeypatch.setattr(g8, "_sources_digest", digest)
    monkeypatch.setattr(pre, "_DIR", SHIPPED_DIR)
    monkeypatch.setattr(pre, "_mem_gib", lambda index: doc["card"]["mem_gib"])
    pre.tables.cache_clear()
    table: dict = {}
    monkeypatch.setattr(g8, "_cut_cache_read", lambda: table)
    monkeypatch.setattr(g8, "_cut_cache_write", lambda t: None)
    monkeypatch.setattr(g8, "cutlass_wanted", lambda cap: True)
    ckey = g8._cut_cache_key(0)
    assert digest(str(lib)) in ckey
    assert pre.seed(0, image_load = True) == (len(doc["race"]) if known else 0)
    if known:
        kept = table[pre.provenance_key(ckey)]
        assert kept["table"] == name and kept["unchecked"]


def test_the_known_windows_library_is_the_shipped_version():
    from utils.wheel_utils import I8GEMM_VERSION
    assert (
        I8GEMM_VERSION in pre._SAME_KERNELS.values()
    ), "a new kernel library: compare the machine code of its Windows and Linux files, then name its sha256"
