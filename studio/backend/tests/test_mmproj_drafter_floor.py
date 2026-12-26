# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import core.inference.llama_cpp as lc  # noqa: E402

pytestmark = pytest.mark.xdist_group("mmproj_drafter_floor")

SWITCH = lc._MMPROJ_DRAFTER_FLOOR_ENV
BF16 = "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
Q8 = "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
Q4 = "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(SWITCH, raising = False)


@pytest.mark.parametrize(
    "raw, want",
    [
        (None, "q8"),
        ("", "q8"),
        ("q8", "q8"),
        (" Q8 ", "q8"),
        ("all-q8", "q8"),
        ("bogus", "q8"),
        ("0", "off"),
        ("off", "off"),
        (" false ", "off"),
        ("1", "cpu"),
        ("cpu", "cpu"),
        ("all", "cpu"),
    ],
)
def test_mode(raw, want):
    env = {} if raw is None else {SWITCH: raw}
    assert lc._mmproj_drafter_floor_mode(env) == want


def test_mode_reads_process_env(monkeypatch):
    assert lc._mmproj_drafter_floor_mode() == "q8"
    monkeypatch.setenv(SWITCH, "0")
    assert lc._mmproj_drafter_floor_mode() == "off"
    monkeypatch.setenv(SWITCH, "cpu")
    assert lc._mmproj_drafter_floor_mode() == "cpu"


def test_q8_modes():
    assert lc._mmproj_q8_mode("q8")
    assert not lc._mmproj_q8_mode("cpu") and not lc._mmproj_q8_mode("off")


def _kind(**kw):
    base = dict(
        studio_drafter = True,
        effective = None,
        draft_file = False,
        embedded_mtp = False,
        mla = False,
        fast_mla = False,
    )
    base.update(kw)
    return lc._mmproj_drafter_kind(**base)


def test_drafter_kind():
    assert _kind(effective = "dflash") == "DFlash drafter"
    assert _kind(effective = "dspark") == "DSpark drafter"
    assert _kind(draft_file = True) == "MTP drafter"
    assert _kind(embedded_mtp = True) == "embedded MTP head"
    assert _kind(embedded_mtp = True, mla = True, fast_mla = True) == "embedded MLA MTP head"
    assert _kind(embedded_mtp = True, mla = True) is None
    assert _kind(studio_drafter = False, effective = "dflash") is None
    assert _kind() is None


def test_drafter_kept_uses_the_planner_drop_rules():
    kept = lc._mmproj_drafter_kept
    assert kept("DFlash drafter", 196608, 196608)
    assert kept("DFlash drafter", 196608, 65536)
    assert not kept("DFlash drafter", 196608, 60000)
    assert kept("embedded MLA MTP head", 196608, 65536)
    # An embedded GQA head pays only a small trim (15%, never under 32K).
    assert kept("embedded MTP head", 100000, 90000)
    assert not kept("embedded MTP head", 100000, 80000)
    assert not kept("embedded MTP head", 40000, 30000)
    assert not kept(None, 1, 1)
    assert not kept("DFlash drafter", 196608, 0)


def test_pick_q8_sibling():
    names = [
        BF16,
        Q4,
        Q8,
        "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
        "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
    ]
    assert lc._pick_mmproj_q8_sibling(names, "/snap/" + BF16) == Q8
    assert lc._pick_mmproj_q8_sibling(names, "mmproj-Muse-Glimmer-1.5-30B-F16.gguf") == Q8
    assert lc._pick_mmproj_q8_sibling(names, Q8) is None
    assert lc._pick_mmproj_q8_sibling(names, None) is None
    assert lc._pick_mmproj_q8_sibling(names, "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf") is None
    assert lc._pick_mmproj_q8_sibling([BF16, "mmproj-Other-7B-Q8_0.gguf"], BF16) is None
    assert lc._pick_mmproj_q8_sibling([BF16, "sub/" + Q8], BF16) is None


def test_q8_sibling_on_disk(tmp_path):
    (tmp_path / BF16).write_bytes(b"x" * 16)
    assert lc._mmproj_q8_sibling(str(tmp_path / BF16)) is None
    (tmp_path / Q8).write_bytes(b"")
    assert lc._mmproj_q8_sibling(str(tmp_path / BF16)) is None  # an interrupted empty copy
    (tmp_path / Q8).write_bytes(b"y" * 8)
    assert lc._mmproj_q8_sibling(str(tmp_path / BF16)) == str(tmp_path / Q8)
    assert lc._mmproj_q8_sibling(str(tmp_path / Q8)) is None
    assert lc._mmproj_q8_sibling(str(tmp_path / "missing" / BF16)) is None
    assert lc._mmproj_q8_sibling(None) is None


@pytest.fixture(scope = "module")
def muse_plans(tmp_path_factory):
    import os

    import _launch_plan_harness as H

    def argv(row):
        # Normalise like the harness, with basenames: hidden-sidecar cells run from their own folder.
        if not row.get("argv"):
            return None
        return tuple(
            os.path.basename(t) if os.sep in t else t for t in H.normalize(row["argv"], None)
        )

    out = {}
    # Chain off: its verify rows would move cuda-linux 24 GB onto the cuda-win path.
    _prev_env = os.environ.get("LAUNCH_PLAN_ENV")
    os.environ["LAUNCH_PLAN_ENV"] = json.dumps({"UNSLOTH_DFLASH_NGRAM_CHAIN": "0"})
    try:
        out = _muse_plans(H, argv, tmp_path_factory)
    finally:
        if _prev_env is None:
            os.environ.pop("LAUNCH_PLAN_ENV", None)
        else:
            os.environ["LAUNCH_PLAN_ENV"] = _prev_env
    return out


def _muse_plans(H, argv, tmp_path_factory):
    out = {}
    for only in (
        "muse_glimmer_q4kxl|v24|g4|r64",
        "muse_glimmer_q4kxl|v32|g4|r64",
        "dspark|v24|g4|r64|x4_used512",
        "gemma4_26b_a4b_q4kxl|v23|g4|r64|x4_used512",
        "gemma4_26b_a4b_q4kxl|v24|g4|r64|mtp_q8proj",
    ):
        data = H.run_matrix(
            jobs = 4,
            only = only,
            workdir = str(tmp_path_factory.mktemp("lp")),
        )
        for cid, row in data["results"].items():
            out[cid] = (
                argv(row),
                H.summary(row, data["models_dir"]),
                row.get("spec_fallback_reason"),
            )
    return out


def _plan(plans, group, vram, profile):
    return plans[f"{group}|muse_glimmer_q4kxl|v{vram}|g4|r64|{profile}"]


def test_default_is_smaller_projector_with_dflash_on_24gb_linux(muse_plans):
    # UNSLOTH_MMPROJ_SMALL_SIBLING (default on) takes Q4_K_M before Q8_0.
    argv, summ, reason = _plan(muse_plans, "cuda-linux", 24, "auto")
    assert "mmproj=mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" in summ
    assert "spec=dflash" in summ and reason is None
    assert "--no-mmproj-offload" not in argv
    assert argv == _plan(muse_plans, "cuda-linux", 24, "mmfloor_q8")[0]


def _ctx(argv):
    return int(argv[argv.index("-c") + 1])


def test_a_picked_dflash_launches_like_auto(muse_plans):
    picked = _plan(muse_plans, "cuda-linux", 24, "dflash")[0]
    assert picked == _plan(muse_plans, "cuda-linux", 24, "auto")[0]
    assert _ctx(picked) > 2 * _ctx(_plan(muse_plans, "cuda-linux", 24, "dflash_mmoff")[0])


def test_a_picked_dflash_keeps_the_projector_that_already_fits(muse_plans):
    assert (
        _plan(muse_plans, "cuda-linux", 32, "dflash")[0]
        == _plan(muse_plans, "cuda-linux", 32, "dflash_mmoff")[0]
    )


def test_kill_switch_is_stock(muse_plans):
    argv, summ, reason = _plan(muse_plans, "cuda-linux", 24, "mmfloor_off")
    assert "mmproj=mmproj-Muse-Glimmer-1.5-30B-BF16.gguf" in summ
    assert "spec=ngram-mod" in summ and reason == "drafter_no_vram"
    assert "--no-mmproj-offload" not in argv


def test_cpu_mode_skips_q8(muse_plans):
    argv, summ, reason = _plan(muse_plans, "cuda-linux", 24, "mmfloor")
    assert "--no-mmproj-offload" in argv and "spec=dflash" in summ and reason is None
    assert "mmproj=mmproj-Muse-Glimmer-1.5-30B-BF16.gguf" in summ


@pytest.mark.parametrize("profile", ["mmfloor_noq8", "mmfloor_user"])
def test_no_q8_file_or_user_mmproj_pins_projector_to_cpu(muse_plans, profile):
    argv, summ, reason = _plan(muse_plans, "cuda-linux", 24, profile)
    assert "mmproj=mmproj-Muse-Glimmer-1.5-30B-BF16.gguf" in summ
    assert "--no-mmproj-offload" in argv and "spec=dflash" in summ and reason is None
    assert argv == _plan(muse_plans, "cuda-linux", 24, "mmfloor")[0]


# cuda-win 24 GB is left out: the BF16 projector misses the 8K floor there.
@pytest.mark.parametrize("group, vram", [("cuda-linux", 32), ("cuda-win", 32)])
@pytest.mark.parametrize(
    "profile", ["auto", "mmfloor", "mmfloor_noq8", "mmfloor_user", "mmfloor_q8"]
)
def test_cards_where_bf16_fits_are_untouched(muse_plans, group, vram, profile):
    assert _plan(muse_plans, group, vram, profile) == _plan(muse_plans, group, vram, "mmfloor_off")


def test_non_muse_dspark_keeps_drafter_with_cpu_projector(muse_plans):
    cid = "cuda-win|inkling2_mini_q4kxl_dspark|v24|g4|r64|"
    argv, summ, reason = muse_plans[cid + "x4_used512"]
    off_argv, off_summ, off_reason = muse_plans[cid + "x4_used512_mmoff"]
    assert "--no-mmproj-offload" in argv and "spec=dspark" in summ and reason is None
    assert "--no-mmproj-offload" not in off_argv
    assert "spec=ngram-mod" in off_summ and off_reason == "drafter_no_vram"


def test_non_muse_dspark_fits_beside_the_projector_at_two_slots(muse_plans):
    cid = "cuda-linux|inkling2_mini_q4kxl_dspark|v24|g4|r64|"
    argv, summ, reason = muse_plans[cid + "x4_used512"]
    assert "--no-mmproj-offload" not in argv and "spec=dspark" in summ and reason is None
    assert argv == muse_plans[cid + "x4_used512_mmoff"][0]


def test_drafter_kept_by_slot_rescue_leaves_projector_on_gpu(muse_plans):
    cid = "cuda-linux|gemma4_26b_a4b_q4kxl|v23|g4|r64|"
    argv, summ, reason = muse_plans[cid + "x4_used512"]
    assert "--no-mmproj-offload" not in argv and "spec=mtp" in summ and reason is None
    assert argv == muse_plans[cid + "x4_used512_mmoff"][0]


def test_a_picked_mtp_drafter_does_not_wait_for_a_slot_rescue(muse_plans):
    argv, summ, _ = muse_plans["cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|mtp_q8proj"]
    assert "mmproj=mmproj-Q8_0.gguf" in summ and "np=4" in summ
    assert _ctx(argv) > 100_000
