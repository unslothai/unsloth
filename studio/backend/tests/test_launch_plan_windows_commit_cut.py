# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An automatic launch on Windows leaves part of the card unused where RAM plus page file cannot back it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
from core.inference import llama_cpp as lc  # noqa: E402
from core.inference.llama_cpp import LlamaCppBackend, _CommitCut  # noqa: E402

OFF = {"UNSLOTH_WINDOWS_COMMIT_PLAN": "0"}
_PC = {"ram_mib": 65143, "avail_mib": 20153, "pagefile_growth": 0}


def _radeon(total, name, gfx):
    held = {"Dedicated Usage": 600, "Shared Usage": 0, "Total Committed": 600}
    return {
        **_PC,
        "total_mib": total,
        "free_mib": total - 150,
        "card": f"AMD Radeon {name}",
        "rocm_torch": gfx,
        "wddm": {"own": total, **held},
    }


_RX_7900_GRE = _radeon(16368, "RX 7900 GRE", "gfx1100")
_RX_7900_XTX = _radeon(24560, "RX 7900 XTX", "gfx1100")
_RTX_5060_TI = {
    **_PC,
    "total_mib": 16368,
    "free_mib": 15618,
    "cuda_card": ("NVIDIA GeForce RTX 5060 Ti", "12.0"),
}
_QWEN4 = "|qwen4_35b_a3b_q4kxl|v16|g4|r64|"
_DENSE = "|qwen38_27b_q4kxl|v24|g4|r64|"
SHORT = {
    "qwen4-rocm": ("rocm-win" + _QWEN4, _RX_7900_GRE, 12000),
    "qwen4-vulkan": ("vulkan-win" + _QWEN4, _RX_7900_GRE, 12000),
    "qwen4-cuda": ("cuda-win" + _QWEN4, _RTX_5060_TI, 12000),
    "dense-rocm": ("rocm-win" + _DENSE, _RX_7900_XTX, 16000),
}
TYPED = {
    "ctx": {"ctx": 65536},
    "target": {"extra_args": ("--fit-target", "2048")},
    "layers": {"extra_args": ("-ngl", "20")},
}
# Auto's own launch is planned beside these and must not win with more than Windows can back.
KEPT = {"cache type": {"extra_args": ("-ctk", "q8_0", "-ctv", "q8_0")}, "slots": {"n_parallel": 2}}


def _settle(over_with, free, card):
    cut, plans = None, []
    while True:
        mib = cut.mib if cut else 0
        plans.append(mib)
        cut = _CommitCut.after(cut, over_with(mib), max(0, card - mib), free) or cut
        if cut is None or cut.mib == mib:
            return cut, plans


def test_a_launch_that_fits_is_planned_once():
    assert _settle(lambda cut: 0, 16000, 15000) == (None, [0])


@pytest.mark.parametrize("over", [100, 700, 4000, 9000])
@pytest.mark.parametrize("card", [15000, 9000])
def test_the_cut_ends_just_inside_the_room(over, card):
    unused = 16000 - card

    def over_with(cut):
        return over - max(0, cut - unused)

    cut, plans = _settle(over_with, 16000, card)
    assert -512 <= over_with(cut.mib) <= 0
    assert len(plans) <= 7
    assert bool(cut.notice()) is (over > 640)


def test_where_no_cut_fits_the_closest_launch_that_may_load_is_kept():
    cut, plans = _settle(lambda cut: 9000 if cut < 16000 else 300, 16000, 15000)
    assert cut.mib == 16000
    cut, plans = _settle(lambda cut: 9000 if cut < 16000 else 3000, 16000, 15000)
    assert (cut.mib, cut.settled) == (0, True)
    assert len(plans) <= 8


def test_memory_of_a_server_that_was_just_stopped_is_waited_for(monkeypatch):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    clock = [100.0]
    monkeypatch.setattr(lc.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(lc.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(
        LlamaCppBackend,
        "_windows_commit_room_mib",
        lambda self: int(4000 + (clock[0] - 100) * 8000),
    )
    assert backend._windows_commit_room_after_stop(4000, 12000) == 4000
    backend._last_kill_monotonic = 99.5
    assert backend._windows_commit_room_after_stop(4000, 12000) == 12000
    monkeypatch.setattr(LlamaCppBackend, "_windows_commit_room_mib", lambda self: 4000)
    began = clock[0]
    assert backend._windows_commit_room_after_stop(4000, 12000) == 4000
    assert clock[0] - began <= 1.0


def _plans(
    tmp_path,
    cells,
    profiles,
    env = None,
):
    models = str(tmp_path / "models")
    if not Path(models).exists():
        H.materialize(models)
    cells = {name: H.cell_from_id(cell + name) for name, cell in cells.items()}
    rows = H.run_plans(
        [(list(cells.values()), env or {}, {})], models, str(tmp_path), H.usable_cpus(), profiles
    )[0]
    return {name: rows[cell["id"]] for name, cell in cells.items()}


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_only_an_automatic_launch_that_needs_too_much_changes(tmp_path):
    cells, profiles = {}, {}
    for name, (cell, card, room) in SHORT.items():
        cells[name], profiles[name] = cell, {**card, "commit_mib": (room, 68990)}
        cells[name + "+room"] = cell
        profiles[name + "+room"] = {**card, "commit_mib": (100000, 140000)}
    for name, typed in TYPED.items():
        cells[name], profiles[name] = SHORT["qwen4-rocm"][0], {**profiles["qwen4-rocm"], **typed}
    # The user picked one of two cards: no smaller card is tried, and the load is not refused.
    second = {"second_gpu": "NVIDIA GeForce RTX 3060|12288|12020|8.6", "gpu_ids": [0]}
    cells["picked"], profiles["picked"] = (
        SHORT["qwen4-cuda"][0],
        {**profiles["qwen4-cuda"], **second},
    )
    for name, typed in KEPT.items():
        cells[name], profiles[name] = SHORT["qwen4-rocm"][0], {**profiles["qwen4-rocm"], **typed}
    cells["none"] = "rocm-win|muse_glimmer_q4kxl|v24|g4|r64|"
    profiles["none"] = {**_RX_7900_XTX, "commit_mib": (6000, 68990)}
    cut, today = (_plans(tmp_path, cells, profiles, env) for env in (None, OFF))
    for name in [*SHORT, *KEPT]:
        new, old = cut[name], today[name]
        assert new.get("argv"), (name, new.get("error"))
        assert int(H.flag(new["argv"], "--fit-target")) > int(
            H.flag(old["argv"], "--fit-target") or 1024
        ), name
        assert "RAM plus page file" in new["warning"], name
        # The smaller card leaves at most 512 MiB, and saved chats get no more than that.
        assert int(H.flag(new["argv"], "--cache-ram")) <= 512, name
        assert "RAM plus page file" not in (old.get("warning") or ""), name
    for name in [n + "+room" for n in SHORT] + [*TYPED, "picked"]:
        assert cut[name].get("argv"), (name, cut[name].get("error"))
        same = [H.normalize(row[name]["argv"], str(tmp_path / "models")) for row in (cut, today)]
        # Saved chats have a rule of their own, which only makes their limit smaller.
        chats = []
        for argv in same:
            at = argv.index("--cache-ram") if "--cache-ram" in argv else len(argv)
            chats.append(int((argv[at + 1 : at + 2] or [8192])[0]))
            del argv[at : at + 2]
        assert same[0] == same[1] and chats[0] <= chats[1], name
        assert cut[name].get("warning") == today[name].get("warning"), name
    assert today["none"].get("argv") and not cut["none"].get("argv")
    assert "The load was not started" in cut["none"]["error"]
    assert "page file size" in cut["none"]["error"]
