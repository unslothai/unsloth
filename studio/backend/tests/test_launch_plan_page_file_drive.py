# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows (#28524): what a load can do without must not make Windows fill the drive with its page file."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(_TESTS_DIR.parent), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402

QWEN4 = "qwen4_35b_a3b_q4kxl"
LINE = "Windows will make its page file about"
SLOWER = re.compile(r"runs slower because drive C: .* Free about (\d+) GB on C:")
# 25 GB free on a 500 GB drive: the page file can grow by 24 GB, 19 GB of that would leave under 20 GB.
SHORT = {"pagefile_growth": 24 * 1024, "pagefile_held": 19 * 1024}
ROOM = {"pagefile_growth": 24 * 1024, "pagefile_held": 0}


def _drive(free_gb):
    """What the page file can grow by on a 500 GB drive with this much free space (64 GB of RAM)."""
    growth = min(56 * 1024, (free_gb - 1) * 1024)
    spare = (free_gb - 20) * 1024
    return {
        "pagefile_growth": growth,
        "pagefile_held": max(0, growth - max(0, spare)),
        "pagefile_below": max(0, -spare),
    }


CARD_ARGS = ("-c", "--parallel", "-ngl", "--spec-type", "--cache-type-k", "--fit-target")


def _pc(vram_gb, name, compute, ram_mib, free_gb, **more):
    limit = ram_mib + 4915
    used = ram_mib - free_gb * 1024 + 3072
    return {
        "cuda_card": (f"NVIDIA GeForce RTX {name}", compute),
        "total_mib": vram_gb * 1024,
        "free_mib": vram_gb * 1024 - 750,
        "ram_mib": ram_mib,
        "avail_mib": free_gb * 1024,
        "commit_mib": (limit - used, limit),
        **more,
    }


_5090 = (32, "5090", "12.0", 64943, 40)
_5060 = (16, "5060 Ti", "12.0", 64943, 40)
_4070 = (12, "4070", "8.9", 32175, 28)
_4090 = (24, "4090", "8.9", 32175, 22)
_5090_SMALL = (32, "5090", "12.0", 32175, 22)
_TYPED_CHATS = {"extra_args": ["--cache-ram", "8192"]}
_TYPED_NONE = {"extra_args": ["--load-mode", "none"]}
CASES = {
    "experts": (QWEN4, _5090, {}),
    "chats": ("muse_glimmer_q4kxl", _4090, {}),
    "needed": ("muse_glimmer_q4kxl", _5090_SMALL, {}),
    "typed_chats": ("muse_glimmer_q4kxl", _4090, _TYPED_CHATS),
    "typed_none": (QWEN4, _5090, _TYPED_NONE),
}


def _plans(tmp_path, models, cases):
    cells, profiles = {}, {}
    for key, (model, pc, more) in cases.items():
        profile = "_".join(map(str, key))
        ram = 64 if pc[3] > 40000 else 32
        cells[key] = H.cell_from_id(f"cuda-win|{model}|v{pc[0]}|g4|r{ram}|{profile}")
        profiles[profile] = _pc(*pc, **more)
    batch = (list(cells.values()), {}, {})
    rows = H.run_plans([batch], models, str(tmp_path), H.usable_cpus(), profiles)[0]
    return {key: rows[cell["id"]] for key, cell in cells.items()}


def _value(argv, flag):
    return next((argv[i + 1] for i in range(len(argv) - 2, -1, -1) if argv[i] == flag), None)


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_short_drive_costs_only_what_the_load_can_do_without(tmp_path):
    models = str(tmp_path / "models")
    H.materialize(models)
    plan = _plans(
        tmp_path,
        models,
        {
            (name, drive): (model, pc, {**growth, **more})
            for name, (model, pc, more) in CASES.items()
            for drive, growth in (("room", ROOM), ("short", SHORT))
        },
    )
    for name in CASES:
        room, short = plan[name, "room"], plan[name, "short"]
        assert room["argv"] and short["argv"], name
        for flag in CARD_ARGS:
            assert _value(room["argv"], flag) == _value(short["argv"], flag), (name, flag)
        assert LINE not in (room["warning"] or "")

    # The saved chats go first, the experts stay locked in RAM.
    for drive in ("room", "short"):
        assert _value(plan["experts", drive]["argv"], "--load-mode") == "none"
    chats = [int(_value(plan["experts", d]["argv"], "--cache-ram")) for d in ("room", "short")]
    assert chats[1] < chats[0]

    assert _value(plan["chats", "room"]["argv"], "--cache-ram") == "8192"
    assert 0 < int(_value(plan["chats", "short"]["argv"], "--cache-ram")) < 8192

    # The model alone needs the space: it still loads, and Studio says so.
    assert LINE in plan["needed", "short"]["warning"]

    assert _value(plan["typed_chats", "short"]["argv"], "--cache-ram") == "8192"
    assert _value(plan["typed_none", "short"]["argv"], "--load-mode") == "none"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_named_space_brings_the_locked_experts_back(tmp_path):
    models = str(tmp_path / "models")
    H.materialize(models)

    def plan(free_gb):
        more = (QWEN4, _4070, _drive(free_gb))
        return _plans(tmp_path, models, {("drive", str(free_gb)): more})["drive", str(free_gb)]

    def locked(row):
        return (
            _value(row["argv"], "--load-mode") == "none"
            or row["env_added"].get("GGML_CUDA_REGISTER_HOST") != "0"
        )

    short = plan(8)
    named = SLOWER.search(short["warning"] or "")
    assert named and not locked(short)
    freed = plan(8 + int(named[1]))
    assert locked(freed) and "slower" not in (freed["warning"] or "")
    for flag in CARD_ARGS:
        assert _value(short["argv"], flag) == _value(freed["argv"], flag), flag


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_rest_of_the_plan_stays_as_it_is(tmp_path):
    models = str(tmp_path / "models")
    H.materialize(models)
    cards = {
        "locked": (QWEN4, _4070, {}),
        "mapped": (QWEN4, (16, "5060 Ti", "12.0", 32175, 22), {}),
        "typed_mmap": (QWEN4, (12, "3060", "8.6", 32175, 28), {"load_mode": "mmap"}),
        "limit": (QWEN4, _4070, {"lib_names": ["LLAMA_MOE_CACHE_PIN_MAX_MIB"]}),
        "off": (QWEN4, _4070, {"env": {"UNSLOTH_WINDOWS_COMMIT_PLAN": "0"}}),
    }
    plan = _plans(
        tmp_path,
        models,
        {
            (name, free, rule): (
                model,
                pc,
                {**_drive(free), **({} if rule == "new" else {"pagefile_held": 0}), **more},
            )
            for name, (model, pc, more) in cards.items()
            for free in (8, 15)
            for rule in ("old", "new")
        },
    )
    for name in cards:
        for free in (8, 15):
            old, new = plan[name, free, "old"], plan[name, free, "new"]
            for flag in (*CARD_ARGS, "--moe-cache-mib", "--ubatch-size", "--fit"):
                assert _value(old["argv"], flag) == _value(new["argv"], flag), (name, free, flag)
            chats = [int(_value(r["argv"], "--cache-ram") or 8192) for r in (old, new)]
            assert chats[1] <= chats[0], (name, free)
    off = [plan["off", 8, rule] for rule in ("old", "new")]
    assert off[0]["env_added"].keys() == off[1]["env_added"].keys()
    assert _value(off[0]["argv"], "--cache-ram") == _value(off[1]["argv"], "--cache-ram")
    limit = plan["limit", 15, "new"]["env_added"]["LLAMA_MOE_CACHE_PIN_MAX_MIB"]
    assert int(limit) >= 1024


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_pc_of_issue_28524_keeps_20_gb_free(tmp_path):
    """RTX 5080, 32 GB of RAM: 36.6 of 42.1 GB committed with the model loaded, 13 GB of RAM free, 26 GB on C:."""
    models = str(tmp_path / "models")
    H.materialize(models)
    ram, page_file, others = 31846, 3072, 18534
    growth = 25 * 1024
    pc = {
        "cuda_card": ("NVIDIA GeForce RTX 5080", "12.0"),
        "total_mib": 16303,
        "free_mib": 15100,
        "ram_mib": ram,
        "avail_mib": 16 * 1024,
        "commit_mib": (ram + page_file - others, ram + page_file),
        "pagefile_growth": growth,
    }
    held = {"room": 0, "short": growth - 6 * 1024}
    names = ("qwen35_9b_q4kxl", "muse_glimmer_q4kxl")
    cells = {
        (name, drive): H.cell_from_id(f"cuda-win|{name}|v16|g4|r32|{drive}")
        for name in names
        for drive in held
    }
    profiles = {drive: {**pc, "pagefile_held": mib} for drive, mib in held.items()}
    batch = (list(cells.values()), {}, {})
    rows = H.run_plans([batch], models, str(tmp_path), H.usable_cpus(), profiles)[0]
    for name in names:
        room, short = (rows[cells[name, drive]["id"]]["argv"] for drive in held)
        assert int(_value(short, "--cache-ram")) < int(_value(room, "--cache-ram") or 8192), name
        for argv in (room, short):
            at = argv.index("--cache-ram") if "--cache-ram" in argv else len(argv)
            del argv[at : at + 2]
        for flag in (*CARD_ARGS, "--fit", "--ubatch-size", "--load-mode"):
            assert _value(room, flag) == _value(short, flag), (name, flag)
