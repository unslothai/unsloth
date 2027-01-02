# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import math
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
SLOWER = re.compile(
    r"runs slower(?:, down to half the speed)?, because drive C: .* Free about (\d+) GB on C:"
)
SHORT = {
    "pagefile_growth": 24 * 1024,
    "pagefile_held": 19 * 1024,
    "pagefile_lock_held": 9 * 1024,
}
ROOM = {"pagefile_growth": 24 * 1024, "pagefile_held": 0}


def _drive(free_gb):
    growth = min(56 * 1024, (free_gb - 1) * 1024)
    spare, lock_spare = (free_gb - 20) * 1024, (free_gb - 10) * 1024
    return {
        "pagefile_growth": growth,
        "pagefile_held": max(0, growth - max(0, spare)),
        "pagefile_below": max(0, -spare),
        "pagefile_lock_held": max(0, growth - max(0, lock_spare)),
        "pagefile_lock_below": max(0, -lock_spare),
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


def _plans(tmp_path, models, cases, **harness_env):
    cells, profiles = {}, {}
    for key, (model, pc, more) in cases.items():
        profile = "_".join(map(str, key))
        ram = 64 if pc[3] > 40000 else 32
        cells[key] = H.cell_from_id(f"cuda-win|{model}|v{pc[0]}|g4|r{ram}|{profile}")
        profiles[profile] = _pc(*pc, **more)
    batch = (list(cells.values()), {}, harness_env)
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

    for drive in ("room", "short"):
        assert _value(plan["experts", drive]["argv"], "--load-mode") == "none"
    chats = [int(_value(plan["experts", d]["argv"], "--cache-ram")) for d in ("room", "short")]
    assert chats[1] <= chats[0]

    for drive in ("room", "short"):
        assert 256 <= int(_value(plan["chats", drive]["argv"], "--cache-ram")) <= 2048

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
def test_the_experts_stay_locked_down_to_half_the_free_space(tmp_path):
    models = str(tmp_path / "models")
    H.materialize(models)
    plan = _plans(
        tmp_path, models, {("drive", str(gb)): (QWEN4, _4070, _drive(gb)) for gb in range(8, 41, 4)}
    )
    kept = []
    for gb in range(8, 41, 4):
        row = plan["drive", str(gb)]
        warning = row["warning"] or ""
        locked = row["env_added"].get("GGML_CUDA_REGISTER_HOST") != "0"
        assert locked != bool(SLOWER.search(warning)), gb
        if locked and LINE in warning:
            assert re.search(r"Free about \d+ GB on C:, or move the page file", warning), gb
            grown = int(re.search(LINE + r" (\d+) GB", warning)[1])
            assert gb - grown >= 9, gb
            assert _value(row["argv"], "--cache-ram") == "0", gb
            kept.append(gb)
    assert kept and "slower" in plan["drive", "8"]["warning"]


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
            assert chats[1] <= chats[0] or SLOWER.search(new["warning"] or ""), (name, free)
    off = [plan["off", 8, rule] for rule in ("old", "new")]
    assert off[0]["env_added"].keys() == off[1]["env_added"].keys()
    assert _value(off[0]["argv"], "--cache-ram") == _value(off[1]["argv"], "--cache-ram")
    limit = plan["limit", 8, "new"]
    assert int(limit["env_added"]["LLAMA_MOE_CACHE_PIN_MAX_MIB"]) >= 1024
    assert "runs slower, because drive C:" in limit["warning"]
    assert "runs slower, down to half the speed" in plan["locked", 8, "new"]["warning"]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
@pytest.mark.parametrize(
    "backend, name",
    [
        ("cuda", "GGML_CUDA_REGISTER_HOST"),
        ("cuda", "LLAMA_MOE_CACHE_DEVICE"),
        ("rocm", "LLAMA_MOE_CACHE_MATERIALIZE"),
    ],
)
def test_a_typed_lock_stays(tmp_path, backend, name):
    models = str(tmp_path / "models")
    H.materialize(models)
    model, pc = QWEN4, _pc(*_4070, **_drive(8))
    if backend == "rocm":
        model, pc = "gemma4_26b_a4b_q4kxl", _pc(*_4070[:4], 22, **_drive(15))
        del pc["cuda_card"]
        pc.update(card = "AMD Radeon RX 7700 XT", rocm_torch = "gfx1101")
        pc.update(total_mib = 12272, free_mib = 12122)
        pc["wddm"] = {"own": 12272, "Dedicated Usage": 600, "Shared Usage": 0}
        pc["wddm"]["Total Committed"] = 600
    cells, profiles = {}, {}
    for kind, more in (
        ("own", {}),
        ("typed", {"env": {name: "1"}}),
        ("typed_room", {"env": {name: "1"}, "pagefile_held": 0}),
    ):
        cells[kind] = H.cell_from_id(f"{backend}-win|{model}|v12|g4|r32|{kind}")
        profiles[kind] = {**pc, **more}
    batch = (list(cells.values()), {}, {})
    rows = H.run_plans([batch], models, str(tmp_path), H.usable_cpus(), profiles)[0]
    own, typed, room = (rows[cells[kind]["id"]] for kind in ("own", "typed", "typed_room"))
    assert SLOWER.search(own["warning"])
    assert not SLOWER.search(typed["warning"] or "")
    assert LINE in typed["warning"]
    switches = ("GGML_CUDA_REGISTER_HOST", "LLAMA_MOE_CACHE_DEVICE", "LLAMA_MOE_CACHE_MATERIALIZE")
    assert [typed["env_added"].get(s) for s in switches] == [
        room["env_added"].get(s) for s in switches
    ]
    assert _value(typed["argv"], "--load-mode") == _value(room["argv"], "--load-mode")


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_the_pc_of_issue_28524_keeps_20_gb_free(tmp_path):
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
        assert int(_value(short, "--cache-ram")) <= int(_value(room, "--cache-ram")) <= 2048, name
        for argv in (room, short):
            at = argv.index("--cache-ram") if "--cache-ram" in argv else len(argv)
            del argv[at : at + 2]
        for flag in (*CARD_ARGS, "--fit", "--ubatch-size", "--load-mode"):
            assert _value(room, flag) == _value(short, flag), (name, flag)


RAM, PAGE_FILE, OTHERS = 31846, 3072, 18534
CHAT_NOTICE = re.compile(r"Drive (\w:) .* going back to one reads it again\. Free about (\d+) GB")


def _page_file(
    free_gb,
    disk_gb = 400,
    mode = "system",
    drive = "C:",
):
    from core.inference import llama_cpp as L

    limit = min(3 * RAM, disk_gb * 1024 // 8) if mode == "system" else 0
    growth = max(0, min(limit - PAGE_FILE, (free_gb - 1) * 1024))
    reserve = L._pagefile_drive_reserve_mib(disk_gb * 1024)
    spare, lock_spare = free_gb * 1024 - reserve, free_gb * 1024 - reserve // 2
    held, lock_held = (max(0, growth - max(0, x)) for x in (spare, lock_spare))
    return L._WindowsPagefile(
        mode, growth, False, held, drive, max(0, -spare), lock_held, max(0, -lock_spare)
    )


def _step(
    monkeypatch,
    pagefile,
    *,
    card_mib = 14300,
    chat_mib = 4390,
    typed = False,
    chats_mib = 8192,
    **more,
):
    from core.inference import llama_cpp as L

    monkeypatch.setattr(L.sys, "platform", "win32")
    monkeypatch.setattr(L, "_windows_pagefile_state", lambda: pagefile)
    limit = RAM + (0 if pagefile and pagefile.mode == "none" else PAGE_FILE)
    monkeypatch.setattr(L, "_windows_host_commit_headroom_mib", lambda: limit - OTHERS)
    backend = L.LlamaCppBackend()
    backend._sched_commit_fits = True
    monkeypatch.setattr(backend, "_other_sized_cache_mib", lambda: 0)
    monkeypatch.setattr(
        backend, "_windows_launch_commit_bytes", lambda *a, **k: (0, card_mib * 1024**2)
    )
    monkeypatch.setattr(backend, "_one_saved_chat_mib", lambda cmd, env: chat_mib)
    cmd = ["llama-server", "-m", "m.gguf", "-c", "237568", "--parallel", "4"]
    cmd += ["--cache-ram", str(chats_mib)]
    argv, notices = backend._spare_page_file_drive(
        list(cmd), [(0, 15100)], more.get("env", {}), backend = "cuda", own_cache_ram = not typed
    )
    assert argv[:-1] == cmd[:-1]
    assert not any("slower" in note for note in notices)
    return int(argv[-1]), notices


@pytest.mark.parametrize(
    ("load", "limit"),
    [
        ({}, 2048),
        ({"card_mib": 13970, "chat_mib": 3370}, 2048),
        ({"chat_mib": 700}, 700),
        ({"chat_mib": 200}, 0),
        ({"typed": True}, 8192),
        ({"env": {"UNSLOTH_WINDOWS_COMMIT_PLAN": "0"}}, 8192),
        ({"card_mib": 2000}, 8192),
    ],
)
def test_the_saved_chats_of_issue_28524(monkeypatch, load, limit):
    """C: with 26 GB free: v0.1.942 let saved chats make the page file 8 GB larger."""
    assert _step(monkeypatch, _page_file(26), **load) == (limit, [])
    assert _step(monkeypatch, _page_file(300), **load) == (limit, [])


def test_saved_chats_that_are_off_are_not_named(monkeypatch):
    from core.inference import llama_cpp as L

    lines = []
    monkeypatch.setattr(L.logger, "info", lambda text, *args: lines.append(text % args))
    assert _step(monkeypatch, _page_file(5), card_mib = 14900, chats_mib = 0)[0] == 0
    assert not [line for line in lines if "--cache-ram" in line]
    assert _step(monkeypatch, _page_file(5), card_mib = 14900)[0] == 0
    assert len([line for line in lines if "--cache-ram 8192 -> 0" in line]) == 1


@pytest.mark.parametrize("disk_gb", [256, 400, 2048])
def test_the_limit_shrinks_with_the_free_space_of_the_drive(monkeypatch, disk_gb):
    limits = []
    for free_gb in (30, 26, 23, 22, 21, 20, 15, 5):
        size, notices = _step(monkeypatch, _page_file(free_gb, disk_gb))
        limits.append(size)
        assert len(notices) == (size < 2048), (free_gb, notices)
        assert all(CHAT_NOTICE.match(note) for note in notices)
    assert limits == [2048, 2048, 2048, 2048, 1188, 0, 0, 0]


def test_a_model_that_needs_the_last_space_says_it_once(monkeypatch):
    size, notices = _step(monkeypatch, _page_file(15), card_mib = 14900)
    assert size == 0 and len(notices) == 1
    assert LINE in notices[0] and "reads it again" in notices[0]


def test_no_step_is_larger_than_the_space_that_is_gone(monkeypatch):
    from core.inference import llama_cpp as L

    sizes = []
    for spare in range(0, 5 * 1024, 128):
        pagefile = L._WindowsPagefile("system", 24 * 1024, False, 24 * 1024 - spare, "C:", 0)
        sizes.append(_step(monkeypatch, pagefile)[0])
    steps = [b - a for a, b in zip(sizes, sizes[1:])]
    assert sizes[0] == 0 and sizes[-1] == 2048 and min(steps) >= 0
    assert sorted(steps)[-2] <= 128 and max(steps) < 256 + 128


def test_the_named_space_keeps_one_chat(monkeypatch):
    size, notices = _step(monkeypatch, _page_file(21))
    drive, more = CHAT_NOTICE.match(notices[0]).groups()
    assert drive == "C:" and size < 2048
    assert _step(monkeypatch, _page_file(21 + int(more))) == (2048, [])


def test_a_page_file_on_another_drive(monkeypatch):
    size, notices = _step(monkeypatch, _page_file(21, drive = "D:"))
    assert size < 2048 and "Drive D:" in notices[0] and "C:" not in notices[0]


@pytest.mark.parametrize("card_mib", [2000, 9000, 12000, 14300])
def test_a_page_file_that_cannot_grow_counts_only_what_is_free(monkeypatch, card_mib):
    from core.inference import llama_cpp as L
    for pagefile in (L._WindowsPagefile("custom", 0), L._WindowsPagefile("none", 0)):
        limit = RAM + (PAGE_FILE if pagefile.mode == "custom" else 0)
        free = limit - OTHERS - card_mib - L._WINDOWS_SERVER_COMMIT_MIB
        size, notices = _step(monkeypatch, pagefile, card_mib = card_mib)
        assert (size, notices) == (min(8192, free) if free >= 256 else 0, [])


@pytest.mark.parametrize("state", ["unreadable", "partly"])
def test_an_unreadable_page_file_counts_no_growth(monkeypatch, state):
    from core.inference import llama_cpp as L

    pagefile = (
        None if state == "unreadable" else L._WindowsPagefile("system", 20 * 1024, True, 5000, "D:")
    )
    assert _step(monkeypatch, pagefile, card_mib = 9000) == (5464, [])
    assert _step(monkeypatch, pagefile) == (0, [])


def test_an_unreadable_commit_limit_leaves_the_launch(monkeypatch):
    from core.inference import llama_cpp as L

    backend = L.LlamaCppBackend()
    monkeypatch.setattr(L.sys, "platform", "win32")
    monkeypatch.setattr(L, "_windows_pagefile_state", lambda: None)
    monkeypatch.setattr(L, "_windows_host_commit_headroom_mib", lambda: None)
    cmd = ["llama-server", "--cache-ram", "8192"]
    assert backend._spare_page_file_drive(cmd, [], {}, own_cache_ram = True) == (cmd, [])


def test_when_windows_makes_the_page_file_larger(monkeypatch):
    """Measured: 1,932 / 2,049 / 2,148 MiB left of 19,322 / 20,355 / 21,398 on Server 2022, about 260 on Server 2025."""
    from core.inference import llama_cpp as L

    monkeypatch.setattr(L, "_windows_commit_limit_mib", lambda: 19322)
    for build, now, later in ((19045, 1932, 2139), (22631, 1932, 2139), (26100, 1024, 1024)):
        monkeypatch.setattr(L, "_windows_build", lambda build = build: build)
        assert L._pagefile_grows_ahead_mib() == now
        assert L._pagefile_grows_ahead_mib(2076) == later
    monkeypatch.setattr(L, "_windows_build", lambda: 19045)
    monkeypatch.setattr(L, "_windows_commit_limit_mib", lambda: 0)
    assert L._pagefile_grows_ahead_mib(9000) == 1024


@pytest.mark.parametrize("card_mib", [9000, 14300])
@pytest.mark.parametrize("free_gb", [15, 22, 26, 200])
def test_an_older_windows_leaves_the_same_free_space(monkeypatch, card_mib, free_gb):
    from core.inference import llama_cpp as L

    total = RAM + PAGE_FILE
    monkeypatch.setattr(L, "_windows_commit_limit_mib", lambda: total)
    page_file = _page_file(free_gb)
    new, _notices = _step(monkeypatch, page_file, card_mib = card_mib)
    monkeypatch.setattr(L, "_windows_build", lambda: 19045)
    old, notices = _step(monkeypatch, page_file, card_mib = card_mib)
    assert old <= new
    used = OTHERS + card_mib + L._WINDOWS_SERVER_COMMIT_MIB + old
    grown = max(0, math.ceil((used - 0.9 * total) / 0.9)) if used > 0.9 * total else 0
    keeps = grown <= page_file.growth_mib - page_file.held_back_mib + 1
    assert keeps or old == 0 and any(LINE in note for note in notices)
    assert free_gb < 200 or old >= 2048


def test_one_saved_chat_is_priced_as_the_server_saves_it(monkeypatch):
    from core.inference import llama_cpp as L

    backend = L.LlamaCppBackend()
    shape = {"n_layers": 26, "n_kv_heads": 4, "n_heads": 8, "embedding_length": 1152}
    shape.update(kv_key_length = 256, kv_value_length = 256, sliding_window = 512)
    for name, value in shape.items():
        setattr(backend, f"_{name}", value)
    caps = {"found": True, "help_probe_ok": True, "ctx_checkpoints_flag": "--ctx-checkpoints"}
    monkeypatch.setattr(
        backend, "probe_server_capabilities", lambda binary: {**caps, "ctx_checkpoints_default": 32}
    )

    def size(*flags, env = None):
        cmd = ["llama-server", "-c", "16384", "--parallel", "1", *flags]
        return backend._one_saved_chat_mib(cmd, env or {})

    none = size("--ctx-checkpoints", "0")
    whole_mib = backend._estimate_kv_cache_bytes(16384, "f16", swa_full = True) // 1024**2
    assert none < whole_mib
    assert size("--ctx-checkpoints", "0", "--swa-full") >= whole_mib
    assert size("--ctx-checkpoints", "0", env = {"LLAMA_ARG_SWA_FULL": "1"}) >= whole_mib
    # Without a flag the server keeps its own default.
    assert size() == size("--ctx-checkpoints", "32") > size("--ctx-checkpoints", "8") > none
    assert size("--swa-checkpoints", "8") == size("--ctx-checkpoints", "8")
    assert size(env = {"LLAMA_ARG_CTX_CHECKPOINTS": "8"}) == size("--ctx-checkpoints", "8")


def test_experts_in_ram_are_counted_in_full(monkeypatch):
    """Measured with Qwen3.6-35B, a 12 GB card and --load-mode none: 19,241 MiB in RAM, 7,383 MiB on the card."""
    from core.inference import llama_cpp as L

    gib = 1024**3
    backend = L.LlamaCppBackend()
    monkeypatch.setattr(backend, "_gguf_read_bytes", lambda *a, **k: 20 * gib)
    monkeypatch.setattr(backend, "_gguf_tensor_scan", lambda *a, **k: (None, {}, 18 * gib))

    def in_ram(*flags):
        cmd = ["llama-server", "-m", "model.gguf", "-c", "8192", "--fit", "on", *flags]
        card = [(0, 11 * 1024, 12 * 1024)]
        return backend._windows_launch_commit_bytes(
            cmd, card, {}, price_gpu = True, price_displaced = True
        )[0]

    cache = ("--moe-cache-mib", "auto")
    assert in_ram("--load-mode", "none", *cache) >= 18 * gib
    assert in_ram("--load-mode", "none") < 12 * gib
    assert in_ram(*cache) == 0

    # A lookup table in RAM lies there beside all experts, one that is read from its file does not.
    scan = ("qwen4exp", {"per_layer_token_embd.weight": 10 * gib}, 18 * gib)
    monkeypatch.setattr(backend, "_gguf_read_bytes", lambda *a, **k: 32 * gib)
    monkeypatch.setattr(backend, "_gguf_tensor_scan", lambda *a, **k: scan)
    caps = {"found": True, "supports_lazy_mode": True, "lazy_mode_flag": "--lazy-mode"}
    monkeypatch.setattr(backend, "probe_server_capabilities", lambda binary: caps)
    assert in_ram("--load-mode", "none", "--lazy-mode", "off", *cache) == 28 * gib
    assert in_ram("--load-mode", "none", *cache) == 18 * gib


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_groups_of_6144_tokens_need_room_only_on_older_builds(tmp_path):
    """RTX 5070, 64 GB of RAM. An older llama.cpp needs about 65,800 MiB: server, full saved chats, groups, 4 GB."""
    models = str(tmp_path / "models")
    H.materialize(models)
    pc = (12, "5070", "12.0", 65536, 45)
    card = {"free_mib": 11181, "total_mib": 12227}
    new = {"lib_names": ("GGML_SCHED_FIT_CONTEXT",)}
    typed = ["--batch-size", "3072", "--ubatch-size", "1536"]

    def commit(free, growth):
        return {**card, "commit_mib": (free, 69632), "pagefile_growth": growth}

    plan = _plans(
        tmp_path,
        models,
        {
            (name,): (QWEN4, pc, more)
            for name, more in {
                "free": commit(67000, 0),
                "short": commit(65000, 0),
                "grows": commit(50000, 17000),
                "grows_short": commit(50000, 15000),
                "full_drive": {**commit(50000, 17000), "pagefile_held": 3000},
                "unread": card,
                "new_build": {**commit(58000, 0), **new},
                "new_build_unread": {**card, **new},
                "typed": {**commit(65000, 0), "extra_args": typed},
            }.items()
        },
        LAUNCH_PLAN_RELEASE = "1",
    )
    groups = {
        name: (
            _value(row["argv"], "--batch-size"),
            _value(row["argv"], "--fit-target"),
            row["env_added"].get("LLAMA_MOE_PROMPT_JOIN"),
        )
        for (name,), row in plan.items()
    }
    assert groups == {
        "free": ("3072", "1120", "2"),
        "grows": ("3072", "1120", "2"),
        "short": (None, None, None),
        "grows_short": (None, None, None),
        "full_drive": (None, None, None),
        "unread": (None, None, None),
        "new_build": ("3072", "1120", "2"),
        "new_build_unread": ("3072", "1120", "2"),
        "typed": ("3072", None, None),
    }
    for name, like in (("short", "free"), ("typed", "free"), ("grows_short", "grows")):
        for flag in (*CARD_ARGS[:-1], "--ubatch-size", "--cache-ram", "--load-mode"):
            assert _value(plan[(name,)]["argv"], flag) == _value(plan[(like,)]["argv"], flag), flag
