# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#28207: "Keep model in GPU memory" locks the mapped experts in RAM, and llama.cpp then read them from disk."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BACKEND_DIR = _TESTS_DIR.parent
for _p in (str(_BACKEND_DIR), str(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402
from test_launch_plan_page_file_drive import _drive  # noqa: E402

DIO = "LLAMA_MOE_CACHE_DIRECT_IO"
SWITCH = "UNSLOTH_MOE_CACHE_LOCKED_RAM"
PIN_IS_LOCK = "UNSLOTH_MOE_CACHE_PIN_IS_LOCK"
REGISTER = "GGML_CUDA_REGISTER_HOST"
_CARD = {"total_mib": 8192, "free_mib": 6811, "ram_mib": 31831}
PROFILES = {
    "locked": {**_CARD, "avail_mib": 24000, "keep_resident": True},
    "locked_short": {**_CARD, "avail_mib": 13000, "keep_resident": True},
    "unlocked": {**_CARD, "avail_mib": 24000},
}
MORE = {
    "locked_tight": {**_CARD, "avail_mib": 19000, "keep_resident": True},
    "locked_much": {**_CARD, "ram_mib": 65000, "avail_mib": 52000, "keep_resident": True},
    "unlocked_much": {**_CARD, "ram_mib": 65000, "avail_mib": 52000},
}
_RTX3070 = {
    "cuda_card": ("NVIDIA GeForce RTX 3070", "8.6"),
    "total_mib": 8192,
    "free_mib": 7109,
    "ram_mib": 31868,
    "keep_resident": True,
}
_DRIVE_SHORT = {
    "commit_mib": (28467, 37090),
    "pagefile_growth": 4096,
    "pagefile_held": 4096,
    "pagefile_below": 15360,
    "pagefile_lock_held": 4096,
    "pagefile_lock_below": 5120,
}
SAME = {
    "late_lock": {**_RTX3070, "avail_mib": 18318},
    "picked_mmap": {**_RTX3070, "avail_mib": 29760, "load_mode": "mmap"},
    "picked_dio": {**_RTX3070, "avail_mib": 29760, "load_mode": "dio"},
    "typed_mmap": {**_RTX3070, "avail_mib": 29760, "extra_args": ["--load-mode", "mmap"]},
    "typed_no_host": {**_RTX3070, "avail_mib": 29760, "extra_args": ["--no-host"]},
    "typed_mlock": {**_RTX3070, "avail_mib": 29760, "extra_args": ["--mlock"]},
    "drive_picked_mmap": {**_RTX3070, "avail_mib": 26624, **_DRIVE_SHORT, "load_mode": "mmap"},
    "drive_typed_chats": {
        **_RTX3070,
        "avail_mib": 26624,
        **_DRIVE_SHORT,
        "extra_args": ["--cache-ram", "8192"],
    },
}
_TYPED = {**_CARD, "keep_resident": True, "extra_args": ["--moe-cache-mib", "3000"]}
TYPED = {
    "typed": {**_TYPED, "avail_mib": 24000},
    "typed_short": {**_TYPED, "avail_mib": 13000},
}
CELLS = [
    f"{group}|qwen4_35b_a3b_iq3xxs|v8|g4|r32|{name}"
    for group in ("cuda-linux", "cuda-win")
    for name in PROFILES
]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_locked_experts_are_read_from_ram(tmp_path):
    on, off, user = H.plan_variants(
        tmp_path,
        [
            (CELLS, {PIN_IS_LOCK: "0"}),
            (CELLS, {PIN_IS_LOCK: "0", SWITCH: "0"}),
            (CELLS, {PIN_IS_LOCK: "0", DIO: "1"}),
        ],
        profiles = PROFILES,
    )
    for cell in CELLS:
        row, summ, argv = on[cell]
        name = cell.rsplit("|", 1)[1]
        assert (H.flag(argv, "--load-mode") == "mmap+mlock") == name.startswith("locked"), summ
        if name != "locked_short":
            assert H.flag(argv, "--moe-cache-mib") == "auto", summ
        assert row["env_added"].get(DIO) == ("0" if name == "locked" else None), (cell, summ)
        assert DIO not in off[cell][0]["env_added"], cell
        assert user[cell][0]["env_added"].get(DIO) != "0", cell
        assert argv == off[cell][2]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
@pytest.mark.parametrize("group", ["cuda-linux", "cuda-win"])
def test_the_setting_keeps_the_pinned_expert_cache(tmp_path, group):
    profiles = {**PROFILES, **MORE}
    cells = {name: f"{group}|qwen4_35b_a3b_iq3xxs|v8|g4|r32|{name}" for name in profiles}
    [plans] = H.plan_variants(tmp_path, [(list(cells.values()), {})], profiles = profiles)
    plan = {name: plans[cell] for name, cell in cells.items()}
    argv = {name: row[2] for name, row in plan.items()}

    assert H.flag(argv["unlocked_much"], "--load-mode") == "none", plan["unlocked_much"][1]
    assert H.flag(argv["unlocked_much"], "--moe-cache-mib") == "auto"
    assert argv["locked_much"] == argv["unlocked_much"]

    if group == "cuda-win":
        assert argv["locked"] == argv["unlocked"]
        assert plan["locked"][0]["env_added"] == plan["unlocked"][0]["env_added"]
        assert REGISTER not in plan["locked"][0]["env_added"]
    else:
        assert H.flag(argv["locked"], "--load-mode") == "mmap+mlock"

    tight = plan["locked_tight"]
    assert H.flag(argv["locked_tight"], "--load-mode") == "mmap+mlock", tight[1]
    assert H.flag(argv["locked_tight"], "--moe-cache-mib") == "auto", tight[1]
    assert tight[0]["env_added"].get(DIO) == "0", tight[1]
    if group == "cuda-win":
        assert tight[0]["env_added"].get("LLAMA_MOE_CACHE_DEVICE") == "0", tight[1]
    assert H.flag(argv["locked_short"], "--load-mode") == "mmap+mlock"


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_launch_that_keeps_the_lock_stays_as_it_was(tmp_path):
    cells = [f"cuda-win|qwen4_35b_a3b_iq3xxs|v8|g4|r32|{name}" for name in SAME]
    new, old = H.plan_variants(tmp_path, [(cells, {}), (cells, {PIN_IS_LOCK: "0"})], profiles = SAME)
    for cell in cells:
        assert sorted(new[cell][2]) == sorted(old[cell][2]), (cell, new[cell][1], old[cell][1])
        assert new[cell][0]["env_added"] == old[cell][0]["env_added"], cell
        assert new[cell][2].count("mmap+mlock") == 1, cell
        assert "--mlock" not in new[cell][2], cell


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_full_page_file_drive_brings_the_lock_back(tmp_path):
    pc = {**_RTX3070, "avail_mib": 26624, **_DRIVE_SHORT}
    room = {"pagefile_growth": 39936, "pagefile_held": 0, "pagefile_lock_held": 0}
    profiles = {"drive_room": {**pc, **room}, "drive_short": pc}
    cells = [f"cuda-win|qwen4_35b_a3b_iq3xxs|v8|g4|r32|{name}" for name in profiles]
    [plans] = H.plan_variants(tmp_path, [(cells, {})], profiles = profiles)
    room, short = (plans[cell] for cell in cells)
    assert H.flag(room[2], "--load-mode") == "none", room[1]
    assert short[0]["env_added"].get(REGISTER) == "0", short[1]
    assert H.flag(short[2], "--load-mode") == "mmap+mlock", short[1]
    assert short[0]["env_added"].get(DIO) == "0", short[1]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_full_page_file_drive_keeps_the_lookups_on_the_card(tmp_path):
    profile = {
        "cuda_card": ("NVIDIA GeForce RTX 3060", "8.6"),
        "total_mib": 12288,
        "free_mib": 11254,
        "ram_mib": 64636,
        "avail_mib": 20000,
        "keep_resident": True,
        **_drive(16),
        "commit_mib": (21843, 69551),
    }
    cell = "cuda-win|gemma4_26b_a4b_q4kxl|v12|g4|r64|drive_16"
    new, old = H.plan_variants(
        tmp_path, [([cell], {}), ([cell], {PIN_IS_LOCK: "0"})], profiles = {"drive_16": profile}
    )
    assert sorted(new[cell][2]) == sorted(old[cell][2]), (new[cell][1], old[cell][1])
    assert new[cell][0]["env_added"] == old[cell][0]["env_added"]
    assert H.flag(new[cell][2], "--load-mode") == "mmap+mlock", new[cell][1]
    assert not {REGISTER, "LLAMA_MOE_CACHE_DEVICE"} & set(new[cell][0]["env_added"]), new[cell][1]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_host_lookups_keep_the_lock_where_half_the_ram_is_too_small(tmp_path):
    card = {
        "cuda_card": ("NVIDIA GeForce RTX 3060", "8.6"),
        "total_mib": 12288,
        "free_mib": 11254,
        "avail_mib": 20000,
        "keep_resident": True,
    }
    profiles = {"ram_32": {**card, "ram_mib": 31868}, "ram_40": {**card, "ram_mib": 40000}}
    cells = [f"cuda-win|gemma4_26b_a4b_q4kxl|v12|g4|r32|{name}" for name in profiles]
    new, old = H.plan_variants(
        tmp_path, [(cells, {}), (cells, {PIN_IS_LOCK: "0"})], profiles = profiles
    )
    small, large = cells
    assert H.flag(new[small][2], "--load-mode") == "mmap+mlock", new[small][1]
    assert sorted(new[small][2]) == sorted(old[small][2]), (new[small][1], old[small][1])
    assert new[small][0]["env_added"] == old[small][0]["env_added"]
    assert H.flag(new[large][2], "--load-mode") is None, new[large][1]
    assert H.flag(new[large][2], "--moe-cache-mib") == "auto", new[large][1]


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_typed_cache_size_counts_too(tmp_path):
    cells = {name: f"cuda-win|qwen4_35b_a3b_iq3xxs|v8|g4|r32|{name}" for name in TYPED}
    [plans] = H.plan_variants(tmp_path, [(list(cells.values()), {})], profiles = TYPED)
    for name, cell in cells.items():
        row, summ, argv = plans[cell]
        assert H.flag(argv, "--moe-cache-mib") == "3000", summ
        assert H.flag(argv, "--load-mode") == "mmap+mlock", summ
        assert row["env_added"].get(DIO) == ("0" if name == "typed" else None), summ


@pytest.mark.parametrize(
    "avail_mib,lazy_gib,expected",
    [(20992, 0, True), (20991, 0, False), (10752, 10, True), (10751, 10, False), (None, 0, False)],
)
def test_the_weights_that_are_locked_have_to_fit(monkeypatch, avail_mib, lazy_gib, expected):
    backend = lc.LlamaCppBackend.__new__(lc.LlamaCppBackend)
    monkeypatch.setattr(backend, "_host_ram_budget_mib", lambda: avail_mib)
    monkeypatch.setattr(backend, "_get_gguf_size_bytes", lambda _path: 20 << 30)
    assert backend._mlock_fits_ram("m.gguf", lazy_gib << 30) is expected
    monkeypatch.setattr(backend, "_get_gguf_size_bytes", lambda _path: 0)
    assert backend._mlock_fits_ram("m.gguf", 0) is False


ARGV = ["llama-server", "-m", "m.gguf", "--load-mode", "mmap+mlock", "--moe-cache-mib", "auto"]


@pytest.mark.parametrize(
    "argv,env,expected",
    [
        (ARGV, {}, True),
        ([*ARGV[:3], "--mlock", *ARGV[5:]], {}, True),
        (ARGV[:5], {}, False),
        ([*ARGV[:-1], "0"], {}, False),
        ([*ARGV[:3], *ARGV[5:]], {}, False),
        ([*ARGV[:4], "mmap", *ARGV[5:]], {}, False),
        ([*ARGV[:4], "none", *ARGV[5:]], {}, False),
        ([*ARGV, "--load-mode", "mmap"], {}, False),
        (ARGV, {DIO: "1"}, False),
        (ARGV, {DIO: "0"}, False),
        (ARGV, {DIO: ""}, True),
        (ARGV, {SWITCH: "off"}, False),
        (ARGV, {lc._MOE_CACHE_DIRECT_IO_GUARD_ENV: "off"}, False),
    ],
)
def test_only_a_locked_mapped_cache_launch(argv, env, expected):
    assert lc._moe_cache_reads_locked_experts(argv, env) is expected


@pytest.mark.parametrize(
    "argv,env,registers,expected",
    [
        (ARGV, {}, False, True),
        ([*ARGV[:4], "none", *ARGV[5:]], {}, False, True),
        ([*ARGV[:3], *ARGV[5:]], {}, True, True),
        ([*ARGV[:3], *ARGV[5:]], {}, False, False),
        ([*ARGV[:3], *ARGV[5:]], {REGISTER: "0"}, True, False),
        ([*ARGV[:3], *ARGV[5:]], {"LLAMA_MOE_CACHE_DEVICE": "0"}, True, False),
        (ARGV[:3], {}, True, False),
    ],
)
def test_what_keeps_the_weights_in_ram(argv, env, registers, expected):
    assert lc._weights_stay_in_ram(argv, env, registers) is expected


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
@pytest.mark.parametrize("group", ["cuda-linux", "cuda-win"])
def test_dont_reserve_ram_keeps_the_expert_cache_on_the_mapped_file(tmp_path, group):
    profiles = {
        "auto": {**_CARD, "ram_mib": 65000, "avail_mib": 52000},
        "mapped": {**_CARD, "ram_mib": 65000, "avail_mib": 52000, "no_ram_reserve": True},
        "mapped_less": {**_CARD, "avail_mib": 19000, "no_ram_reserve": True},
    }
    typed = {**profiles["mapped"], "load_mode": "mmap"}
    profiles["typed"] = typed
    cells = [f"{group}|qwen4_35b_a3b_iq3xxs|v8|g4|r32|{name}" for name in profiles]
    [plans] = H.plan_variants(tmp_path, [(cells, {})], profiles = profiles)
    auto, mapped, mapped_less, picked = (plans[cell][2] for cell in cells)
    assert H.flag(auto, "--load-mode") == "none"
    for argv in (mapped, mapped_less):
        assert "--no-mmap" not in argv
        assert H.flag(argv, "--load-mode") is None
        assert H.flag(argv, "--moe-cache-mib") == "auto"
    assert H.flag(mapped, "-c") == H.flag(auto, "-c")
    # A load mode picked by the user keeps its launch: no cache, and the longer context.
    assert H.flag(picked, "--load-mode") == "mmap"
    assert H.flag(picked, "--moe-cache-mib") is None
    assert int(H.flag(picked, "-c")) > int(H.flag(mapped, "-c"))


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
@pytest.mark.parametrize("group", ["cuda-linux", "cuda-win"])
def test_dont_reserve_ram_keeps_the_context_of_inkling(tmp_path, group):
    # One slot of Inkling 2 keeps no attention mask, wherever the experts lie.
    room = {**H.PROFILES["ink_r15"], "ram_mib": 65000, "avail_mib": 52000}
    profiles = {"auto": room, "mapped": {**room, "no_ram_reserve": True}}
    cells = [
        f"{group}|inkling2_mini_q4kxl|{card}|g4|r64|{name}"
        for card in ("v08", "v10", "v12")
        for name in profiles
    ]
    [plans] = H.plan_variants(tmp_path, [(cells, {})], profiles = profiles)
    argvs = [plans[cell][2] for cell in cells]
    for auto, mapped in zip(argvs[::2], argvs[1::2]):
        assert H.flag(mapped, "--moe-cache-mib") == "auto"
        assert H.flag(mapped, "--load-mode") is None
        assert H.flag(mapped, "-c") == H.flag(auto, "-c")
