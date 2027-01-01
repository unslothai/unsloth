# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.xdist_group("qwen4_desktop_keeps_speed_switches")

CARDS = {
    "5090": ("NVIDIA GeForce RTX 5090", "12.0", 32_607),
    "4080": ("NVIDIA GeForce RTX 4080", "8.9", 16_376),
    "r9700": ("AMD Radeon AI PRO R9700", "gfx1201", 32_624),
}
WHOLE = (
    "GGML_CUDA_Q8_1_ONCE",
    "GGML_CUDA_HC_PRE_FINE",
    "GGML_CUDA_MOE_STEP_TAIL",
    "GGML_CUDA_QSA_INDEX_STEP",
    "GGML_CUDA_QSA_STEP_SELECT",
    "LLAMA_RS_PENDING_FIRST",
    "GGML_CUDA_GET_ROWS_JOIN",
    "LLAMA_ROWS_AHEAD",
)
CHAIN = ("LLAMA_MOE_PROMPT_CHAIN", "LLAMA_MOE_EXPERTS_AT")
# card, file, MiB free with more of the card in use, MiB free of the launch that was timed, switches both have
CASES = {
    "5090_q4": ("5090", "q4kxl", 28_672, 28_673, WHOLE),
    "5090_q4_busy": ("5090", "q4kxl", 28_000, 28_700, WHOLE),
    "5090_iq3": ("5090", "iq3xxs", 27_000, 28_700, WHOLE[:-1]),
    "4080_q4": (
        "4080",
        "q4kxl",
        13_800,
        14_900,
        (*CHAIN, "LLAMA_MOE_PROMPT_CHAIN_LAYER", "GGML_CUDA_HC_UPMIX"),
    ),
    "4080_iq3": (
        "4080",
        "iq3xxs",
        14_700,
        14_900,
        (*CHAIN, "GGML_CUDA_HC_STEP_FUSE", "LLAMA_MOE_CACHE_IDS_IN_PLACE"),
    ),
    "r9700_q4": (
        "r9700",
        "q4kxl",
        28_600,
        28_700,
        ("GGML_HIP_STEP_FUSE", "LLAMA_RS_PENDING_FIRST", "GGML_CUDA_GET_ROWS_JOIN"),
    ),
}
# Free memory that moves with the desktop, or what it leaves for the chats.
MOVES = {"-c", "--cache-ram", "--ctx-checkpoints", "--cache-type-k", "--cache-type-v"}


def _flags(argv):
    argv = [*argv, ""]
    return {a: b for a, b in zip(argv, argv[1:]) if a.startswith("-") and a not in MOVES}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    profiles, cells = {}, {}
    for name, (card, file, busy, timed, _) in CASES.items():
        gpu, sm, total = CARDS[card]
        for side, free in (("busy", busy), ("timed", timed)):
            profile = f"desk_{name}_{side}"
            radeon = sm.startswith("gfx")
            kind = {"card": gpu, "rocm_torch": sm} if radeon else {"cuda_card": (gpu, sm)}
            profiles[profile] = {**kind, "total_mib": total, "free_mib": free}
            group = "rocm-linux" if radeon else "cuda-linux"
            cells[name, side] = f"{group}|qwen4_35b_a3b_{file}_v35|v32|g4|r64|{profile}"
    (rows,) = H.plan_variants(
        tmp_path_factory.mktemp("desktop"),
        [([*cells.values()], {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        profiles,
    )
    return {key: rows[cell][0] for key, cell in cells.items()}


@pytest.mark.parametrize("name", CASES)
def test_a_desktop_on_the_card_takes_no_speed_switch(plans, name):
    busy, timed = plans[name, "busy"], plans[name, "timed"]
    switches = dict.fromkeys(CASES[name][-1])
    for plan in (busy, timed):
        assert {
            k: v for k, v in plan["env_added"].items() if k in switches
        }.keys() == switches.keys()
    assert _flags(busy["argv"])["--parallel"] == _flags(timed["argv"])["--parallel"]
    assert _flags(busy["argv"]).get("--fit-target") == _flags(timed["argv"]).get("--fit-target")


def test_launches_without_the_proven_room_keep_the_old_edge(tmp_path_factory):
    # Studio did not check that the whole model leaves its 3% free, or a typed context or memory limit may use part of it.
    H.needs_fork()
    gpu, sm, total = CARDS["5090"]
    typed = {
        "fit": ("q4kxl", 26_000, {"extra_args": ["--fit", "off"]}),
        "fit_free": ("q4kxl", 28_700, {"extra_args": ["--fit", "off"]}),
        "ctx": ("iq3xxs", 25_000, {"ctx": 262_144}),
        "ctx_free": ("iq3xxs", 28_700, {"ctx": 262_144}),
        "ctx_q4": ("q4kxl", 28_000, {"ctx": 131_072}),
        "limit": ("q4kxl", 28_000, {"env": {"UNSLOTH_VRAM_FRACTION": "1.0"}}),
        "limit_free": ("q4kxl", 28_700, {"env": {"UNSLOTH_VRAM_FRACTION": "1.0"}}),
        "wsl": ("q4kxl", 28_000, {"wsl": True}),
        "windows": ("q4kxl", 28_000, {"kv": "q8_0"}),
        "windows_free": ("q4kxl", 28_700, {"kv": "q8_0"}),
        "windows_ctx": ("q4kxl", 28_000, {"kv": "q8_0", "ctx": 131_072}),
        "windows_limit": ("q4kxl", 28_000, {"env": {"UNSLOTH_VRAM_FRACTION": "1.0"}}),
        "windows_fit": ("q4kxl", 28_000, {"extra_args": ["--fit", "off"]}),
        "windows_iq3": ("iq3xxs", 28_000, {}),
        "windows_kv_in_ram": ("q4kxl", 28_000, {"extra_args": ["--no-kv-offload"], "kv": "q8_0"}),
    }
    profiles = {
        f"typed_{k}": {"cuda_card": (gpu, sm), "total_mib": total, "free_mib": free, **more}
        for k, (_, free, more) in typed.items()
    }
    cells = {
        k: f"cuda-{'win' if k.startswith('windows') else 'linux'}|qwen4_35b_a3b_{file}_v35|v32|g4|r64|typed_{k}"
        for k, (file, _, _) in typed.items()
    }
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    rows, retried = H.plan_variants(
        tmp_path_factory.mktemp("typed"),
        [
            ([*cells.values()], {}, release),
            ([cells["ctx"], cells["ctx_free"]], {}, {**release, "LAUNCH_PLAN_TEXTONLY_RETRY": "1"}),
        ],
        profiles,
    )
    got = {k: {*WHOLE} & {*rows[cell][0]["env_added"]} for k, cell in cells.items()}
    assert got == {
        "fit": set(),
        "fit_free": {*WHOLE},
        "ctx": set(),
        "ctx_free": {*WHOLE[:-1]},
        "ctx_q4": {"LLAMA_ROWS_AHEAD"},
        "limit": {"LLAMA_ROWS_AHEAD"},
        "limit_free": {*WHOLE},
        "wsl": set(),
        "windows": {*WHOLE} - {"LLAMA_ROWS_AHEAD"},
        "windows_free": {*WHOLE} - {"LLAMA_ROWS_AHEAD"},
        "windows_ctx": set(),
        "windows_limit": set(),
        "windows_fit": set(),
        "windows_iq3": set(),
        "windows_kv_in_ram": set(),
    }
    # The text-only start after a failed projector follows the same rule.
    retry = {k: {*WHOLE} & {*retried[cells[k]][0]["retry_env_added"]} for k in ("ctx", "ctx_free")}
    assert retry == {"ctx": set(), "ctx_free": {*WHOLE[:-1]}}


@pytest.mark.parametrize(
    "card, file, free", [("r9700", "q4kxl", 28_600), ("4080", "iq3xxs", 14_700)]
)
def test_wsl2_keeps_the_old_edge(tmp_path, card, file, free):
    H.needs_fork()
    gpu, sm, total = CARDS[card]
    kind = {"card": gpu, "rocm_torch": sm} if card == "r9700" else {"cuda_card": (gpu, sm)}
    group = "rocm-linux" if card == "r9700" else "cuda-linux"
    profiles = {
        f"wsl_{side}": {**kind, "total_mib": total, "free_mib": free, "wsl": side == "wsl"}
        for side in ("wsl", "linux")
    }
    cells = [f"{group}|qwen4_35b_a3b_{file}_v35|v32|g4|r64|{p}" for p in profiles]
    (rows,) = H.plan_variants(tmp_path, [(cells, {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles)
    wsl, linux = ("LLAMA_RS_PENDING_FIRST" in rows[c][0]["env_added"] for c in cells)
    assert (wsl, linux) == (False, True)
