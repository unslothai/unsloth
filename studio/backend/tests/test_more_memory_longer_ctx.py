# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""More free video memory must not end in a shorter context without the drafter: Inkling 2 Mini UD-Q3_K_XL on 16 GB."""

import os
import sys

import _launch_plan_harness as H
import pytest

pytestmark = [
    pytest.mark.xdist_group("more_memory_longer_ctx"),
    pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness"),
]

SWITCH = "UNSLOTH_LONGER_CTX_WITH_LESS_CARD"
# The Q3 file's own folder has no drafter: that of the Q4 cell lends it.
DSPARK = "unsloth__Inkling-2-Mini-GGUF__dspark/dspark-Inkling-2-Mini-Q8_0.gguf"
FILES = {"hide": ("mmproj-BF16.gguf",), "more_files": (DSPARK,)}
Q3 = "inkling2_mini_q3kxl|v16|g4|r64"
# First free MiB where the whole model fits the card, and the last one below it.
EDGE = (14701, 14700)


def _card(
    name = "NVIDIA GeForce RTX 5060 Ti",
    cc = "12.0",
    free = 15800,
    total = 16311,
    **more,
):
    return {"cuda_card": (name, cc), "total_mib": total, "free_mib": free, **FILES, **more}


CARDS = {
    "rtx_5060_ti": {},
    "rtx_5080": dict(name = "NVIDIA GeForce RTX 5080", total = 16303),
    "rtx_4060_ti": dict(name = "NVIDIA GeForce RTX 4060 Ti", cc = "8.9", total = 16380, width = 8),
    "rtx_4080": dict(name = "NVIDIA GeForce RTX 4080", cc = "8.9", total = 16376),
}
FREE = (14880, 15400, 15800, 16100)
STAYS = {
    "rtx_a4000": _card("NVIDIA RTX A4000", "8.6", total = 16376),
    "half_used_24gb": _card("NVIDIA GeForce RTX 4090", "8.9", total = 24564),
    "second_card": _card(second_gpu = "NVIDIA GeForce RTX 3060|12288|12020|8.6"),
    "laptop": _card("NVIDIA GeForce RTX 5080 Laptop GPU", total = 16303),
    "rtx_2000_ada": _card("NVIDIA RTX 2000 Ada Generation", "8.9", total = 16380),
    "slow_link": _card(width = 4),
    "wsl": _card(wsl = True),
    "no_drafter_file": _card(more_files = ()),
    "set_ctx": _card(ctx = 65536),
    "set_kv": _card(kv = "q8_0"),
    "set_ubatch": _card(n_ubatch = 1024),
    "set_load_mode": _card(load_mode = "none"),
    "set_chats": _card(n_parallel = 4),
    "set_drafter": _card(spec = "ngram-mod"),
    "after_a_memory_crash": _card(oom_headroom_mib = 1024),
    "llama_cpp_without_lending": _card(lib_without = ("LLAMA_KV_LEND_KEEP",)),
    **{
        "typed" + "_".join(args): _card(extra_args = list(args))
        for args in (
            ("-c", "65536"),
            ("-np", "4"),
            ("-ub", "512"),
            ("-ctk", "q8_0"),
            ("--fit-target", "672"),
            ("-ngl", "99"),
        )
    },
    **{
        name: _card(env = {name: value})
        for name, value in (
            ("LLAMA_ARG_CTX_SIZE", "65536"),
            ("LLAMA_ARG_N_PARALLEL", "4"),
            ("LLAMA_ARG_FIT_TARGET", "672"),
            ("LLAMA_KV_LEND", "0"),
            ("UNSLOTH_MOE_CACHE", "0"),
        )
    },
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    cells = {k: ("cuda-linux|" + Q3, p) for k, p in STAYS.items()}
    cells["other_file"] = ("cuda-linux|inkling2_mini_q4kxl_dspark|v16|g4|r64", _card(more_files = ()))
    cells["vulkan"] = ("vulkan-linux|" + Q3, _card())
    for free in (15400, 15800):
        cells[f"windows_{free}"] = ("cuda-win|" + Q3, _card(free = free))
    for card, own in CARDS.items():
        for free in (*FREE, *EDGE, EDGE[1] - 200):
            cells[f"{card}_{free}"] = ("cuda-linux|" + Q3, _card(**own, free = free))
    cells["failed"] = ("cuda-linux|" + Q3, _card(first_start_fails = True))
    cells["good"] = ("cuda-linux|" + Q3, _card())
    ids = {k: f"{cell}|more_{k}" for k, (cell, _p) in cells.items()}
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    runs = H.plan_variants(
        tmp_path_factory.mktemp("more"),
        [(list(ids.values()), env, release) for env in ({}, {SWITCH: "0"})],
        profiles = {f"more_{k}": p for k, (_c, p) in cells.items()},
    )
    # Each run links the model's files into a folder of its own.
    names = lambda argv: [os.path.basename(x) if x.endswith(".gguf") else x for x in argv]
    return [{k: (names(run[i][2]), run[i][0]["env_added"]) for k, i in ids.items()} for run in runs]


@pytest.mark.parametrize("card", CARDS)
def test_the_launch_of_less_free_memory_wins(plans, card):
    on, off = plans
    first, last = EDGE
    less = off[f"{card}_{last}"]
    assert "draft-dspark" in H.flag(less[0], "--spec-type")
    assert less[1]["LLAMA_KV_LEND"] == "40960"
    for free in (first, *FREE):
        assert on[f"{card}_{free}"] == less, free
    for free in FREE:
        today = off[f"{card}_{free}"][0]
        assert "draft-dspark" not in H.flag(today, "--spec-type")
        assert int(H.flag(today, "-c")) < int(H.flag(less[0], "-c"))
    for free in (last, last - 200):
        name = f"{card}_{free}"
        assert on[name] == off[name], name


@pytest.mark.parametrize("name", [*STAYS, "other_file", "vulkan", "windows_15400", "windows_15800"])
def test_other_launches_stay(plans, name):
    on, off = plans
    assert on[name] == off[name]


def test_a_start_that_fails_ends_in_todays_launch(plans):
    on, off = plans
    assert on["good"] != off["good"]
    assert on["failed"] == off["good"]
