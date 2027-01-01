# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An RTX 4090 lends unused chat memory to the expert cache with Qwen4 UD-Q4_K_XL. Everything else keeps its launch."""

from __future__ import annotations

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.xdist_group("qwen4_4090_lends_kv")

LENDS = {
    "LLAMA_KV_LEND": "8192",
    "LLAMA_KV_LEND_KEEP": "2",
    "LLAMA_KV_LEND_SHRINK": "1",
    "LLAMA_KV_LEND_SHRINK_FIRST": "1",
    "LLAMA_KV_LEND_STEP": "8192",
    "LLAMA_KV_LEND_REPLY_ROOM": "1024",
    "LLAMA_SHARE_COMPUTE_BUFFERS": "0",
}
CELL = "cuda-{}|qwen4_35b_a3b_{}|v24|g4|r64|{}"


def _card(
    name = "NVIDIA GeForce RTX 4090",
    sm = "8.9",
    free = 23736,
    **kw,
):
    return {"cuda_card": (name, sm), "free_mib": free, "width": 16, **kw}


LENDING = {
    "auto": _card(),
    "fuller": _card(free = 24109),
    "two": _card(n_parallel = 2),
    "f16": _card(kv = "f16"),
    "ctx": _card(ctx = 131072),
    "same_target": _card(extra_args = ["--fit-target", "1344"]),
}
SAME = {
    "one": _card(n_parallel = 1),
    "three": _card(n_parallel = 3),
    "q8": _card(kv = "q8_0"),
    "short": _card(ctx = 65536),
    "ubatch": _card(n_ubatch = 1024),
    "target": _card(extra_args = ["--fit-target", "1300"]),
    "mtp": _card(extra_args = ["--spec-type", "draft-mtp"]),
    "kv_in_ram": _card(extra_args = ["--no-kv-offload"]),
    "x8": _card(width = 8),
    "desktop": _card(free = 22200),
    "auto_q8": _card(free = 23200),
    "wsl": _card(wsl = True),
    "4090d": _card("NVIDIA GeForce RTX 4090 D"),
    "l4": _card("Tesla L4", total_mib = 23034, free = 22700),
}
OFF = (
    {"UNSLOTH_KV_LEND": "off"},
    {"UNSLOTH_MOE_PROMPT_CHAIN": "off"},
    {"UNSLOTH_MOE_EXPERTS_AT": "off"},
    {"LLAMA_MOE_PROMPT_CHAIN": "2"},
    {"UNSLOTH_MEASURED_RESERVE": "off"},
    {"UNSLOTH_DFLASH_CACHE_FIT_TARGET_MIB": "1024"},
)


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    profiles = {**LENDING, **SAME}
    ids = {k: CELL.format("linux", "q4kxl", k) for k in profiles}
    ids.update(win = CELL.format("win", "q4kxl", "auto"), iq3 = CELL.format("linux", "iq3xxs", "auto"))
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    runs = [(list(ids.values()), env, release) for env in ({}, OFF[0])]
    runs += [([ids["auto"]], env, release) for env in OFF[1:]]
    on, off, *others = H.plan_variants(tmp_path_factory.mktemp("lends"), runs, profiles)
    return {k: (on[i], off[i]) for k, i in ids.items()}, [o[ids["auto"]] for o in others]


@pytest.mark.parametrize("name", LENDING)
def test_the_timed_launch_lends_and_nothing_else_moves(plans, name):
    on, off = plans[0][name]
    env = {k: v for k, v in off[0]["env_added"].items() if k not in OFF[0]}
    assert on[0]["env_added"] == {**env, **LENDS}
    assert on[2] == off[2]
    assert H.flag(on[0]["argv"], "--fit-target") == "1344"
    assert int(H.flag(on[0]["argv"], "-c")) > 65536


@pytest.mark.parametrize("name", [*SAME, "win", "iq3"])
def test_launches_that_were_not_timed_do_not_lend(plans, name):
    on, off = plans[0][name]
    assert "LLAMA_KV_LEND" not in on[0]["env_added"]
    assert on[2] == off[2]


@pytest.mark.parametrize("at", range(len(OFF) - 1), ids = [next(iter(o)) for o in OFF[1:]])
def test_a_switch_that_lending_needs_turns_it_off(plans, at):
    assert "LLAMA_KV_LEND" not in plans[1][at][0]["env_added"]
