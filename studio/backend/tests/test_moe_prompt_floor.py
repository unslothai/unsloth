# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Gemma 4 26B and Qwen3.5 35B with an expert cache: one chat that filled the context left 145 MiB of a 12 GB
card under Linux."""

from __future__ import annotations

import _launch_plan_harness as H
import pytest

from core.inference import llama_cpp as lc

pytestmark = pytest.mark.xdist_group("moe_prompt_floor")

SWITCH = "UNSLOTH_MOE_PROMPT_FLOOR"
FLOOR, RETRY, POOL = lc._LM_GROW_FLOOR_ENV, lc._LM_LEND_RETRY_ENV, lc._LM_POOL_ENV
GEMMA, E4B = "gemma4_26b_a4b_q4kxl", "gemma4_e4b_q4kxl"
QWEN35, QWEN36 = "qwen35_35b_a3b_q4kxl", "qwen36_35b_a3b_q4kxl"


def _card(name, family, total, free, **more):
    return {
        "cuda_card": (f"NVIDIA GeForce {name}", family),
        "total_mib": total,
        "free_mib": free,
        **more,
    }


RTX3070 = _card("RTX 3070", "8.6", 8192, 7900)
RTX3080 = _card("RTX 3080", "8.6", 10240, 9900)
RTX3060 = _card("RTX 3060", "8.6", 12288, 11900)
RTX4080 = _card("RTX 4080", "8.9", 16376, 15900, ctx = 262144)
BUSY = {"free_mib": 11420, "cuda_free_mib": 11900, "cuda_sm_count": 28}
# system, model, card, the floor
CASES = {
    "8gb": ("linux", GEMMA, RTX3070, "304"),
    "10gb": ("linux", GEMMA, RTX3080, "304"),
    "12gb": ("linux", GEMMA, RTX3060, "304"),
    "typed_ctx": ("linux", GEMMA, {**RTX3060, "ctx": 131072, "n_parallel": 1}, "304"),
    "typed_arg": ("linux", GEMMA, {**RTX3060, "extra_args": ["-c", "98304"]}, "304"),
    "qwen35": ("linux", QWEN35, RTX3060, "304"),
    "qwen35_10gb": ("linux", QWEN35, {**RTX3080, "disable_vision": True}, "304"),
    "qwen35_16gb": ("linux", QWEN35, {**RTX4080, "ctx": 0}, "304"),
    # No expert cache, a launch that has a limit, and values set by hand: as before.
    "has_one": ("linux", GEMMA, RTX4080, ""),
    "qwen36": ("linux", QWEN36, RTX3060, ""),
    "windows": ("win", GEMMA, {**RTX3060, **BUSY}, ""),
    "wsl": ("linux", GEMMA, {**RTX3060, **BUSY, "wsl": True}, ""),
    "qwen35_windows": ("win", QWEN35, {**RTX3060, **BUSY}, ""),
    "typed_floor": ("linux", GEMMA, {**RTX3060, "env": {FLOOR: "0"}}, ""),
    "no_cache": ("linux", E4B, RTX3060, ""),
    "typed_target": ("linux", GEMMA, {**RTX3060, "extra_args": ["--fit-target", "896"]}, ""),
    "typed_target_env": ("linux", GEMMA, {**RTX3060, "env": {"LLAMA_ARG_FIT_TARGET": "896"}}, ""),
    "typed_pool": ("linux", GEMMA, {**RTX3060, "env": {POOL: "128"}}, ""),
    "no_groups": ("linux", GEMMA, {**RTX3060, "env": {"LLAMA_MOE_LAYER_MAJOR": "0"}}, ""),
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    ids = {k: f"cuda-{c[0]}|{c[1]}|v12|g4|r64|{k}" for k, c in CASES.items()}
    runs = [(list(ids.values()), {SWITCH: on}, {"LAUNCH_PLAN_RELEASE": "1"}) for on in ("1", "0")]
    now, was = H.plan_variants(
        tmp_path_factory.mktemp("gemma"), runs, {k: c[2] for k, c in CASES.items()}
    )
    return {k: (now[i], was[i]) for k, i in ids.items()}


@pytest.mark.parametrize("name", CASES)
def test_prompt_groups_leave_memory_free(plans, name):
    """Only llama.cpp's limit for prompt groups changes: no argument, so context, chats, drafter and cache stay."""
    now, was = plans[name]
    assert now[2] == was[2]
    assert ("--moe-cache-mib" in now[2]) == (name != "no_cache")
    env, old = now[0]["env_added"], dict(was[0]["env_added"])
    want = CASES[name][3]
    if want:
        assert FLOOR not in old
        old |= {FLOOR: want, RETRY: "1"}
    old.pop(SWITCH, None)
    env = {k: v for k, v in env.items() if k != SWITCH}
    assert env == old
