# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 with 8-bit K/V picked on a 32 GB Radeon reads long prompts in larger parts at the same context."""

import _launch_plan_harness as plan
import pytest

pytestmark = pytest.mark.xdist_group("launch_plan")

SWITCH = "UNSLOTH_HIP_Q8_KV_UBATCH"
MASK = ("LLAMA_QSA_BIT_MASK", "LLAMA_QSA_COMPACT_INDEXER", "GGML_HIP_FA_256_GROUP")
ONE = {"kv": "q8_0", "n_parallel": 1}
RAISED = {
    "auto": ({"kv": "q8_0"}, "1024"),
    "typed": ({**ONE, "ctx": 196608}, "2048"),
    "typed_long": ({**ONE, "ctx": 262144}, "1024"),
}
SAME = {
    "f16": {"kv": "f16"},
    "q4": {"kv": "q4_0"},
    "typed_short": {**ONE, "ctx": 131072},
    "two_chats": {"kv": "q8_0", "n_parallel": 2, "ctx": 196608},
    "no_drafter": {**ONE, "ctx": 262144, "spec": "off"},
    "dspark": {**ONE, "ctx": 262144, "spec": "dspark"},
    "dflash": {**ONE, "ctx": 262144, "spec": "dflash"},
    "dflash_2048": {**ONE, "ctx": 196608, "spec": "dflash"},
    "drafter_on_cpu": {**ONE, "ctx": 262144, "extra_args": ("--spec-draft-ngl", "0")},
}
PROFILES = {**{name: profile for name, (profile, _) in RAISED.items()}, **SAME}
MODELS = ("qwen4_35b_a3b_q4kxl", "qwen4_35b_a3b_iq3xxs")


def _cell(
    model,
    profile,
    group = "rocm-linux",
    vram = 32,
):
    return f"{group}|{model}|v{vram}|g4|r64|{profile}"


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    cells = [_cell(m, p) for m in MODELS for p in PROFILES]
    cells += [
        _cell(m, "auto", group, vram)
        for m in MODELS
        for group, vram in (
            ("rocm-linux", 16),
            ("rocm-linux", 24),
            ("rocm-win", 32),
            ("vulkan-linux", 32),
            ("cuda-linux", 32),
        )
    ]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    return plan.plan_variants(
        tmp_path_factory.mktemp("picked_q8"),
        [(cells, {}, release), (cells, {SWITCH: "0"}, release)],
        PROFILES,
    )


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("name", RAISED)
def test_long_prompts_are_read_in_larger_parts_at_the_same_context(plans, model, name):
    (on, off), cid = plans, _cell(model, name)
    now, was = on[cid][2], off[cid][2]
    ubatch = RAISED[name][1]
    if model.endswith("iq3xxs") and name != "auto":
        # Even 2048 with today's mask fits beside these contexts.
        assert now == was and plan.flag(was, "--ubatch-size") == "2048"
        return
    assert (plan.flag(was, "--ubatch-size"), plan.flag(now, "--ubatch-size")) == (None, ubatch)
    assert plan.flag(now, "--spec-draft-n-ubatch") == "512"
    for flag in ("-c", "--parallel", "--spec-type", "--spec-draft-n-max", "--cache-type-k"):
        assert plan.flag(now, flag) == plan.flag(was, flag), flag
    assert all(on[cid][0]["env_added"].get(env) == "1" for env in MASK)
    assert not any(env in off[cid][0]["env_added"] for env in MASK)


def test_every_other_launch_stays(plans):
    on, off = plans
    raised = {_cell(m, p) for m in MODELS for p in RAISED}
    for cid in set(on) - raised:
        assert on[cid][1:] == off[cid][1:], cid
        assert on[cid][0]["env_added"] == off[cid][0]["env_added"], cid
