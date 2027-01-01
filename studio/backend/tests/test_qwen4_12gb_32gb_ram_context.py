# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen4 UD-Q4_K_XL on a 12 GB card in a 32 GB PC: 65,536 tokens also while a desktop holds part of the card."""

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.xdist_group("launch_plan_qwen4_12gb_32gb_ram_context")

CASES = {  # profile: (free MiB, more of the profile, context)
    "idle": (11600, {}, "65536"),
    "desk": (10300, {}, "65536"),
    "edge": (10241, {}, "65536"),
    "full": (10240, {}, "32768"),
    "wsl": (11519, {"wsl": True}, "32768"),
    "wslidle": (11600, {"wsl": True}, "65536"),
    "ram": (10300, {"avail_mib": 27700}, "65536"),
    "browser": (10300, {"avail_mib": 27600}, "32768"),  # 27 GiB of free RAM are needed
    "typed": (10300, {"extra_args": ["-c", "32768"]}, "32768"),
    "off": (10300, {"env": {"UNSLOTH_KV_LEND": "off"}}, "32768"),
}
CELL = "cuda-linux|qwen4_35b_a3b_{}|v12|g4|r32|{}".format


# The same card just below the limit starts a context set by hand as before.
TYPED = {"ctx": {"ctx": 32768}, "arg": {"extra_args": ["-c", "32768"]}, "ctx48": {"ctx": 49152}}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    profiles = {k: {"free_mib": free, **more} for k, (free, more, _) in CASES.items()}
    for name, more in TYPED.items():
        for free in (10240, 10800, 11519):
            profiles[f"{name}_{free}"] = {"free_mib": free, "avail_mib": 30720, **more}
    profiles["auto_10240"] = {"free_mib": 10240, "avail_mib": 30720}
    ids = [CELL("q4kxl", k) for k in profiles]
    ids += [CELL("iq3xxs", k) for k in ("desk", "full")]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    work = tmp_path_factory.mktemp("plans")
    return H.plan_variants(work, [(ids, {}, release)], {**H.PROFILES, **profiles})[0]


@pytest.mark.parametrize("name", CASES)
def test_the_context_follows_the_free_memory_of_the_card(plans, name):
    ctx = CASES[name][-1]
    plan = plans[CELL("q4kxl", name)][0]
    lent = plan["env_added"].get("LLAMA_KV_LEND")
    assert (H.flag(plan["argv"], "-c"), lent) == (ctx, "8192" if ctx == "65536" else None)


def test_a_fuller_card_gets_the_launch_of_an_idle_one(plans):
    idle, desk = (plans[CELL("q4kxl", k)][0] for k in ("idle", "desk"))
    assert idle["env_added"].keys() == desk["env_added"].keys()
    assert H.flag(idle["argv"], "--ubatch-size") == H.flag(desk["argv"], "--ubatch-size")


def test_ud_iq3_xxs_was_not_measured_and_stays(plans):
    desk, full = (plans[CELL("iq3xxs", k)][0] for k in ("desk", "full"))
    assert H.flag(desk["argv"], "-c") == H.flag(full["argv"], "-c")


@pytest.mark.parametrize("name", ("ctx", "arg"))
def test_a_typed_32768_keeps_eight_bits_and_the_drafter(plans, name):
    for free in (10240, 10800, 11519):
        plan = plans[CELL("q4kxl", f"{name}_{free}")][0]
        for flag in ("-c", "--cache-type-k", "--spec-type", "--ubatch-size"):
            want = H.flag(plans[CELL("q4kxl", "auto_10240")][0]["argv"], flag)
            assert H.flag(plan["argv"], flag) == want, (free, flag)
        assert "LLAMA_KV_LEND" not in plan["env_added"], free
