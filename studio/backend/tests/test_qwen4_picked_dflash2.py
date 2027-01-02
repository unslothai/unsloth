# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.xdist_group("qwen4_picked_dflash2")

RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}
OFF = {"UNSLOTH_QWEN4_UBATCH": "0"}
NO_LIMIT = {"UNSLOTH_QSA_ALLFIT_LIMIT": "0"}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    big = {
        "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
        "cpus": 32,
        "phys": 16,
        "width": 16,
        "free_mib": 31856,
        "disable_vision": True,
        "spec": "dflash",
    }
    seen = {**big, "disable_vision": False, "spec": "auto"}
    several = {
        "auto2": {**seen, "n_parallel": 2},
        "auto3": {**seen, "n_parallel": 3},
        "auto4": {**seen, "n_parallel": 4},
        "auto5": {**seen, "n_parallel": 5},
        "auto4_wsl": {**seen, "n_parallel": 4, "wsl": True},
        "auto8": {**seen, "n_parallel": 8},
        "auto16": {**seen, "n_parallel": 16},
        "q8_auto3": {**seen, "n_parallel": 3, "kv": "q8_0"},
        "q8_auto8": {**seen, "n_parallel": 8, "kv": "q8_0"},
        "q5_auto2": {**seen, "n_parallel": 2, "kv": "q5_0"},
        "q5_auto4": {**seen, "n_parallel": 4, "kv": "q5_0"},
        "q5_4": {**seen, "spec": "dflash", "kv": "q5_0", "n_parallel": 4},
        "q5_free": {**seen, "spec": "dflash", "kv": "q5_0"},
        "q8_3": {**seen, "spec": "dflash", "kv": "q8_0", "n_parallel": 3},
        "q8_5": {**seen, "spec": "dflash", "kv": "q8_0", "n_parallel": 5},
        "auto4_np3": {**seen, "n_parallel": 4, "extra_args": ["--parallel", "3"]},
        "auto4_np8": {**seen, "n_parallel": 4, "extra_args": ["-np", "8"]},
        "auto3_np4": {**seen, "n_parallel": 3, "extra_args": ["--parallel", "4"]},
        "auto4_fit": {**seen, "n_parallel": 4, "extra_args": ["--fit", "on"]},
        "auto4_fa": {**seen, "n_parallel": 4, "extra_args": ["-fa", "off"]},
        "auto4_ub": {**seen, "n_parallel": 4, "n_ubatch": 512},
        "auto4_text": {**seen, "n_parallel": 4, "disable_vision": True},
        "auto2_q8": {**seen, "n_parallel": 2, "kv": "q8_0"},
        "auto4_q8": {**seen, "n_parallel": 4, "kv": "q8_0"},
        "q8_2": {**seen, "spec": "dflash", "kv": "q8_0", "n_parallel": 2},
        "q8_4": {**seen, "spec": "dflash", "kv": "q8_0", "n_parallel": 4},
        "f16_2": {**seen, "spec": "dflash", "n_parallel": 2},
        "f16_4": {**seen, "spec": "dflash", "n_parallel": 4},
        "f16_3": {**seen, "spec": "dflash", "n_parallel": 3},
        "f16_5": {**seen, "spec": "dflash", "n_parallel": 5},
        "mtp_2": {**seen, "spec": "mtp", "n_parallel": 2},
        "mtp_4": {**seen, "spec": "mtp", "n_parallel": 4},
    }
    card24 = {**seen, "cuda_card": ("NVIDIA GeForce RTX 4090", "8.9"), "free_mib": 23900}
    card24_3090 = {**card24, "cuda_card": ("NVIDIA GeForce RTX 3090", "8.6")}
    l4 = {"cuda_card": ("NVIDIA L4", "8.9"), "total_mib": 23034, "free_mib": 22564}
    cards24 = {
        "4090_auto2": {**card24, "n_parallel": 2},
        "4090_auto4": {**card24, "n_parallel": 4},
        "4090_q8_4": {**card24, "spec": "dflash", "kv": "q8_0", "n_parallel": 4},
        # Empty, as nvidia-smi shows it: the projector stays on the card.
        "4090_auto2_empty": {**card24, "n_parallel": 2, "free_mib": 24163},
        "4090_auto2_q8": {**card24, "n_parallel": 2, "kv": "q8_0"},
        "l4_auto2": {**card24, **l4, "n_parallel": 2},
        "l4_auto4": {**card24, **l4, "n_parallel": 4},
        "l4_q8_4": {**card24, **l4, "spec": "dflash", "kv": "q8_0", "n_parallel": 4},
        "3090_auto2": {**card24_3090, "n_parallel": 2},
        "3090_auto4": {**card24_3090, "n_parallel": 4},
    }
    small = {**big, "cuda_card": ("NVIDIA GeForce RTX 3090", "8.6"), "free_mib": 24126}
    profiles = {
        "pick": big,
        "ctx": {**big, "ctx": 243200},
        "ub": {**big, "n_ubatch": 512},
        "mtp4": {**big, "spec": "mtp", "n_parallel": 4},
        **several,
        **cards24,
        "small": small,
        "auto": {"bigub_lib": True},
    }
    cell = "cuda-{}|{}|v{}|g4|r128|{}"
    q4, iq3 = "qwen4_35b_a3b_q4kxl", "qwen4_35b_a3b_iq3xxs"
    ids = {
        k: cell.format("linux", q4, 32, k)
        for k in profiles
        if k not in ("small", "auto", *several, *cards24)
    }
    ids["win"] = cell.format("win", q4, 32, "pick")
    ids.update({k: cell.format("win", q4, 32, k) for k in several})
    for k in ("auto2", "auto4", "auto4_q8", "mtp_2", "mtp_4", "q8_4", "q8_2", "f16_4", "auto4_wsl"):
        ids["linux_" + k] = cell.format("linux", q4, 32, k)
    ids.update({k: cell.format("linux", iq3, 24, k) for k in cards24})
    ids["4090_q4kxl"] = cell.format("linux", q4, 24, "4090_auto4")
    ids["4090_win"] = cell.format("win", iq3, 24, "4090_auto4")
    ids["iq3"] = cell.format("linux", iq3, 32, "pick")
    ids["iq3_auto4"] = cell.format("win", iq3, 32, "auto4")
    ids["iq3_24"] = cell.format("linux", iq3, 24, "small")
    ids["auto"] = f"cuda-linux|{q4}|v32|g4|r32|auto"
    ids["muse"] = cell.format("linux", "muse_glimmer_q4kxl", 32, "pick")
    on, off, no_limit = H.plan_variants(
        tmp_path_factory.mktemp("picked"),
        [(list(ids.values()), env, RELEASE) for env in ({}, OFF, NO_LIMIT)],
        profiles,
    )
    return {k: (on[i], off[i], no_limit[i]) for k, i in ids.items()}


def _ub(row):
    return H.flag(row[2], "--ubatch-size") or "512"


@pytest.mark.parametrize("cell", ["pick", "win", "iq3", "iq3_24", "mtp4"])
def test_prompts_get_the_larger_micro_batch_beside_four_slots(plans, cell):
    new, old, _ = plans[cell]
    assert (_ub(new), _ub(old)) == ("1024", "512")
    assert H.flag(new[2], "--parallel") == H.flag(old[2], "--parallel") == "4"
    ctx = [int(H.flag(r[2], "-c")) for r in (new, old)]
    assert 0.92 * ctx[1] <= ctx[0] < ctx[1]


@pytest.mark.parametrize(
    "cell,ctx",
    [
        ("auto2", 190464),
        ("auto4", 181248),
        ("mtp_2", 190464),
        ("mtp_4", 181248),
        ("q8_2", 326144),
        ("q8_4", 309248),
        ("f16_2", 205824),
        ("f16_4", 196608),
        ("auto2_q8", 280576),
        ("auto4_q8", 264448),
        ("linux_auto2", 192000),
        ("linux_auto4", 182784),
        ("linux_mtp_2", 192000),
        ("linux_mtp_4", 182784),
        ("linux_q8_4", 312064),
        ("4090_auto2", 214016),
        ("4090_auto2_empty", 182272),
        ("4090_auto4", 164352),
        ("4090_q8_4", 272384),
    ],
)
def test_several_chats_get_it_at_the_same_context(plans, cell, ctx):
    new, old, no_limit = plans[cell]
    assert H.flag(new[2], "-c") == H.flag(old[2], "-c") == str(ctx)
    more = ["--ubatch-size", "1024"]
    if "auto" in cell or "mtp" in cell:
        more += ["--spec-draft-n-ubatch", "512"]
    args = list(new[2])
    for flag, value in zip(more[::2], more[1::2]):
        at = args.index(flag)
        assert args[at + 1] == value
        del args[at : at + 2]
    assert args == old[2]
    assert new[0]["env_added"] == old[0]["env_added"]
    assert new[0]["env_added"]["LLAMA_QSA_ALLFIT_MAX_TOKENS"] == "64"
    assert _ub(no_limit) == "512" or int(H.flag(no_limit[2], "-c")) < ctx


@pytest.mark.parametrize(
    "cell",
    [
        *(
            "auto3",
            "auto5",
            "auto8",
            "auto16",
            "auto4_ub",
            "auto4_text",
            "linux_auto4_q8",
            "linux_auto4_wsl",
            "iq3_auto4",
        ),
        *("q8_auto3", "q8_auto8", "q8_5", "q5_auto2", "q5_auto4", "q5_4", "q5_free"),
        *("auto4_np3", "auto4_np8", "auto3_np4"),
        *("auto4_fit", "auto4_fa"),
        *(
            "4090_auto2_q8",
            "l4_auto2",
            "l4_auto4",
            "l4_q8_4",
            "3090_auto2",
            "3090_auto4",
            "4090_win",
        ),
    ],
)
def test_several_chats_that_nobody_measured_keep_theirs(plans, cell):
    new, old, _ = plans[cell]
    assert _ub(new) == _ub(old) == "512"
    assert new[2] == old[2] and new[0]["env_added"] == old[0]["env_added"]


@pytest.mark.parametrize(
    "cell,ctx",
    [
        ("f16_3", 189440),
        ("f16_5", 180480),
        ("q8_3", 292352),
        ("linux_q8_2", 303104),
        ("linux_f16_4", 186624),
    ],
)
def test_dflash_picked_for_other_launches_stays_as_it_was(plans, cell, ctx):
    new = plans[cell][0]
    assert (_ub(new), H.flag(new[2], "-c")) == ("1024", str(ctx))


@pytest.mark.parametrize("cell", ["pick", "win"])
def test_the_drafts_stay(plans, cell):
    # Two draft lengths copied text 1.45x faster, but four chats at once came out at 0.967x.
    for row in plans[cell]:
        assert H.flag(row[2], "--spec-draft-n-max") == "3"
        assert "LLAMA_DFLASH2_P_CUM" not in row[0]["env_added"]


def test_what_the_user_set_stays(plans):
    assert H.flag(plans["ctx"][0][2], "-c") == "243200" and _ub(plans["ctx"][0]) == "512"
    assert _ub(plans["ub"][0]) == "512"


@pytest.mark.parametrize("cell", ["muse", "auto"])
def test_other_models_and_auto_do_not_move(plans, cell):
    new, old, _ = plans[cell]
    assert new[2] == old[2] and new[0]["env_added"] == old[0]["env_added"]


def test_the_limit_switched_off_reaches_every_qwen4_launch(tmp_path):
    name = "LLAMA_QSA_ALLFIT_MAX_TOKENS"
    cells = [
        "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r32|auto",
        "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r16|auto",
        "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g4|r16|auto",
        "cuda-linux|qwen4_35b_a3b_iq3xxs|v24|g4|r32|i22854",
        "cuda-linux|qwen4_35b_a3b_q4kxl|v12|g4|r64|rtx3080ti",
    ]
    on, off = H.plan_variants(tmp_path, [(cells, env, RELEASE) for env in ({}, NO_LIMIT)])
    for cell in cells:
        new, old = on[cell], off[cell]
        # The 12 and 16 GB launches here get no limit from Studio.
        limit = None if "|v12|" in cell or "|v16|" in cell else "64"
        assert new[0]["env_added"].get(name) == limit, cell
        assert old[0]["env_added"] == {**new[0]["env_added"], name: "0"}, cell
        assert old[2] == new[2], cell
