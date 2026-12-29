# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Qwen4 with a long context typed in by hand on an 8 to 12 GB card keeps 256 MiB free."""

import pytest

import _launch_plan_harness as H

FLOOR = "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"
WHOLE = "LLAMA_MOE_LAYER_MAJOR_WHOLE_MAX"
RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}
CARDS = {
    "8": (("NVIDIA GeForce RTX 4060", "8.9"), 8188, 7400),
    "10": (("NVIDIA GeForce RTX 3080", "8.6"), 10240, 9300),
    "12": (("NVIDIA GeForce RTX 3060", "8.6"), 12288, 9900),
}


def _flag(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def _more_reserve(argv):
    """Several chats with a drafter: 192 MiB more, else the floor cuts their prompt groups in two."""
    at = argv.index("--fit-target") + 1
    return [str(int(a) + 192) if i == at else a for i, a in enumerate(argv)]


@pytest.mark.parametrize("quant", ["q4kxl", "iq3xxs"])
def test_a_typed_long_context_gets_the_larger_reserve_and_the_floor(tmp_path, quant):
    profiles, cells = {}, {}
    for gb, (card, total, free) in CARDS.items():
        for ctx in (32768, 65536, 131072):
            name = f"typed_{gb}_{ctx}"
            profiles[name] = {
                "cuda_card": card,
                "total_mib": total,
                "free_mib": free,
                "width": 16,
                "avail_mib": 57 * 1024,
                "ctx": ctx,
            }
            cells[gb, ctx] = f"cuda-linux|qwen4_35b_a3b_{quant}|v{gb}|g4|r64|{name}"
    ids = list(cells.values())
    on, off = H.plan_variants(
        tmp_path,
        [(ids, {}, RELEASE), (ids, {"UNSLOTH_MEASURED_RESERVE": "0"}, RELEASE)],
        profiles,
    )
    raised = 0
    for (gb, ctx), cell in cells.items():
        env, argv = on[cell][0]["env_added"], on[cell][2]
        old_env, old = off[cell][0]["env_added"], off[cell][2]
        assert _flag(argv, "-c") == str(ctx), cell
        # 8 GB was measured from 65,536 on; one chat read 1,536 at a time has its own room.
        shorter = gb != "8" and _flag(old, "--ubatch-size") != "1536"
        if (ctx > 32768 or shorter) and _flag(old, "--fit-target") == "512":
            raised += 1
            assert (_flag(argv, "--fit-target"), env.get(FLOOR)) == ("768", "344"), cell
            argv = ["512" if i and argv[i - 1] == "--fit-target" else a for i, a in enumerate(argv)]
            env = {k: v for k, v in env.items() if k != FLOOR}
        elif ctx > 32768 and FLOOR in env:
            # A drafter has its larger reserve already; copy buffers would take what the floor leaves.
            raised += 1
            assert "draft-mtp" in argv and (env[FLOOR], env[WHOLE]) == ("344", "0.10"), cell
            env = {k: v for k, v in env.items() if k not in (FLOOR, WHOLE)}
        assert (argv, env) == (old, old_env), cell
    assert raised >= 5


@pytest.mark.parametrize("files", ["", "_v35"])
@pytest.mark.parametrize("quant", ["q4kxl", "iq3xxs"])
def test_two_and_four_chats_keep_free_memory_too(tmp_path, quant, files):
    card, total, _ = CARDS["12"]
    profiles = {
        f"np{slots}_{free}": {
            "cuda_card": card,
            "total_mib": total,
            "free_mib": free,
            "width": 16,
            "avail_mib": 57 * 1024,
            "n_parallel": slots,
        }
        for slots in (1, 2, 4)
        for free in (11950, 11000, 9900)
    }
    ids = {p: f"cuda-linux|qwen4_35b_a3b_{quant}{files}|v12|g4|r64|{p}" for p in profiles}
    on, off = H.plan_variants(
        tmp_path,
        [
            (list(ids.values()), {}, RELEASE),
            (list(ids.values()), {"UNSLOTH_MEASURED_RESERVE": "0"}, RELEASE),
        ],
        profiles,
    )
    for name, cell in ids.items():
        (row, _, argv), (old_row, _, old) = on[cell], off[cell]
        env = row["env_added"]
        if (quant, files, name) == ("q4kxl", "_v35", "np2_11950"):
            continue  # this one gets the drafter too, see the test below
        for flag in ("-c", "--parallel", "--cache-type-k", "--spec-type", "--ubatch-size"):
            assert _flag(argv, flag) == _flag(old, flag), cell
        if name.startswith("np1"):
            assert argv == old and env == old_row["env_added"], cell
            continue
        assert env.get(FLOOR) == "344", cell
        if _flag(argv, "--spec-type") == "draft-mtp":
            assert env[WHOLE] == "0.10" and argv == _more_reserve(old), cell
        else:
            assert (_flag(argv, "--fit-target"), _flag(old, "--fit-target")) == ("768", "512"), cell


@pytest.mark.parametrize("files", ["", "_v35"])
def test_two_chats_on_an_almost_empty_12gb_card_keep_the_drafter(tmp_path, files):
    card, total, _ = CARDS["12"]
    profiles = {
        f"np{slots}_{free}": {
            "cuda_card": card,
            "total_mib": total,
            "free_mib": free,
            "width": 16,
            "avail_mib": 57 * 1024,
            "n_parallel": slots,
        }
        for slots, free in ((2, 11950), (2, 11000), (4, 11950))
    }
    ids = {p: f"cuda-linux|qwen4_35b_a3b_q4kxl{files}|v12|g4|r64|{p}" for p in profiles}
    on, off = H.plan_variants(
        tmp_path,
        [
            (list(ids.values()), {}, RELEASE),
            (list(ids.values()), {"UNSLOTH_MEASURED_RESERVE": "0"}, RELEASE),
        ],
        profiles,
    )
    spec = lambda plans, name: _flag(plans[ids[name]][2], "--spec-type")
    assert spec(on, "np2_11950") == "draft-mtp"
    # The newer file is 0.0004 under the usual floor for the drafter.
    assert spec(off, "np2_11950") == ("none" if files else "draft-mtp")
    assert spec(on, "np2_11000") == spec(on, "np4_11950") == "none"
    argv, env = on[ids["np2_11950"]][2], on[ids["np2_11950"]][0]["env_added"]
    assert _flag(argv, "-c") == _flag(off[ids["np2_11950"]][2], "-c")
    assert (env[FLOOR], env[WHOLE]) == ("344", "0.10")


@pytest.mark.parametrize("target", ["512", "700"])
def test_a_typed_fit_target_does_not_bring_the_drafter_without_its_room(tmp_path, target):
    card, total, _ = CARDS["12"]
    profiles = {
        "typed": {
            "cuda_card": card,
            "total_mib": total,
            "free_mib": 11950,
            "width": 16,
            "avail_mib": 57 * 1024,
            "n_parallel": 2,
            "extra_args": ["--fit-target", target],
        }
    }
    cell = "cuda-linux|qwen4_35b_a3b_q4kxl_v35|v12|g4|r64|typed"
    ((row, _, argv),) = H.plan_variants(tmp_path, [([cell], {}, RELEASE)], profiles)[0].values()
    assert (_flag(argv, "--spec-type"), _flag(argv, "--fit-target")) == ("none", target)
    assert FLOOR not in row["env_added"]


@pytest.mark.parametrize("quant", ["q4kxl", "iq3xxs"])
def test_a_t4_with_several_chats_gets_the_floor_too(tmp_path, quant):
    t4 = {"cuda_card": ("Tesla T4", "7.5"), "total_mib": 15360, "width": 16, "avail_mib": 48 * 1024}
    profiles = {
        **{
            f"t4_{n}_{f}": {**t4, "n_parallel": n, "free_mib": f}
            for n in (1, 2, 4)
            for f in (14913, 14600)
        },
        # llama.cpp keeps 512 MiB by itself on these.
        "rtx4080": {
            **t4,
            "cuda_card": ("NVIDIA GeForce RTX 4080", "8.9"),
            "total_mib": 16376,
            "n_parallel": 2,
            "free_mib": 15700,
        },
    }
    ids = {p: f"cuda-linux|qwen4_35b_a3b_{quant}_v35|v16|g3|r64|{p}" for p in profiles}
    on, off = H.plan_variants(
        tmp_path,
        [
            (list(ids.values()), {}, RELEASE),
            (list(ids.values()), {"UNSLOTH_MEASURED_RESERVE": "0"}, RELEASE),
        ],
        profiles,
    )
    for name, cell in ids.items():
        env, argv = dict(on[cell][0]["env_added"]), on[cell][2]
        if name.startswith("t4") and "_1_" not in name:
            assert (env.pop(FLOOR), env.pop(WHOLE)) == ("344", "0.10"), cell
            assert argv == _more_reserve(off[cell][2]), cell
        if name.startswith("t4_1"):
            assert argv == off[cell][2], cell
        if name.startswith("t4"):
            assert env == off[cell][0]["env_added"], cell
        else:
            assert env.get(FLOOR) != "344" and WHOLE not in env, cell
