# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import pytest

import _launch_plan_harness as H

pytestmark = pytest.mark.xdist_group("test_qwen4_16gb_desktop")
ROOM = ("LLAMA_MOE_LAYER_MAJOR_POOL_MIB", "GGML_CUDA_GRAPH_RESERVE_MIB")
CHAIN = ("LLAMA_MOE_PROMPT_CHAIN", "LLAMA_MOE_EXPERTS_AT")
MODELS = {"q4": "q4kxl", "iq3": "iq3xxs"}
LINUX = (15361, 15360, 15000, 14500, 14421)
WINDOWS = (15361, 15360, 15000, 14999, 14500, 14421)


def _profile(card, width, free):
    return dict(
        cuda_card = (f"NVIDIA GeForce RTX {card}", "8.9" if card.startswith("40") else "12.0"),
        cpus = 16,
        phys = 8,
        width = width,
        free_mib = free,
    )


CELLS = {
    **{
        (system, "5060", 8, model, free): None
        for system, levels in (("linux", LINUX), ("win", WINDOWS))
        for model in MODELS
        for free in levels
    },
    **{
        ("linux", card, width, model, free): None
        for card, width in (("5070 Ti", 16), ("4060 Ti", 8), ("5060x4", 4))
        for model in MODELS
        for free in (15360, 14500)
    },
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    names = {"5060": "5060 Ti", "5060x4": "5060 Ti"}
    ids, profiles = {}, {}
    for key in CELLS:
        system, card, width, model, free = key
        name = f"{card}-{free}".replace(" ", "_")
        profiles[name] = _profile(names.get(card, card), width, free)
        ids[key] = f"cuda-{system}|qwen4_35b_a3b_{MODELS[model]}|v16|g4|r64|{name}"
    (rows,) = H.plan_variants(
        tmp_path_factory.mktemp("desktop16"),
        [(list(ids.values()), {}, {"LAUNCH_PLAN_RELEASE": "1"})],
        profiles,
    )
    return {key: (rows[cell][0]["env_added"], rows[cell][2]) for key, cell in ids.items()}


def _settings(env):
    return tuple(env.get(name) for name in (*CHAIN, *ROOM))


@pytest.mark.parametrize("free", [15360, 15000, 14500])
def test_iq3_on_linux_keeps_the_four_settings(plans, free):
    env, argv = plans["linux", "5060", 8, "iq3", free]
    above, free_card = plans["linux", "5060", 8, "iq3", 15361]
    assert _settings(env) == _settings(above) == ("1", "1", "256", "384")
    for flag in ("-c", "--ubatch-size", "--fit-target", "--spec-type", "--moe-cache-mib"):
        assert H.flag(argv, flag) == H.flag(free_card, flag), flag


@pytest.mark.parametrize("free", [15360, 15000])
def test_q4_on_linux_keeps_the_whole_launch(plans, free):
    env, argv = plans["linux", "5060", 8, "q4", free]
    above, free_card = plans["linux", "5060", 8, "q4", 15361]
    keep = lambda e: {k: v for k, v in e.items() if k.startswith(("LLAMA_", "GGML_"))}  # noqa: E731
    assert keep(env) == keep(above) and env["LLAMA_KV_LEND"] == "8192"
    assert H.flag(argv, "--fit-target") == H.flag(free_card, "--fit-target") == "736"
    assert "--cpu-moe" in argv and "-ot" in argv


def test_q4_on_a_faster_link_lends_without_experts_on_the_processor(plans):
    env, argv = plans["linux", "5070 Ti", 16, "q4", 15360]
    assert _settings(env) == ("1", "1", "288", "224") and env["LLAMA_KV_LEND"] == "8192"
    assert "LLAMA_MOE_CPU_MISS" not in env
    assert H.flag(argv, "--fit-target") == "736" and "--cpu-moe" in argv and "-ot" in argv


@pytest.mark.parametrize(
    "model,free", [("q4", 15360), ("iq3", 15360), ("iq3", 15000), ("iq3", 14999), ("iq3", 14500)]
)
def test_windows_keeps_its_prompt_settings(plans, model, free):
    assert _settings(plans["win", "5060", 8, model, free][0]) == ("1", "1", "192", None)


@pytest.mark.parametrize(
    "key,room",
    [
        # 8-bit K/V or another drafter: no longer the launch that was timed.
        (("linux", "5060", 8, "q4", 14500), True),
        (("linux", "5060", 8, "q4", 14421), True),
        (("linux", "5060", 8, "iq3", 14421), True),
        (("win", "5060", 8, "q4", 15000), False),
        (("win", "5060", 8, "iq3", 14421), False),
        (("linux", "5060x4", 4, "iq3", 15360), False),
    ],
)
def test_other_launches_get_at_most_room_for_a_prompt(plans, key, room):
    env, argv = plans[key]
    assert _settings(env) == (None, None, *(("288", "224") if room else (None, None)))
    assert "LLAMA_KV_LEND" not in env
    assert (H.flag(argv, "--fit-target") == "608") is room


def test_iq3_on_an_rtx_40_keeps_the_launch_of_more_free_memory(plans):
    env, argv = plans["linux", "4060 Ti", 8, "iq3", 14500]
    above, timed = plans["linux", "4060 Ti", 8, "iq3", 15360]
    assert _settings(env) == _settings(above) == ("1", "1", "296", "384")
    for flag in ("-c", "--ubatch-size", "--fit-target", "--spec-type", "--moe-cache-mib"):
        assert H.flag(argv, flag) == H.flag(timed, flag), flag


@pytest.mark.parametrize("free", [15360, 14500])
def test_iq3_on_a_faster_link_keeps_them_too(plans, free):
    assert _settings(plans["linux", "5070 Ti", 16, "iq3", free][0]) == ("1", "1", "256", "384")
