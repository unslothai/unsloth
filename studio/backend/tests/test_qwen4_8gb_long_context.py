# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""8 GB cards get 131,072 tokens with Qwen4 UD-Q4_K_XL: unused chat memory holds experts. Other launches stay."""

from __future__ import annotations

import _launch_plan_harness as H
import pytest

pytestmark = pytest.mark.xdist_group("qwen4_8gb_long_context")

LENDS = {
    "LLAMA_KV_LEND": "8192",
    "LLAMA_KV_LEND_KEEP": "2",
    "LLAMA_KV_LEND_SHRINK": "1",
    "LLAMA_KV_LEND_SHRINK_FIRST": "1",
    "LLAMA_KV_LEND_STEP": "8192",
    "LLAMA_KV_LEND_REPLY_ROOM": "1024",
    "LLAMA_SHARE_COMPUTE_BUFFERS": "0",
    "LLAMA_MOE_PROMPT_CHAIN": "1",
    "LLAMA_MOE_EXPERTS_AT": "1",
}
CELL = "cuda-{}|qwen4_35b_a3b_{}|v8|g{}|r64|{}"


def _card(
    name = "NVIDIA GeForce RTX 5060",
    sm = "12.0",
    free = 7600,
    total = 8151,
    **kw,
):
    return {
        "cuda_card": (name, sm),
        "free_mib": free,
        "total_mib": total,
        "width": 8,
        "avail_mib": 60000,
        **kw,
    }


RTX4060 = {"name": "NVIDIA GeForce RTX 4060", "sm": "8.9", "total": 8188}
LONGER = {
    "rtx50": _card(),
    "rtx40": _card(**RTX4060, width = 16, gen = 4),
    "x16": _card(width = 16, gen = 4),
    "desktop": _card(free = 7200),
    "one": _card(n_parallel = 1),
    "q8": _card(kv = "q8_0"),
    "ubatch": _card(n_ubatch = 1024),
}
# These get half of it: test_qwen4_8gb_64k_context.py.
HALF = {
    "rtx30": _card("NVIDIA GeForce RTX 3070", "8.6", total = 8192, width = 16, gen = 4),
    "x8": _card(gen = 4),
    "x4": _card(width = 4),
    "less_ram": _card(avail_mib = 45000),
    "mapped": _card(avail_mib = 27500),
}
SAME = {
    "less_free": _card(free = 7100),
    "two": _card(n_parallel = 2),
    "short": _card(ctx = 32768),
    "middle": _card(ctx = 65536),
    "f16": _card(kv = "f16"),
    "larger_ubatch": _card(n_ubatch = 2048),
    "typed_ctx": _card(extra_args = ["-c", "32768"]),
    "typed_target": _card(extra_args = ["--fit-target", "864"]),
    "mtp": _card(extra_args = ["--spec-type", "draft-mtp"]),
    "wsl": _card(wsl = True),
    # Larger cards whose other programs leave as much as an 8 GB card has.
    "larger_card": _card("NVIDIA GeForce RTX 5080", total = 16303),
    "larger_card_typed": _card("NVIDIA GeForce RTX 4070", "8.9", total = 12282, ctx = 131072),
    "typed_x8": _card(ctx = 131072, gen = 4),
    "typed_rtx30": _card("NVIDIA GeForce RTX 3070", "8.6", total = 8192, ctx = 131072),
    # A lent size set by hand does not open the longer context to cards that were not timed.
    "x8_own_lend": _card(gen = 4, env = {"LLAMA_KV_LEND": "4096"}),
    "rtx30_own_lend": _card(
        "NVIDIA GeForce RTX 3070",
        "8.6",
        total = 8192,
        width = 16,
        gen = 4,
        env = {"LLAMA_KV_LEND": "0"},
    ),
}
OWN_LEND = {
    "typed_own_room": _card(ctx = 131072, env = {"LLAMA_KV_LEND_REPLY_ROOM": "2048"}),
    "typed_own_lend": _card(ctx = 131072, n_ubatch = 1024, env = {"LLAMA_KV_LEND": "4096"}),
    "typed_rtx30_own_lend": _card(
        "NVIDIA GeForce RTX 3070",
        "8.6",
        total = 8192,
        ctx = 131072,
        n_ubatch = 1024,
        env = {"LLAMA_KV_LEND": "4096"},
    ),
}
OFF = (
    {"UNSLOTH_QWEN4_8GB_LONG_CONTEXT": "off"},
    {"UNSLOTH_QWEN4_LONG_CONTEXT": "0"},
    {"UNSLOTH_KV_LEND": "off"},
    {"UNSLOTH_MOE_PROMPT_CHAIN": "off"},
    {"UNSLOTH_MOE_EXPERTS_AT": "off"},
    {"UNSLOTH_MOE_PROMPT_FREE_FLOOR": "off"},
    {"UNSLOTH_MEASURED_RESERVE": "off"},
    {"LLAMA_MOE_PROMPT_CHAIN": "2"},
    {"LLAMA_KV_LEND": "0"},
    {"LLAMA_KV_LEND": "4096"},
    {"LLAMA_KV_LEND_KEEP": "0"},
    {"LLAMA_KV_LEND_REPLY_ROOM": "2048"},
    {"LLAMA_KV_LEND_STEP": "4096"},
)


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    profiles = {
        k: dict(v)
        for k, v in {**LONGER, **HALF, **SAME, **OWN_LEND, "typed": _card(ctx = 131072)}.items()
    }
    gen = {k: v.pop("gen", 5) for k, v in profiles.items()}
    ids = {k: CELL.format("linux", "q4kxl", gen[k], k) for k in profiles}
    ids.update(win = CELL.format("win", "q4kxl", 5, "rtx50"))
    ids.update(iq3 = CELL.format("linux", "iq3xxs", 5, "rtx50"))
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    runs = [(list(ids.values()), env, release) for env in ({}, OFF[0])]
    runs += [([ids["rtx50"]], env, release) for env in OFF[1:]]
    on, off, *others = H.plan_variants(tmp_path_factory.mktemp("long8"), runs, profiles)
    return {k: (on[i], off[i]) for k, i in ids.items()}, [o[ids["rtx50"]] for o in others]


def _other_ctx(argv):
    return [a for i, a in enumerate(argv) if argv[i - 1] != "-c"]


@pytest.mark.parametrize("name", LONGER)
def test_the_context_is_four_times_as_long_and_the_rest_stays(plans, name):
    on, off = plans[0][name]
    assert (H.flag(off[2], "-c"), H.flag(on[2], "-c")) == ("32768", "131072")
    assert _other_ctx(on[2]) == _other_ctx(off[2]) and H.flag(on[2], "--fit-target") == "864"
    assert on[0]["env_added"] == {**off[0]["env_added"], **LENDS}


@pytest.mark.parametrize("name", [*HALF, "win"])
def test_other_8gb_launches_double_it(plans, name):
    on, off = plans[0][name]
    assert (H.flag(off[2], "-c"), H.flag(on[2], "-c")) == ("32768", "65536")
    # Windows keeps more free too: test_qwen4_8gb_64k_context.py.
    assert name == "win" or _other_ctx(on[2]) == _other_ctx(off[2])


@pytest.mark.parametrize("name", [*SAME, "iq3"])
def test_every_other_launch_stays(plans, name):
    on, off = plans[0][name]
    assert on[2] == off[2] and on[0]["env_added"] == off[0]["env_added"]


@pytest.mark.parametrize("name", OWN_LEND)
def test_an_own_lending_value_keeps_the_usual_reserve_and_floor(plans, name):
    on, off = plans[0][name]
    assert on[2] == off[2] and on[0]["env_added"] == off[0]["env_added"]
    assert H.flag(on[2], "--fit-target") == "768"
    assert on[0]["env_added"]["LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB"] == "344"


def test_typing_the_longer_context_is_autos_launch(plans):
    (auto, _), (own, _) = plans[0]["rtx50"], plans[0]["typed"]
    assert sorted(own[2]) == sorted(auto[2])
    assert own[0]["env_added"] == auto[0]["env_added"]


def test_a_switch_or_an_own_value_keeps_the_shorter_context(plans):
    _, off = plans[0]["rtx50"]
    for env, other in zip(OFF[1:], plans[1]):
        assert H.flag(other[2], "-c") == "32768" and "LLAMA_KV_LEND" not in other[0]["env_added"]
        assert other[2] == off[2] or env == {"UNSLOTH_MOE_PROMPT_FREE_FLOOR": "off"}


ROOM_BY_HAND = (
    "LLAMA_MOE_LAYER_MAJOR_POOL_MIB",
    "GGML_CUDA_GRAPH_RESERVE_MIB",
    "LLAMA_MOE_LAYER_MAJOR_GROW_FLOOR_MIB",
)


def test_an_own_prompt_room_keeps_the_launch_from_before(tmp_path):
    H.needs_fork()
    profiles = {"auto8": _card(), "typed8": _card(ctx = 131072)}
    for card in profiles.values():
        card.pop("gen", None)
    ids = [CELL.format("linux", "q4kxl", 5, name) for name in profiles]
    release = {"LAUNCH_PLAN_RELEASE": "1"}
    runs = [(ids, {name: "300", **off}, release) for name in ROOM_BY_HAND for off in ({}, OFF[0])]
    plans = H.plan_variants(tmp_path, runs, profiles)
    for i, name in enumerate(ROOM_BY_HAND):
        for cell in ids:
            on, off = (plans[2 * i + k][cell] for k in (0, 1))
            assert on[2] == off[2], (name, cell)
            assert on[0]["env_added"] == off[0]["env_added"], (name, cell)
            assert "LLAMA_KV_LEND" not in on[0]["env_added"], (name, cell)
