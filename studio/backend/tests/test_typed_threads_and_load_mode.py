# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _launch_plan_harness as H  # noqa: E402

from core.inference import llama_cpp as L  # noqa: E402
from core.inference.llama_server_args import args_are_server_defaults, args_repeat  # noqa: E402

pytestmark = pytest.mark.xdist_group("typed_threads_load_mode")

RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}
SWITCH = "UNSLOTH_OWN_VALUES_AS_AUTO"
VALUES = {
    "auto": {},
    "t8": {"extra_args": ["--threads", "8"]},
    "t8tb8": {"extra_args": ["-t", "8", "-tb", "8"]},
    "tb8": {"extra_args": ["-tb", "8"]},
    "t4": {"extra_args": ["--threads", "4"]},
    "map": {"load_mode": "mmap"},
    "map_arg": {"extra_args": ["--load-mode", "mmap"]},
    "map_t8": {"load_mode": "mmap", "extra_args": ["-t", "8"]},
    "none": {"load_mode": "none"},
    "none_arg": {"extra_args": ["--load-mode", "none"]},
    "lock": {"load_mode": "mlock"},
}
Q4_16 = "cuda-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|"
IQ3_LOW = "cuda-linux|qwen4_35b_a3b_iq3xxs|v16|g5|r16|low_"
GEMMA_24 = "cuda-linux|gemma4_26b_a4b_q4kxl|v24|g4|r64|"
VULKAN = "vulkan-linux|qwen4_35b_a3b_q4kxl|v16|g4|r32|"
WINDOWS = "cuda-win|qwen4_35b_a3b_q4kxl|v16|g4|r32|"
CARDS = [Q4_16, IQ3_LOW, GEMMA_24, VULKAN, WINDOWS]
RTX5060TI = {
    "cuda_card": ("NVIDIA GeForce RTX 5060 Ti", "12.0"),
    "width": 8,
    "total_mib": 16376,
    "free_mib": 15900,
    "avail_mib": 58368,
    "cpus": 12,
    "phys": 6,
}
PROFILES = {
    prefix + name: {**H.PROFILES["auto"], **more, **value}
    for prefix, more in (("", {}), ("low_", {"avail_mib": 9216}))
    for name, value in VALUES.items()
}
OWN = ("-t", "--threads", "-tb", "--load-mode", "-lm")


def _launch(row):
    result, _state, argv = row
    out, skip = [], False
    for a in argv[1:]:
        if skip:
            skip = False
        elif a in ("-m", "--port", "--api-key", "--chat-template-file", *OWN):
            skip = True
        else:
            out.append(a)
    return out, result["env_added"]


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    cells = [card + name for card in CARDS for name in VALUES]
    return H.plan_variants(
        tmp_path_factory.mktemp("typed"),
        [(cells, {}, RELEASE), (cells, {SWITCH: "0"}, RELEASE)],
        PROFILES,
    )


@pytest.mark.parametrize("card", [c for c in CARDS if c != WINDOWS])
def test_llama_servers_own_thread_count_keeps_autos_launch(plans, card):
    on, _off = plans
    for name in ("t8", "t8tb8", "tb8"):
        assert _launch(on[card + name]) == _launch(on[card + "auto"]), name
    assert H.flag(on[card + "t4"][2], "--threads") == "4"


def test_a_typed_thread_count_cost_context_before(plans):
    on, off = plans
    ctx = lambda rows, name: int(H.flag(rows[GEMMA_24 + name][2], "-c"))  # noqa: E731
    assert ctx(on, "t8") == ctx(on, "auto") > ctx(off, "t8")
    assert on[GEMMA_24 + "t4"][2] == off[GEMMA_24 + "t4"][2]


def test_a_typed_thread_count_keeps_the_lent_chat_memory(tmp_path):
    H.needs_fork()
    profiles = {
        "auto": {**H.PROFILES["auto"], **RTX5060TI},
        "t6": {**H.PROFILES["auto"], **RTX5060TI, "extra_args": ["--threads", "6"]},
        "t8": {**H.PROFILES["auto"], **RTX5060TI, "extra_args": ["--threads", "8"]},
    }
    rows = H.plan_variants(tmp_path, [([Q4_16 + p for p in profiles], {}, RELEASE)], profiles)[0]
    assert rows[Q4_16 + "auto"][0]["env_added"]["LLAMA_MOE_CPU_MISS"] == "1"
    assert _launch(rows[Q4_16 + "t6"]) == _launch(rows[Q4_16 + "auto"])
    assert "LLAMA_MOE_CPU_MISS" not in rows[Q4_16 + "t8"][0]["env_added"]


def test_mapping_by_hand_keeps_the_launch_that_auto_maps(plans):
    on, off = plans
    for card, cache in ((IQ3_LOW, "2048"), (WINDOWS, "auto")):
        for name in ("map", "map_arg"):
            argv = on[card + name][2]
            assert H.flag(argv, "--load-mode") == "mmap", argv
            assert H.flag(argv, "--moe-cache-mib") == cache, argv
            assert _launch(on[card + name]) == _launch(on[card + "auto"])
            assert H.flag(off[card + name][2], "--moe-cache-mib") is None
    assert _launch(on[IQ3_LOW + "map_t8"]) == _launch(on[IQ3_LOW + "auto"])


def test_mapping_by_hand_costs_nothing_beside_other_settings(tmp_path):
    H.needs_fork()
    own = {
        "ctx": {"ctx": 32768},
        "kv": {"kv": "q8_0"},
        "ctx_t8": {"ctx": 32768, "extra_args": ["-t", "8"]},
    }
    profiles = {
        low + kind + name: {**H.PROFILES["auto"], **more, **value, **mapped}
        for low, more in (("", {}), ("low_", {"avail_mib": 9216}))
        for kind, mapped in (("", {}), ("map_", {"load_mode": "mmap"}))
        for name, value in own.items()
    }
    pairs = [(IQ3_LOW, n) for n in own] + [(WINDOWS, n) for n in ("ctx", "kv")]
    cells = [card + kind + n for card, n in pairs for kind in ("", "map_")]
    rows = H.plan_variants(tmp_path, [(cells, {}, RELEASE)], profiles)[0]
    for card, name in pairs:
        argv = rows[card + "map_" + name][2]
        assert H.flag(argv, "--load-mode") == "mmap" and H.flag(argv, "--moe-cache-mib"), argv
        assert _launch(rows[card + "map_" + name]) == _launch(rows[card + name]), (card, name)


def test_a_load_mode_that_auto_does_not_use_stays_the_users_plan(plans):
    on, off = plans
    assert H.flag(on[Q4_16 + "auto"][2], "--load-mode") == "none"
    for cell in (Q4_16 + "map", Q4_16 + "lock", IQ3_LOW + "none", IQ3_LOW + "lock"):
        assert on[cell][2] == off[cell][2], cell
    assert _launch(on[Q4_16 + "none"]) == _launch(on[Q4_16 + "auto"])
    assert _launch(off[Q4_16 + "none"]) != _launch(on[Q4_16 + "auto"])


def test_a_retry_keeps_the_load_mode_set_by_hand(plans):
    on, _off = plans
    assert on[Q4_16 + "auto"][0]["droppable_load_mode"] == ["--load-mode", "none"]
    for name in ("none", "none_arg"):
        assert _launch(on[Q4_16 + name]) == _launch(on[Q4_16 + "auto"]), name
        assert H.flag(on[Q4_16 + name][2], "--load-mode") == "none", name
        assert on[Q4_16 + name][0]["droppable_load_mode"] == [], name


def test_the_thread_default_needs_a_known_count():
    server = ["llama-server"]
    assert args_repeat(["-t", "6"], server, 6) and args_repeat(["-tb", "6"], server, 6)
    assert not args_repeat(["-t", "6"], server) and not args_repeat(["-t", "4"], server, 6)
    assert not args_repeat(["-tb", "6"], [*server, "--threads", "2"], 6)
    assert args_repeat(["-t", "2"], [*server, "--threads", "2"], 6)
    assert args_are_server_defaults(["-t", "6", "-lm", "mmap"], 6, "mmap")
    assert not args_are_server_defaults(["-t", "6", "-lm", "none"], 6, "mmap")


def test_the_load_mode_is_one_more_try():
    intent = L.GgufLoadIntent(model_identifier = "m", n_ctx = 0, load_mode = "mmap")
    intent = L.replace(intent, n_parallel_from_default = True)
    [only] = L._as_auto_tries(intent)
    assert only.auto_load and only.only_load and only.all_auto
    both = L._as_auto_tries(L.replace(intent, n_ctx = 4096))
    assert [(t.auto_load, t.only_load) for t in both] == [
        (True, True),
        (True, False),
        (False, False),
    ]
    assert both[0].own_settings
    assert not L._as_auto_tries(L.replace(intent, load_mode = "auto"))


def test_a_discrete_intel_card_gets_the_mapped_file(tmp_path):
    """#24771: Arc A770, Windows, Vulkan: --load-mode none answered with non-finite values, mmap was right."""
    H.needs_fork()
    arc = {"card": "Intel(R) Arc(TM) A770 Graphics"}
    profiles = {
        name: {**H.PROFILES["auto"], **more}
        for name, more in {
            "amd": {},
            "arc": arc,
            "arc_none": {**arc, "load_mode": "none"},
            "arc_none_arg": {**arc, "extra_args": ["--load-mode", "none"]},
            "arc_igpu": {**arc, "igpu": True},
        }.items()
    }
    cards = ("vulkan-win|gemma4_e4b_q4kxl|v16|g4|r64|", "vulkan-linux|gemma4_e4b_q4kxl|v16|g4|r64|")
    cells = [card + name for card in cards for name in profiles]
    rows = H.plan_variants(tmp_path, [(cells, {}, RELEASE)], profiles)[0]
    for card in cards:
        mode = {name: H.flag(rows[card + name][2], "--load-mode") for name in profiles}
        assert mode["amd"] == mode["arc_none"] == mode["arc_none_arg"] == "none", mode
        assert mode["arc"] in (None, "auto"), mode
        assert _launch(rows[card + "arc"]) == _launch(rows[card + "amd"])
