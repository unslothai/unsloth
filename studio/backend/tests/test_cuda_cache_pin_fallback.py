# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import _launch_plan_harness as H  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402

pytestmark = pytest.mark.xdist_group("cuda_cache_pin_fallback")

NEMO = "nemochonk_95b_a7b_q4kxl"
CARD = {
    "cuda_card": ("NVIDIA GeForce RTX 5090", "12.0"),
    "total_mib": 32607,
    "free_mib": 31500,
    "ram_mib": 128 * 1024 - 900,
}
# Available RAM in GB: the pinned file fits in the hole, but not with every expert beside it.
AROUND, HOLE = (46, 70), (50, 56)
SWITCH = "UNSLOTH_CUDA_CACHE_PIN_FALLBACK"
OFF = {"env": {SWITCH: "0"}}
# The timed file is not among the test models, so the switch takes the rule to this one.
CARD["env"] = {SWITCH: "1"}
TYPED = {
    "none": {"extra_args": ["--load-mode", "none"]},
    "mlock": {"extra_args": ["--mlock"]},
    "nommap": {"extra_args": ["--no-mmap"]},
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    arms = {}
    for gb in (*AROUND, *HOLE):
        arms[f"on{gb}"] = {**CARD, "avail_mib": gb * 1024 - 300}
        arms[f"off{gb}"] = {**arms[f"on{gb}"], **OFF}
        arms[f"auto{gb}"] = {**arms[f"on{gb}"], "env": {}}
        if gb in HOLE:
            for name, typed in TYPED.items():
                arms[f"on{name}{gb}"] = {**arms[f"on{gb}"], **typed}
                arms[f"off{name}{gb}"] = {**arms[f"off{gb}"], **typed}
    edge = {**CARD, "avail_mib": 47500, "ctx": 65536}
    arms |= {"onedge": edge, "offedge": {**edge, **OFF}}
    cells = [f"cuda-linux|{NEMO}|v32|g5|r128|{arm}" for arm in arms]
    got = H.plan_variants(tmp_path_factory.mktemp("cuda_pin_fallback"), [(cells, {})], arms)[0]
    return {cid.rsplit("|", 1)[1]: plan for cid, plan in got.items()}


def _flag(plan, name):
    return H.flag(plan[2], name)


def test_the_expert_cache_stays_at_every_amount_of_free_ram(plans):
    assert [
        gb for gb in (*AROUND, *HOLE) if _flag(plans[f"on{gb}"], "--moe-cache-mib") is None
    ] == []
    assert [
        gb for gb in (*AROUND, *HOLE) if _flag(plans[f"off{gb}"], "--moe-cache-mib") is None
    ] == list(HOLE)


@pytest.mark.parametrize("gb", HOLE)
def test_a_model_and_card_that_were_not_timed_keep_their_launch(plans, gb):
    assert plans[f"auto{gb}"][2] == plans[f"off{gb}"][2] != plans[f"on{gb}"][2]


@pytest.mark.parametrize(
    "change, timed",
    [
        ({}, True),
        ({"architecture": "qwen4exp"}, False),
        ({"file_bytes": 49 * 1024**3}, False),
        ({"total_by_idx": {0: 32607}}, False),
        ({"total_by_idx": {0: 16303}}, False),
        ({"detected_gpus": [(0, 23000), (1, 23000)]}, False),
    ],
)
def test_the_rule_is_limited_to_what_was_timed(monkeypatch, change, timed):
    monkeypatch.setattr(lc, "_x86_64_linux", lambda: True)
    monkeypatch.setattr(lc, "_is_wsl", lambda: False)
    launch = {
        "architecture": "nemochonk",
        "detected_gpus": [(0, 23720)],
        "total_by_idx": {0: 24564},
        "file_bytes": 26_760_020_512,
    }
    assert lc._cuda_cache_pin_fallback_timed(**{**launch, **change}) is timed


@pytest.mark.parametrize("gb", AROUND)
def test_other_amounts_of_free_ram_keep_their_launch(plans, gb):
    on, off = plans[f"on{gb}"], plans[f"off{gb}"]
    assert on[2] == off[2]


@pytest.mark.parametrize("gb", HOLE)
def test_the_launch_with_the_cache_keeps_context_chats_and_drafter(plans, gb):
    on, off = plans[f"on{gb}"], plans[f"off{gb}"]
    assert _flag(off, "--load-mode") == "none"
    assert _flag(on, "--load-mode") is None
    for name in ("-c", "--parallel", "--spec-type", "--spec-draft-n-max"):
        assert _flag(on, name) == _flag(off, name), name
    # Half of the default: saved chats keep a useful room and push no expert out of RAM.
    assert _flag(on, "--cache-ram") == "4096"


def test_the_plain_pinned_launch_stays_where_saved_chats_would_get_no_ram(plans):
    on, off = plans["onedge"][2], plans["offedge"][2]
    assert on == off
    assert H.flag(on, "--moe-cache-mib") is None and H.flag(on, "--load-mode") == "none"


@pytest.mark.parametrize("typed", TYPED)
@pytest.mark.parametrize("gb", HOLE)
def test_a_typed_load_mode_keeps_its_launch(plans, typed, gb):
    on, off = plans[f"on{typed}{gb}"], plans[f"off{typed}{gb}"]
    assert off[2] and on[2] == off[2]
