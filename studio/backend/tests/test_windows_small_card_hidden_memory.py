# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CUDA on Windows counts the memory of other programs as free. Studio adds it to the reserve from 512 MiB on; below that
an expert cache took it, and Qwen4 left 12 MiB of an 8 GB card."""

from __future__ import annotations

import sys

import _launch_plan_harness as H
import pytest
from test_auto_fit_target_trim import _fit_target, windows_cuda  # noqa: F401
from test_second_model_cuda_fit import CUDA_FREE, REFUSED, TOTAL, _spawned, small_card  # noqa: F401

from core.inference import llama_cpp as lc

pytestmark = pytest.mark.xdist_group("windows_small_card_hidden_memory")

RTX5060 = {"cuda_card": ("NVIDIA GeForce RTX 5060", "12.0"), "total_mib": 8151, "width": 8}
RTX4070 = {"cuda_card": ("NVIDIA GeForce RTX 4070", "8.9"), "total_mib": 12282, "width": 16}
IQ3, GEMMA, NEMO = "qwen4_35b_a3b_iq3xxs_v35", "gemma4_26b_a4b_q4kxl", "nemochonk_95b_a7b_q4kxl"
LOW = {"free_mib": 6600, "cuda_free_mib": 7078}
# model, card, --fit-target before and now
CASES = {
    "qwen4": (IQ3, {**RTX5060, **LOW}, None, "1502"),
    "a_little": (IQ3, {**RTX5060, **LOW, "free_mib": 6978}, None, "1124"),
    "at_the_step": (IQ3, {**RTX5060, **LOW, "free_mib": 6566}, None, "1536"),
    "gemma": (GEMMA, {**RTX4070, "free_mib": 10700, "cuda_free_mib": 11182}, None, "1506"),
    # Nothing else on the card, no expert cache, WSL2, and values set by hand: as before.
    "empty": (IQ3, {**RTX5060, **LOW, "free_mib": 7700}, None, None),
    "no_cache": (NEMO, {**RTX5060, **LOW}, None, None),
    "wsl": (IQ3, {**RTX5060, **LOW, "wsl": True}, "512", "512"),
    "typed": (IQ3, {**RTX5060, **LOW, "extra_args": ["--fit-target", "900"]}, "900", "900"),
    "typed_env": (IQ3, {**RTX5060, **LOW, "env": {"LLAMA_ARG_FIT_TARGET": "900"}}, None, None),
    "switch": (IQ3, {**RTX5060, **LOW, "env": {lc._CUDA_FIT_COUNTS_OTHERS_ENV: "0"}}, None, None),
}


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    profiles = {k: {"avail_mib": 27000, **c[1]} for k, c in CASES.items()}
    profiles |= {k + "_alone": {**p, "cuda_free_mib": p["free_mib"]} for k, p in profiles.items()}
    ids = {
        k: f"cuda-{'linux' if 'wsl' in k else 'win'}|{CASES[k.removesuffix('_alone')][0]}|v8|g5|r32|{k}"
        for k in profiles
    }
    run = (list(ids.values()), {}, {"LAUNCH_PLAN_RELEASE": "1"})
    [out] = H.plan_variants(tmp_path_factory.mktemp("hidden"), [run], profiles)
    return {k: out[i] for k, i in ids.items()}


def _other(argv):
    return [a for i, a in enumerate(argv) if "--fit-target" not in (a, argv[i - 1])]


@pytest.mark.parametrize("name", CASES)
def test_the_reserve_of_an_expert_cache_holds_the_hidden_memory(plans, name):
    """Against the same card where CUDA and nvidia-smi agree: only the reserve differs."""
    now, before = plans[name], plans[name + "_alone"]
    assert (_fit_target(before[2]), _fit_target(now[2])) == CASES[name][2:]
    assert _other(now[2]) == _other(before[2])
    assert now[0]["env_added"] == before[0]["env_added"]
    assert ("--moe-cache-mib" in now[2]) == (name != "no_cache")


CACHE = ["llama-server", "--fit", "on", "--moe-cache-mib", "auto"]


@pytest.mark.parametrize(
    "cmd, hidden, target",
    [
        (CACHE, 478, "1502"),
        ([*CACHE, "--fit-target", "1104"], 478, "1502"),
        ([*CACHE, "--fit-target", "1536"], 478, "1536"),
        (CACHE, 0, None),
        (CACHE[:3], 478, None),
        ([*CACHE[:4], "0"], 478, None),
        ([CACHE[0], "--fit", "off", *CACHE[3:]], 478, None),
    ],
)
def test_only_a_smaller_reserve_grows(cmd, hidden, target):
    out = lc._hidden_memory_argv(cmd, {}, hidden)
    assert _fit_target(out) == target and _other(out) == _other(cmd)


@pytest.mark.parametrize("cuda_free, hidden", [(7078, 478), (1900, 364), (1200, 0), (6500, 0)])
def test_it_leaves_memory_to_place_the_model(monkeypatch, windows_cuda, cuda_free, hidden):  # noqa: F811
    monkeypatch.setattr(windows_cuda, "get_cuda_free_mib", lambda: [cuda_free])
    found = []
    free = cuda_free - 478 if cuda_free != 6500 else 6600
    assert lc._windows_cuda_fit_extra_mib(8151, free, 0, [], below_step = found) == 0
    assert found == [hidden]


def test_a_launch_the_reserve_refuses_gets_the_plain_one(tmp_path, monkeypatch, small_card):  # noqa: F811
    monkeypatch.setattr(small_card, "get_cuda_free_mib", lambda: [3400])
    monkeypatch.setattr(lc, "_moe_cache_on", lambda *_: True)
    cmds = _spawned(tmp_path, refuses_above = 1024)
    assert cmds.loaded is True
    assert [_fit_target(c) for c in cmds] == ["1424", None]
    assert _other(cmds[0]) == _other(cmds[1])
