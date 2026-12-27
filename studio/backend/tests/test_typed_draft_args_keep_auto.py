# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _launch_plan_harness as H  # noqa: E402

from core.inference.llama_server_args import (  # noqa: E402
    args_are_server_defaults,
    args_repeat,
    args_set_by_hand,
)

pytestmark = pytest.mark.xdist_group("typed_draft_args")

RELEASE = {"LAUNCH_PLAN_RELEASE": "1"}
AUTO = H.PROFILES["auto"]
KEPT = [
    a.split()
    for a in (
        "--spec-draft-p-min 0",
        "--spec-draft-p-min 0.5",
        "--draft-p-min=0.5",
        "--spec-draft-p-split 0.1",
        "--draft-p-split 0.3",
        "--spec-draft-n-min 1",
        "--spec-draft-sampling greedy",
        "--spec-draft-poll 1",
        "--spec-draft-prio 1",
        "--spec-draft-adaptive",
        "--no-spec-draft-backend-sampling",
        "--spec-draft-p-min 0.5 --temp 0.7",
    )
]
DEFAULTS = [
    a.split()
    for a in (
        "-ngl auto",
        "--n-gpu-layers=auto",
        "-ngld auto",
        "--spec-draft-ngl auto",
        "-ngl -1",
        "--spec-draft-ngl=-1",
        "-ngl auto -ngld auto --spec-draft-p-min 0.5",
        "-ctkd f16 -ctvd f16",
        "--spec-draft-type-k=f16",
        "-td 8 -tbd 8",
        "--spec-draft-threads 8 -ctkd f16 -ngld auto",
    )
]
OTHER = [
    a.split()
    for a in ("--spec-draft-n-max 2", "-ngl 99", "-ngld 0", "-ctkd q8_0 -ctvd q8_0", "-td 4")
]
MIXED = "-ngl auto --spec-draft-ngl auto --spec-draft-p-min 0.5".split()
ENV = {"LLAMA_ARG_N_GPU_LAYERS": "20", "LLAMA_ARG_N_GPU_LAYERS_DRAFT": "0"}
PROFILES = {
    "auto": AUTO,
    "draft_ubatch": {**AUTO, "extra_args": ["--spec-draft-n-ubatch", "0"]},
    **{
        f"{size}{kind}": {**AUTO, size: value, "extra_args": args}
        for size, value in (("n_batch", 3072), ("n_ubatch", 1536))
        for kind, args in (("_mixed", MIXED), ("_tuned", MIXED[-2:]))
    },
    "env": {**AUTO, "env": ENV, "extra_args": MIXED[:4]},
    **{
        f"{kind}{i}": {**AUTO, "extra_args": args}
        for kind, group in (("kept", KEPT), ("default", DEFAULTS), ("other", OTHER))
        for i, args in enumerate(group)
    },
}
QWEN4_12 = "cuda-linux|qwen4_35b_a3b_q4kxl|v12|g4|r64|"
CELLS = {
    QWEN4_12: 131072,
    "cuda-linux|qwen4_35b_a3b_iq3xxs|v08|g3|r32|": 32768,
    "cuda-linux|gemma4_26b_a4b_q4kxl|v16|g4|r64|": None,
}


def _settings(argv):
    out, skip = [], False
    for a in argv[1:]:
        if skip:
            skip = False
        elif a in ("-m", "--port", "--api-key", "--chat-template-file"):
            skip = True
        else:
            out.append(a)
    return out


def _without(argv, args):
    flags = {a.partition("=")[0] for a in args if a.startswith("-")}
    out, i = [], 0
    while i < len(argv):
        name = argv[i].partition("=")[0]
        takes_value = "=" not in argv[i] and i + 1 < len(argv) and not argv[i + 1].startswith("-")
        if name not in flags:
            out += argv[i : i + 1 + takes_value]
        i += 1 + takes_value
    return out


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    H.needs_fork()
    cells = [c + p for c in CELLS for p in PROFILES]
    return H.plan_variants(tmp_path_factory.mktemp("draft_args"), [(cells, {}, RELEASE)], PROFILES)[
        0
    ]


@pytest.mark.parametrize("cell", CELLS)
def test_draft_tuning_and_server_defaults_keep_autos_launch(plans, cell):
    auto, _state, auto_argv = plans[cell + "auto"]
    assert CELLS[cell] is None or H.flag(auto_argv, "-c") == str(CELLS[cell]), auto_argv
    assert H.flag(auto_argv, "--spec-type") == "draft-mtp", auto_argv
    for kind, group in (("kept", KEPT), ("default", DEFAULTS)):
        for i, args in enumerate(group):
            result, _state, argv = plans[cell + f"{kind}{i}"]
            assert _without(_settings(argv), args) == _without(_settings(auto_argv), args), args
            assert result["env_added"] == auto["env_added"], args
            if kind == "kept":
                assert all(a in argv for a in args), args


def test_the_default_micro_batch_of_the_drafter_counts_where_auto_has_it(plans):
    for cell in CELLS:
        auto, typed = plans[cell + "auto"], plans[cell + "draft_ubatch"]
        size = H.flag(auto[2], "--spec-draft-n-ubatch")
        same = _settings(auto[2]) == _settings(typed[2])
        assert same == (cell == QWEN4_12) == (size is None), cell
        assert same or H.flag(typed[2], "--spec-draft-n-ubatch") == "0", cell


@pytest.mark.parametrize("cell", CELLS)
@pytest.mark.parametrize("size", ["n_batch", "n_ubatch"])
def test_server_defaults_beside_one_batch_size_change_nothing(plans, cell, size):
    mixed, tuned = (plans[f"{cell}{size}{kind}"] for kind in ("_mixed", "_tuned"))
    assert _settings(mixed[2]) == _settings(tuned[2])
    assert mixed[0]["env_added"] == tuned[0]["env_added"]
    if cell == QWEN4_12:
        auto, tuning = plans[cell + "auto"], MIXED[-2:]
        assert _without(_settings(mixed[2]), tuning) == _without(_settings(auto[2]), tuning)
        assert mixed[0]["env_added"] == auto[0]["env_added"]


@pytest.mark.parametrize("cell", CELLS)
def test_a_typed_auto_still_wins_over_the_environment(plans, cell):
    argv = plans[cell + "env"][2]
    assert H.flag(argv, "-ngl") in ("auto", "-1"), argv
    assert H.flag(argv, "--spec-draft-ngl") == "auto", argv


def test_a_longer_draft_or_fixed_layers_still_plan_on_their_own(plans):
    auto = plans[QWEN4_12 + "auto"][2]
    for i, args in enumerate(OTHER):
        argv = plans[QWEN4_12 + f"other{i}"][2]
        assert _without(_settings(argv), args) != _without(_settings(auto), args), args


def test_only_real_defaults_count_as_defaults(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising = False)
    assert args_are_server_defaults(["-ngl", "auto"])
    assert args_are_server_defaults(["--spec-draft-ngl=auto", "--seed", "1"])
    assert not args_are_server_defaults(["-ngl", "99"])
    assert not args_are_server_defaults(["-ngl", "auto", "-ngl", "20"])
    assert not args_are_server_defaults(["-ngl", "auto", "-c", "4096"])
    assert not args_are_server_defaults(["--spec-draft-p-min", "0.5"])
    assert args_are_server_defaults(["-ngl", "-1", "-ngld=-1"])
    assert not args_are_server_defaults(["--no-warmup"])
    assert not args_are_server_defaults(["-ngl", "auto", "--offline"])
    assert not args_repeat(["-ngl", "auto"], ["llama-server", "-ngl", "20"])
    assert args_repeat(["-ngl", "auto"], ["llama-server", "-ngl", "-1"])
    for name, flag in zip(ENV, ("-ngl", "-ngld")):
        assert args_repeat([flag, "auto"], ["llama-server"])
        monkeypatch.setenv(name, "auto")
        assert args_repeat([flag, "-1"], ["llama-server"])
        monkeypatch.setenv(name, "3")
        assert not args_repeat([flag, "auto"], ["llama-server"])
    assert args_set_by_hand(["--spec-draft-p-min"]) == ["--spec-draft-p-min"]


def test_the_drafters_own_defaults(monkeypatch):
    for name in ("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "LLAMA_ARG_SPEC_DRAFT_N_UBATCH"):
        monkeypatch.delenv(name, raising = False)
    mtp = ["llama-server", "--spec-type", "draft-mtp"]
    assert args_repeat(["-ctkd", "f16", "--spec-draft-n-ubatch", "0"], mtp)
    assert not args_repeat(["-ctkd", "q8_0"], mtp)
    assert not args_repeat(["-ctkd", "f16"], [*mtp, "--spec-draft-type-k", "q8_0"])
    assert not args_repeat(["--spec-draft-n-ubatch", "0"], [*mtp, "--spec-draft-n-ubatch", "64"])
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "q8_0")
    assert not args_repeat(["-ctkd", "f16"], mtp)
    assert args_repeat(["-td", "8", "-tbd", "8"], mtp, 8) and not args_repeat(["-td", "8"], mtp)
    assert args_repeat(["-td", "4", "-tbd", "6"], [*mtp, "-t", "4", "-tb", "6"], 8)
    assert args_repeat(["-tbd", "4"], [*mtp, "-t", "4"], 8)
    assert not args_repeat(["-td", "8"], [*mtp, "-t", "4"], 8)
    assert not args_repeat(["-td", "8"], ["llama-server", "--spec-type", "draft-dflash"], 8)


def test_a_draft_count_set_by_hand_never_becomes_the_two_length_rule(tmp_path_factory):
    H.needs_fork()
    cell = "cuda-linux|qwen4_35b_a3b_q4kxl|v24|g4|r64|"
    profiles = {"auto": AUTO}
    for n in (3, 7):
        profiles[f"typed{n}"] = {**AUTO, "extra_args": ["--spec-draft-n-max", str(n)]}
        profiles[f"field{n}"] = {**AUTO, "depth": n}
    plans = H.plan_variants(
        tmp_path_factory.mktemp("draft_count"),
        [([cell + p for p in profiles], {}, RELEASE)],
        profiles,
    )[0]
    rule = {p: plans[cell + p][0]["env_added"].get("LLAMA_DFLASH2_P_CUM") for p in profiles}
    assert rule.pop("auto") and not any(rule.values()), rule
    for n in (3, 7):
        for p in (f"typed{n}", f"field{n}"):
            assert H.flag(plans[cell + p][2], "--spec-draft-n-max") == str(n), p
    ctx = {p: H.flag(plans[cell + p][2], "-c") for p in profiles}
    assert ctx["typed3"] == ctx["auto"], ctx
