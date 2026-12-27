# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys

import _launch_plan_harness as H
import pytest
from core.inference.llama_server_args import args_that_plan

pytestmark = pytest.mark.xdist_group("test_neutral_extra_args")

_GEMMA_AMD = "rocm-win|gemma4_26b_a4b_q4kxl|v24|g4|r64|"
_NEMO = "cuda-linux|nemochonk_95b_a7b_q4kxl|v%d|g4|r64|"
_NEMO_WIN = "cuda-win|nemochonk_95b_a7b_q4kxl|v16|g4|r64|"
_NEUTRAL = {
    "metrics": ["--metrics"],
    "sampling": ["--temp", "0.7", "--seed=-1"],
    "cache_ram": ["--cache-ram", "0"],
    "flash": ["--flash-attn", "on"],
}
# Another count than the 8 that llama-server takes on the simulated PC.
_CAUTIOUS = {"threads": ["--threads", "6"], "unknown": ["--not-known-yet"]}


@pytest.mark.parametrize(
    "args, left",
    [
        (None, []),
        (["--metrics", "--temp", "0.7", "--top_k=40", "-s", "-1"], []),
        (["--metrics", "--no-kv-offload"], ["--no-kv-offload"]),
        (["--temp", "0.7", "-c", "8192"], ["-c", "8192"]),
        (["--flash-attn", "off"], ["--flash-attn", "off"]),
        (["--flash-attn", "on", "-fa=off"], ["-fa=off"]),
        (["--new-flag", "--metrics", "7"], ["--new-flag", "7"]),
        (["--temp", "--no-kv-offload"], ["--temp", "--no-kv-offload"]),
        (["--temp"], ["--temp"]),
    ],
)
def test_only_known_neutral_arguments_are_left_out(args, left):
    assert args_that_plan(args) == left


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    auto = H.PROFILES["auto"]
    profiles = {k: {**auto, "extra_args": v} for k, v in {**_NEUTRAL, **_CAUTIOUS}.items()}
    profiles["field"] = {**auto, "cache_ram": 0}
    cells = [_GEMMA_AMD + k for k in ("auto", *profiles)]
    cells += [_NEMO % card + k for card in (16, 24) for k in ("auto", "metrics", "threads")]
    cells += [_NEMO_WIN + k for k in ("auto", "metrics")]
    return H.plan_variants(
        tmp_path_factory.mktemp("plans"), [(cells, {}, {"LAUNCH_PLAN_RELEASE": "1"})], profiles
    )[0]


def _facts(plan):
    argv = plan[2]
    return (
        int(H.flag(argv, "-c")),
        H.flag(argv, "--parallel"),
        H.flag(argv, "--spec-type"),
        H.flag(argv, "--ubatch-size"),
        plan[0]["env_added"],
    )


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_a_neutral_argument_costs_no_context(plans):
    auto = _facts(plans[_GEMMA_AMD + "auto"])
    for name, args in _NEUTRAL.items():
        plan = plans[_GEMMA_AMD + name]
        assert _facts(plan) == auto, name
        assert plan[2][-len(args) :] == args or args[0] in plan[2], name
    assert _facts(plans[_GEMMA_AMD + "field"]) == auto
    for name in _CAUTIOUS:
        assert _facts(plans[_GEMMA_AMD + name])[0] < auto[0], name


@pytest.mark.skipif(sys.platform != "linux", reason = "Linux launch harness")
def test_nemochonk_on_16_gb_keeps_its_expert_cache(plans):
    # The cache writes 1.7 to 2.6x as fast there as the drafter.
    for card in (_NEMO % 16, _NEMO_WIN, _NEMO % 24):
        assert plans[card + "metrics"][2][1:].count("--moe-cache-mib") == 1
        assert _facts(plans[card + "metrics"]) == _facts(plans[card + "auto"])
    # Studio cannot judge this: plan carefully.
    assert _facts(plans[_NEMO % 16 + "threads"])[2] == "draft-mtp"


def test_the_planner_asks_only_for_arguments_that_plan():
    # A bare test would switch an improvement off for --metrics.
    import ast
    from pathlib import Path

    from core.inference import llama_cpp

    tree = ast.parse(Path(llama_cpp.__file__).read_text(encoding = "utf-8"))
    load = next(n for n in ast.walk(tree) if getattr(n, "name", "") == "load_model")
    bare = []
    for node in ast.walk(load):
        if isinstance(node, ast.BoolOp):
            tail = node.values[-1]
            fills = isinstance(node.op, ast.Or) and isinstance(tail, (ast.List, ast.Tuple))
            asked = [] if fills else node.values
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            asked = [node.operand]
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "") == "bool":
            asked = node.args
        else:
            continue
        bare += [n.lineno for n in asked if isinstance(n, ast.Name) and n.id == "extra_args"]
    # The paravirtual check means any argument.
    assert len(bare) == 1, f"use args_that_plan(extra_args): lines {bare}"
