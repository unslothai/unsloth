# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""An extra argument that changes no memory and no placement leaves Auto's plan as it is."""

import sys

import _launch_plan_harness as H
import pytest
from core.inference.llama_server_args import args_that_plan

pytestmark = pytest.mark.xdist_group("test_neutral_extra_args")

_GEMMA_AMD = "rocm-win|gemma4_26b_a4b_q4kxl|v24|g4|r64|"
_NEMO = "cuda-linux|nemochonk_95b_a7b_q4kxl|v%d|g4|r64|"
_NEUTRAL = {
    "metrics": ["--metrics"],
    "sampling": ["--temp", "0.7", "--seed=-1"],
    "cache_ram": ["--cache-ram", "0"],
    "flash": ["--flash-attn", "on"],
}
_CAUTIOUS = {"threads": ["--threads", "8"], "unknown": ["--not-known-yet"]}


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
        # A value that is missing: the next flag still counts.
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
def test_nemochonk_on_16_gb_stays_as_it_was(plans):
    # Which of its two launches is better is not measured. Until then an argument keeps the drafter there.
    auto, metrics, threads = (_facts(plans[_NEMO % 16 + k]) for k in ("auto", "metrics", "threads"))
    assert metrics[:4] == threads[:4] != auto[:4]
    assert metrics[2] == "draft-mtp" and auto[2] != "draft-mtp"
    assert _facts(plans[_NEMO % 24 + "metrics"]) == _facts(plans[_NEMO % 24 + "auto"])


def test_the_planner_asks_only_for_arguments_that_plan():
    # A bare "extra_args" in a condition switches an improvement off for --metrics too.
    import ast
    from pathlib import Path

    from core.inference import llama_cpp

    tree = ast.parse(Path(llama_cpp.__file__).read_text(encoding = "utf-8"))
    load = next(n for n in ast.walk(tree) if getattr(n, "name", "") == "load_model")
    bare = []
    for node in ast.walk(load):
        if isinstance(node, ast.BoolOp):
            # "extra_args or []" only fills in a missing list.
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
    # The paravirtual placement check and the NemoChonk exception mean any argument.
    assert len(bare) == 2, f"use args_that_plan(extra_args): lines {bare}"
