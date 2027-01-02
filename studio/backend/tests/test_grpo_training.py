# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError

_BACKEND = Path(__file__).resolve().parent.parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from core.training.training import (  # noqa: E402
    _optimizer_overrides,
    _tensorboard_overrides,
    apply_save_strategy,
)
from models.training import TrainingStartRequest  # noqa: E402

_TRAINER = _BACKEND / "core" / "training" / "trainer.py"
_WORKER = _BACKEND / "core" / "training" / "worker.py"

GSM8K_REWARDS = [
    {"type": "numeric_match", "weight": 2.0},
    {"type": "xml_format", "weight": 0.5},
]


def _grpo(**kw):
    settings = {"rewards": GSM8K_REWARDS}
    settings.update(kw)
    return settings


def _request(**kw):
    kw.setdefault("training_type", "GRPO")
    kw.setdefault("format_type", "auto")
    kw.setdefault("batch_size", 2)
    kw.setdefault("gradient_accumulation_steps", 4)
    if kw["training_type"] == "GRPO" or kw.get("rl_method"):
        kw.setdefault("grpo", _grpo())
        kw.setdefault("eval_steps", 0)
    return TrainingStartRequest(model_name = "unsloth/test", **kw)


def _grpo_module():
    from core.training import grpo
    return grpo


# ---------------------------------------------------------------- request model


def test_grpo_training_type_is_a_lora_run_with_an_rl_objective():
    request = _request()
    assert request.training_type == "LoRA/QLoRA"
    assert request.rl_method == "grpo"
    assert request.packing is False
    assert request.train_on_completions is False
    assert float(request.learning_rate) == 5e-6
    assert [r.type for r in request.grpo.rewards] == ["numeric_match", "xml_format"]


def test_explicit_learning_rate_is_kept():
    assert float(_request(learning_rate = "1e-5").learning_rate) == 1e-5


def test_supervised_requests_are_unchanged():
    request = _request(training_type = "LoRA/QLoRA")
    assert request.rl_method is None and request.grpo is None
    assert request.learning_rate == "2e-4"


def test_rl_method_needs_settings_and_settings_need_rl_method():
    with pytest.raises(ValidationError, match = "needs the grpo settings"):
        TrainingStartRequest(model_name = "m", format_type = "auto", training_type = "GRPO")
    with pytest.raises(ValidationError, match = "need rl_method"):
        TrainingStartRequest(
            model_name = "m", format_type = "auto", training_type = "LoRA/QLoRA", grpo = _grpo()
        )


@pytest.mark.parametrize("training_type", ["Full Finetuning", "Continued Pretraining"])
def test_grpo_trains_an_adapter_only(training_type):
    with pytest.raises(ValidationError, match = "GRPO trains a LoRA adapter"):
        TrainingStartRequest(
            model_name = "m",
            format_type = "auto",
            training_type = training_type,
            rl_method = "grpo",
            grpo = _grpo(),
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"rewards": []},
        {"rewards": [{"type": "python", "code": "def f(): ..."}]},
        {"rewards": [{"type": "exact_match", "code": "import os"}]},
        {"rewards": [{"type": "exact_match"}], "reward_code": "x"},
        {"rewards": [{"type": "exact_match", "weight": True}]},
        {"rewards": [{"type": "exact_match", "weight": float("nan")}]},
        {"rewards": [{"type": "xml_format", "think_tag": "<think>"}]},
        {"rewards": [{"type": "exact_match"}], "num_generations": 1},
        {"rewards": [{"type": "exact_match"}], "num_generations": True},
        {"rewards": [{"type": "exact_match"}], "temperature": 0},
        {"rewards": [{"type": "exact_match"}], "loss_type": "ppo"},
        {"rewards": [{"type": "exact_match"}] * 9},
    ],
)
def test_invalid_grpo_settings_are_rejected(settings):
    with pytest.raises(ValidationError):
        TrainingStartRequest(
            model_name = "m", format_type = "auto", training_type = "GRPO", grpo = settings
        )


def test_unset_optional_settings_keep_core_defaults():
    settings = _request().grpo
    assert settings.beta is None
    assert settings.loss_type is None
    assert settings.importance_sampling_correction is None
    assert settings.use_vllm is False
    assert settings.num_generations == 4


# ---------------------------------------------------------------- reward library


def _score(
    spec,
    completions,
    answers = None,
):
    funcs, weights = _grpo_module().build_reward_functions([spec])
    kwargs = {} if answers is None else {"answer": answers}
    return funcs[0](prompts = [None] * len(completions), completions = completions, **kwargs)


def _chat(text):
    return [{"role": "assistant", "content": text}]


@pytest.mark.parametrize("answer", [r"\(q = 2, p = 7\)", "(q, p) = (2, 7)", "q=2 and p=7"])
@pytest.mark.parametrize(
    "reply, score",
    [
        ("q=2, p=7", 1),
        (r"p = 7 \text{ and } q = 2", 1),
        ("(p,q) = (7,2)", 1),
        ("So the primes are $p = 7$ and $q = 2$.", 1),
        ("So the primes are $p = 2$ and $q = 7$.", 0),
        ("The answer is $p = 7$ and $q = 2$.", 1),
        ("p = 2 and q = 7", 0),
        ("(p,q) = (2,7)", 0),
        ("q=3, p=7", 0),
        ("q=2, r=7", 0),
        ("p=7", 0),
    ],
)
def test_numeric_match_compares_assignments_by_name(answer, reply, score):
    completions = [_chat(f"<answer>{reply}</answer>")]
    assert _score({"type": "numeric_match"}, completions, [answer]) == [score]


@pytest.mark.parametrize(
    "answer, reply, score",
    [
        ("q = 2, p = 7", "q = 2\np = 7", 1),
        ("q = 2, p = 7", "So p = 7.\n\nThus q = 2.\nDone!", 1),
        ("q = 2, p = 7", "p = 7\n\tq = 2", 1),
        ("q = 2, p = 7", "- $p = 7$\n- $q = 2$", 1),
        ("q = 2, p = 7", "q = 5\np = 7", 0),
        ("q = 2, p = 7, r = 1", "p = 7, r = 1, -q = 2", 0),
        ("-q = 2, p = 7, r = 1", "r = 1", 1),
        ("q = 2, p = 7", "q = \\sqrt{4} = 2\np = 7", 1),
        ("q = 2, p = 7", "q = 2, p = 7\nThe sum is 9.", 0),
        ("q = 2, p = 7", "For n = 14, p = 7, q = 2", 1),
        ("q = 2, p = 7", "(n, p, q) = (14, 7, 2)", 1),
        ("q = 2, p = 7", "So the pair is (p, q) = (7, 2).", 1),
        ("q = 2, p = 7", "P = 7; Q = 2", 1),
        ("q = 2, p = 7", "(2, 7)", 1),
        ("q = 2, p = 7", "q = 2 cm, p = 7 cm", 1),
        ("q = 2, p = 7", "q is two\np = 7", 1),
        ("x = 2, y = 3", "y = 3!, x = 2", 0),
        ("x = 2, y = 3", "y = 3%, x = 2", 0),
        ("x = 2, y = 3", "y = 3², x = 2", 0),
        ("x = 2, y = 3", "y = 3 × 2, x = 2", 0),
        ("x = 2, y = 3", "y = 3 or 4, x = 2", 0),
        ("x = 2, y = 3", "y = 3 ± 1, x = 2", 0),
        ("x = 2, y = 3", "y = 3 (mod 5), x = 2", 0),
        ("x = 2, y = 3", "2 y = 3, x = 2", 0),
        ("x = 2, y = 3", "2 × y = 3, x = 2", 0),
        ("x = 2, y = 3", r"2 \cdot y = 3, x = 2", 0),
        ("x = 2, y = 3", "(y, x) = (3, 2) / 2, z = 0", 0),
        ("x = 2, y = 3", r"\frac{1}{2} y = 3, x = 2", 0),
        ("x = 2, y = 3", "Done! y = 3, x = 2", 1),
        ("x = 2, y = 3", "x = 0.\nFinally x = 2e0 and y = 3.", 1),
        ("x = 2, y = 3", "x = 0.\nFinally x = \\sqrt{4} and y = 3.", 1),
        ("x = 1.5, y = 3", "x = 1 1/2, y = 3", 1),
        ("x = 1.5, y = 3", "y = 3, x = 1", 0),
        ("x = 2, y = 3", "f(y, x) = (3, 2)", 0),
        ("x = 2, y = 3", r"f\left(y, x\right) = (3, 2)", 0),
        ("x = 2, y = 3", "So (y, x) = (3, 2)", 1),
        ("x = 2, y = 3", r"\sin y = 3, x = 2", 0),
        ("x = 2, y = 3", "x = 2, y = 3!", 1),
        ("a = 1, A = 2", "A = 1, a = 2", 0),
        (r"\alpha = 2, \varphi = 3", r"\phi = 3, \alpha = 2", 1),
        (r"\alpha = 2, \beta = 3", r"\alpha = 9, \beta = 3", 0),
        ("x_1 = 2, x_2 = 3", "x_{2} = 3, x_{1} = 2", 1),
        ("x_1 = 2, x_2 = 3", "x_1 = 9, x_2 = 3", 0),
        ("p + q = 9, r = 3", "q = 4, p = 5, r = 3", 1),
        (r"\sin x = 1, y = 3", "x = 90, y = 3", 1),
        ("Since a = 2, b = 3.", "b = 3", 1),
        ("First x = 2, y = 3.\nThe total is 5.", "x = 2\nThe total is 5", 1),
        ("x = 2, x = 3", "x = 3", 1),
        ("x = 5", "x = 4, y = 5", 1),
    ],
)
def test_named_answers_do_not_take_points_from_right_replies(answer, reply, score):
    completions = [_chat(f"<answer>{reply}</answer>")]
    assert _score({"type": "numeric_match"}, completions, [answer]) == [score]


_NAMED = r"\( q = 2, p = 7 \)"


@pytest.mark.parametrize(
    "answer, reply, score",
    [
        (_NAMED, r"p = 7 \text{ and } q = 2", 1),
        (_NAMED, r"p = 2 \text{ and } q = 7", 0),
        (_NAMED, "q = 2, p = 7", 1),
        (_NAMED, "(p, q) = (7, 2)", 1),
        (_NAMED, "(p, q) = (2, 7)", 0),
        (_NAMED, "(p = 7, q = 2)", 1),
        (_NAMED, "$p=7$ and $q=2$", 1),
        (_NAMED, "p = 7\nq = 2", 1),
        (_NAMED, "\\[\np = 7\n\\]\n\\[\nq = 2\n\\]", 1),
        (_NAMED, r"\begin{cases} p = 7 \\ q = 2 \end{cases}", 1),
        (_NAMED, r"\begin{align} p &= 7 \\ q &= 2 \end{align}", 1),
        (_NAMED, "**p = 7, q = 2**\n\nHope this helps!", 1),
        (_NAMED, "First p = 1, q = 3.\nNo: p = 7 and q = 2", 1),
        (_NAMED, "First p = 7, q = 2.\nThat fails, so p = 5 and q = 7", 0),
        (_NAMED, "Take p = 7.\nThis is wrong.\nTake q = 2", 0),
        (_NAMED, "We reject p = 7, q = 2; the answer is 9.", 0),
        (_NAMED, "Not p = 7, q = 2.\nIt is 9.", 0),
        (_NAMED, "p = 7x, q = 2", 0),
        (_NAMED, "p = 7, r = 2", 0),
        (_NAMED, "p = 7", 0),
        (_NAMED, "7", 0),
        (_NAMED, "(2, 7)", 1),
        (_NAMED, "(7, 2)", 1),
        (_NAMED, "(9, 7)", 0),
        ("(x, y) = (3, 1)", "x = 3, y = 1", 1),
        ("(x, y) = (3, 1)", "x = 1, y = 3", 0),
        ("$(a,b,c)=(1,3,7)$", "(1, 3, 7)", 1),
        (r"$x = \frac{1}{2}$ and $y = -1$", "(y, x) = (-1, 0.5)", 1),
        ("(x = 1,000, y = 2)", "y = 2, x = 1000", 1),
        ("x = 1000, y = 2", "y = 2, x = 1,000", 1),
        ("a_1 = 1, a_2 = 5", "a_{2} = 5, a_{1} = 1", 1),
        ("x = 2, y = 3", "a = 2, b = 3", 1),
        ("x = 2, y = 3", "(3, 2)", 0),
        ("a = 2, b = 3, c = 2", "(2, 3, 2) and (3, 2, 2)", 1),
        ("x = 2, y = 3", "From x + y = 5 and x - y = -1 we get x = 2 and y = 3", 1),
        (_NAMED, "(p,q) = (7,2)", 1),
        (_NAMED, "(p,q) = (2,7)", 0),
        (_NAMED, "So p = 7 and q = 2.\n\nHope this helps!", 1),
        (_NAMED, "So the answer is $p = 7$, $q = 2$.", 1),
        (_NAMED, "**p = 7, q = 2**", 1),
        (_NAMED, "p=7", 0),
        (_NAMED, "Two values, 2 and 7", 1),
        (_NAMED, "p = 7.0, q = 2.0", 1),
        (_NAMED, "p = 7 cm, q = 2 cm", 1),
        (_NAMED, "q = 2, p = 14/2", 1),
        ("(x, y) = (3, 1)", "(x,y)=(3,1)", 1),
        ("(x, y) = (3, 1)", "x=1,y=3", 0),
        ("x = 1, y = 2", r"x = 1 \quad y = 2", 1),
        (r"$x = \frac{1}{2}$ and $y = -1$", "(y,x)=(-1,0.5)", 1),
        (r"$x = \frac{1}{2}$ and $y = -1$", r"y = -1, x = \frac12", 1),
        ("x = 1,000, y = 2", "y = 2, x = 1000", 1),
        ("(x, y) = (1,000, 2)", "y = 2, x = 1000", 1),
        ("x = 2 and x = 3", "x = 3", 1),
        ("x = 2, y = 3", "a = 9, b = 3", 0),
        ("x = 2, y = 3", "x = 2, y = 3, so x + y = 5", 0),
        ("x = 2, y = 3", "y = x + 1 = 3 and x = 2", 0),
        ("x = −2, y = 3", "y = 3, x = -2", 1),
        ("(x=2, y=3)", "y = 3, x = 2", 1),
        # An answer that cannot be read as a list, and references that are not one: the last number.
        ("x = 2, y = 3", "Two and three, that is 2 and 3", 1),
        ("x = 2 or x = 3", "3", 1),
        ("x = 5", "5", 1),
    ],
)
def test_numeric_match_compares_named_values_by_name(answer, reply, score):
    for completion in (_chat(f"<answer>{reply}</answer>"), reply):
        assert _score({"type": "numeric_match"}, [completion], [answer]) == [score]


@pytest.mark.parametrize(
    "reply, score",
    [
        (r"\boxed{p = 7, q = 2}", 1),
        (r"So $p = \boxed{7}$ and $q = \boxed{2}$.", 1),
        (r"So $p = \boxed{2}$ and $q = \boxed{7}$.", 0),
        (r"So $p = \boxed{9}$ and $q = \boxed{2}$.", 0),
        (r"\boxed{p = 7}, \boxed{q = 2}", 1),
        ("$$p = \\boxed{7}$$\n$$q = \\boxed{2}$$\nCheck: 7 + 2 = 9", 1),
        (r"So $(p, q) = \boxed{(7, 2)}$", 1),
        (r"So $(p, q) = \boxed{(2, 7)}$", 0),
        (r"p = 7 and q = 2, so \boxed{7}", 0),
        (r"\boxed{7}", 0),
    ],
)
def test_numeric_match_reads_names_around_the_box(reply, score):
    assert _score({"type": "numeric_match"}, [_chat(reply)], [_NAMED]) == [score]
    assert _score({"type": "numeric_match", "extract": "boxed"}, [reply], [_NAMED]) == [score]


def test_numeric_match_reads_named_boxes():
    replies = [
        (r"\boxed{x = 2},\ \boxed{y = 3}", 1),
        (r"So $x = \boxed{2}$ and $y = \boxed{3}$.", 1),
        (r"So $x = \boxed{9}$ and $y = \boxed{3}$.", 0),
        (r"\boxed{3}", 0),
    ]
    for reply, score in replies:
        assert _score({"type": "numeric_match"}, [reply], ["x = 2, y = 3"]) == [score]


def test_numeric_match_named_values_keep_the_tolerance_and_last_number_mode():
    spec = {"type": "numeric_match", "tolerance": 0.5}
    assert _score(spec, ["p = 7.4, q = 2.4", "p = 7.6, q = 2"], [_NAMED] * 2) == [1, 0]
    spec = {"type": "numeric_match", "extract": "last_number"}
    assert _score(spec, ["p = 1, q = 7"], [_NAMED]) == [1]


@pytest.mark.parametrize("mode", ["auto", "boxed", "last_line"])
def test_named_answers_in_several_boxes_or_lines_keep_their_credit(mode):
    spec = {"type": "numeric_match", "extract": mode}
    several = _chat("So $\\boxed{q = 2}$\nand $\\boxed{p = 7}$")
    bare = _chat("So $\\boxed{2}$\nand $\\boxed{7}$")
    assert _score(spec, [several, bare], ["q = 2, p = 7"] * 2) == [1, 1]
    hashes = _chat("#### q = 2\n#### p = 7")
    assert _score({**spec, "extract": "auto"}, [hashes], ["q = 2, p = 7"]) == [1]
    braced = _chat(r"\boxed{x_{1} = 2}" "\n" r"\boxed{x_{2} = 7}")
    assert _score(spec, [braced], ["x_1 = 2, x_2 = 7"]) == [1]
    assert _score(spec, [_chat("So $\\boxed{p = 7}$")], ["q = 2, p = 7"]) == [0]


def test_named_answers_in_unfinished_reasoning_get_no_credit():
    boxes = r"Let me try x = \boxed{2} and y = \boxed{3}"
    replies = [f"<think>{boxes}", [{"role": "assistant", "reasoning_content": boxes}]]
    replies.append(f"<think>x = 9</think>{boxes}")
    assert _score({"type": "numeric_match"}, replies, ["x = 2, y = 3"] * 3) == [0, 0, 1]
    for mode in ("full", "last_line"):
        spec = {"type": "numeric_match", "extract": mode}
        replies = [
            "<think>x = 9, y = 9</think>- x = 2e0, y = 3",
            "<think>x = 2</think>- y = 7, x = 2",
        ]
        assert _score(spec, replies, ["x = 2, y = 3"] * 2) == [1, 0]


def test_named_answers_stay_linear_on_endless_output():
    units = ["a=1,", "a=1\n", "(a,", "x_{a", "\\a_", "- ", " ", "\n", "and "]
    units.append("".join(f"x_{i} = {i}\n" for i in range(14_000)))
    replies = [_chat("q=2 " + unit * (200_000 // len(unit)) + " p=7") for unit in units]
    start = time.perf_counter()
    _score({"type": "numeric_match"}, replies, ["q=2, p=7"] * len(units))
    assert time.perf_counter() - start < 30


def test_named_answers_keep_the_tolerance_last_number_and_single_values():
    spec = {"type": "numeric_match", "tolerance": 0.01}
    answer = [r"\(x = \frac{1}{2}\), \(y = -1\)"]
    assert _score(spec, ["(y,x)=(-1,.501)"], answer) == [1]
    assert _score(spec, ["(y,x)=(-1,.52)"], answer) == [0]
    assert _score({**spec, "extract": "last_number"}, ["x=3,y=-1"], answer) == [1]
    assert _score(spec, ["y = 5"], ["x = 5"]) == [1]


@pytest.mark.parametrize(
    "answer, reply, score",
    [
        ("(2, 3)", "(2, 3)", 1),
        ("(2, 3)", "(2,3)", 1),
        ("(2, 3)", "(9, 3)", 0),
        ("(2, 3)", "3", 0),
        ("(2, 3)", "(3, 2)", 0),
        ("(2, 3)", "(2, 0, 3)", 0),
        ("(2, 3)", "(2, x)", 0),
        ("(2, 3)", "The answer is (2, 3).", 1),
        ("(2, 3)", "(x, y) = (2, 3)", 1),
        ("(2, 3)", "x = 2, y = 3", 1),
        ("(2, 3)", r"$x = 2 \text{ and } y = 3$", 1),
        ("(2, 3)", "x = 3, y = 2", 0),
        ("(2, 3)", r"\boxed{\left(2, 3\right)}", 1),
        ("(2, 3)", "First (9, 9).\nSo it is $(2, 3)$", 1),
        (r"\((\N{MINUS SIGN}2, 3.5, 4)\)", "(-2, 3.5000001, 4)", 1),
        (r"\left(\frac{1}{2}, 3\right)", "(1/2, 3)", 1),
        (r"\left(\frac{1}{2}, 3\right)", "(1/4, 3)", 0),
        (r"\left(\frac{1}{2}, 3\right)", r"\left( x = \frac{1}{2}, y = 3 \right)", 1),
        (r"\left(\frac{1}{2}, 3\right)", r"x = \frac{1}{2}, \quad y = 3", 1),
        ("(2, 3)", "\\[\n(2, 3)\n\\]", 1),
        ("(2, 3)", "The answer is (2, 3).\n\nHope this helps!", 1),
        ("(2, 3)", "(2,\n3)", 1),
        ("(2, 3)", "\\left(\n2,\n3\n\\right)", 1),
        ("(2, 3)", "We reject (2, 3); the answer is 9.", 0),
        ("(2, 3)", "Not (2, 3).\nIt is 9.", 0),
        ("(2, 3)", "Not (9, 3), so x = 2, y = 3", 1),
        ("(2, 3)", "So x = 2 and y = 3.", 1),
        ("(2, 3)", "So x = 9 and y = 3.", 0),
        ("(1, 2, 3)", "x = 1, y = 2, and z = 3", 1),
        ("(2, 3)", r"\bigl(2, 3\bigr)", 1),
        ("(2, 3)", "[2, 3)", 0),
        ("(-2, 3)", "(- 2, 3)", 1),
        ("(- 2, 3)", "(2, 3)", 0),
        (r"(\frac12, 3)", "(0.5, 3)", 1),
        ("(1,000, 2,000)", "(1000, 2000)", 1),
        ("(1000, 2000)", "(1,000, 2,000)", 1),
        ("(100, 200)", "(100,200)", 1),
        ("(0,100)", "(5, 100)", 0),
        ("(1,234)", "1,234", 1),
        ("(1,234.5)", "1234.5", 1),
        (r"(1,\!234)", "1234", 1),
        ("[2, 3)", "[2, 3)", 1),
        (r"\{1, 2\}", r"\{1, 2\}", 1),
        ("3", "(2, 3)", 1),
        ("(2, x)", "2", 1),
        ("(1, 2), (3, 4)", "4", 1),
    ],
)
def test_numeric_match_grades_every_number_of_an_ordered_answer(answer, reply, score):
    answer = answer.replace(r"\N{MINUS SIGN}", "\N{MINUS SIGN}")
    assert _score({"type": "numeric_match"}, [_chat(f"<answer>{reply}</answer>")], [answer]) == [
        score
    ]


@pytest.mark.parametrize(
    "reply, tolerance, score",
    [("(2.4, 3)", 0.5, 1), ("(2, 3.4)", 0.5, 1), ("(2.6, 3)", 0.5, 0), ("(2.1, 3)", 0, 0)],
)
def test_numeric_match_tolerance_holds_for_every_number(reply, tolerance, score):
    spec = {"type": "numeric_match", "tolerance": tolerance}
    assert _score(spec, [_chat(reply)], ["(2, 3)"]) == [score]


@pytest.mark.parametrize(
    "reply",
    [
        "(" * 200_000 + "1,",
        "( 1," * 50_000,
        "(1," + " " * 200_000,
        "1, " * 70_000,
        "1,2" + "\n " * 90_000,
    ]
    + ["1" * 200_000 + ",2", "(1," + "\\frac{" * 30_000 + "1", "1" + ",000" * 50_000 + ", 2"],
)
def test_numeric_match_of_an_ordered_answer_reads_endless_output_quickly(reply):
    start = time.perf_counter()
    assert _score({"type": "numeric_match"}, [_chat(reply)], ["(2, 3)"]) == [0]
    assert time.perf_counter() - start < 5


def test_last_number_mode_still_reads_one_number():
    spec = {"type": "numeric_match", "extract": "last_number"}
    assert _score(spec, [_chat("(9, 3)")], ["(2, 3)"]) == [1]


@pytest.mark.parametrize(
    "power, equal, wrong",
    [
        (r"\(3^{16}\)", "43046721", "16"),
        (r"\(3^{16}\)", "43,046,721", "2^{16}"),
        ("3^{16}", "The answer is $3^{16} = 43046721$.", "4^{16}"),
        ("3^{16}", "So there are **3^16** ways.", "So there are **16** ways."),
        ("110^2", "12100", "2"),
        ("100^2", "10^4", "10^2"),
        ("2^24", r"\boxed{4^{12}}", "24"),
        ("6^{-4}", r"\frac{1}{1296}", "-4"),
        ("-2^2", "-4", "(-2)^2"),
        ("(-2)**2", "4", "2"),
        ("3^40", str(3**40), "40"),
        ("2^4950", "4^2475", "3^4950"),  # above the largest float
        ("2^4950", "2^{4950}", "4950"),
        ("2^-30", "4^-15", "0"),
        ("2^-2000", "4^{-1000}", "0"),  # below the smallest float
        ("0^5", "0", "5"),
        ("3^{16}", r"\left(3\right)^{16}", "16"),
        ("3^{16}", "3^(16)", r"\left(-2\right)^{16}"),
        ("3^{16}", r"\approx3^{16}", r"\approx2^{16}"),
        ("3^{16}", r"=\,3^{16}", r"\,2^{16}"),
        ("3^{16}", r"\text{is }3^{16}", r"\text{is }2^{16}"),
        ("3^{16}", r"with \sqrt{9} we get 43046721", r"with \sqrt{9} we get 16"),
        ("2^{-3}", "2^(-3)", "2**(-4)"),
        ("2^{-3}", "2**(-3)", "-3"),
        ("2^4", "2**(4)", "2**{3}"),
        ("-2^4", "-$2^4$", "$2^4$"),
        ("10^2", "10^(2)", "2"),
        ("-(2^4)", "-16", "16"),
        ("-((2^4))", "-2^4", "16"),
        ("2^4", r"\left(2^4\right)", r"\sin(2^4)"),
        ("2^4", "that is (2^4)", r"\cos\left(2^4\right)"),
        (r"-\left(-2^4\right)", "16", "-16"),
        ("(10)^2", "(-10)^2", "2^1"),
        ("10^(-3)", "10^{-3}", "-3"),
    ],
)
@pytest.mark.parametrize("extract", ["auto", "last_number"])
def test_numeric_match_grades_the_value_of_an_integer_power(power, equal, wrong, extract):
    spec = {"type": "numeric_match", "extract": extract}
    replies = [
        _chat(f"<think>2^5</think><answer>{reply}</answer>") for reply in (power, equal, wrong)
    ]
    assert _score(spec, replies, [power] * 3) == [1, 1, 0]
    if extract == "auto" and "So there" not in equal:
        assert _score(spec, [power, "0.123"], [equal] * 2) == [1, 0]


def test_numeric_match_powers_inside_expressions_units_and_limits():
    spec = {"type": "numeric_match"}
    replies = ["5 + 3^2", "36 cm^2", "3^2, finally 7", "x^2", "2^{3^2}", "2^999999999"]
    assert _score(spec, replies, ["14", "36", "7", "2", "512", "2^999999999"]) == [1] * 6
    assert _score(spec, [r"3^2\pi"] * 2, ["28.2743339", "2"]) == [1, 0]
    assert _score({"type": "exact_match"}, ["2^3"], ["8"]) == [0]
    products = [
        r"2^3 \times \pi",
        r"2^3/\pi",
        r"\frac{2^3}{\pi}",
        r"(2^3)\,\pi",
        "2^3 * pi",
        "2^3π",
    ]
    assert _score(spec, products, ["8"] * 6) == [0] * 6
    assert _score(spec, products, [r"2^{3}\pi"] * 6) == [1, 0, 0, 1, 1, 1]
    unread = ["(2^3)!", "(2^3)^x", r"\left(2^3\right)^n", "((2^3))!"]
    assert _score(spec, unread, ["8"] * 4) == [0] * 4
    symbols = ["2^3/x", "2^3 + x", r"2^3 \cdot \sqrt{x}", r"\frac{2^3}{n}", "(2^3) - y, y > 0"]
    assert _score(spec, symbols, ["8"] * 5) == [0] * 5
    prose = ["2^3 - a small number", "**2^3** (a)", "2^3\n\n- I checked it"]
    assert _score(spec, prose, ["8"] * 3) == [1] * 3
    assert _score(spec, ["√(2^4)", "√2^4", "∛((-2)^4)"], ["16"] * 3) == [0] * 3
    assert _score(spec, ["2^3 pints", r"2^3 \pm 0"], ["8", "0"]) == [1, 1]


@pytest.mark.parametrize("extract", ["auto", "last_number"])
@pytest.mark.parametrize("reference", ["3^{16}", "5"])
def test_numeric_match_survives_a_reply_that_repeats_digits(reference, extract):
    ones, nines = "1" * 5000, "9" * 4999
    replies = [
        f"{ones}^2",
        f"2^{ones}",
        f"({nines})^{{2}}",
        f"{{{nines}}}^{{2}}",
        f"-{ones}**{ones}",
        "1," + "111," * 1500 + "111^2",
        "9" * 4200 + "^{5}",
        "2^" * 5000,
        ones,
    ]
    spec = {"type": "numeric_match", "extract": extract}
    # The good reply of the same batch keeps its point.
    assert _score(spec, [*replies, reference], [reference] * (len(replies) + 1)) == [0] * len(
        replies
    ) + [1]
    padded = "2^{" + "0" * 4400 + "4}"
    assert _score(spec, [padded, "16"], ["2^4"] * 2) == [0, 1]


def test_numeric_match_tolerance_applies_to_the_value_of_a_power():
    spec = {"type": "numeric_match"}
    assert _score(spec, ["8.1", "8"], ["2^3"] * 2) == [0, 1]
    assert _score({**spec, "tolerance": 0.2}, ["8.1", "3"], ["2^3"] * 2) == [1, 0]


@pytest.mark.parametrize(
    "answer, equal, wrong",
    [
        (r"2^{\frac{1}{6}}", r"\sqrt[6]{2}", "1/6"),
        (r"2^{\frac16}", "2^(1/6)", "3^(1/6)"),
        (r"4^{2/3}", r"2^{4/3}", "2/3"),
        (r"3^{\frac{3}{2}}", r"3\sqrt{3}", "3/2"),
        (r"2^{\frac{11}{2}} \cdot 5^{\frac{11}{2}}", r"10^5 \sqrt{10}", "11/2"),
        (r"\left(\frac{1}{4}\right)^{3/7}", r"2^{-\frac{6}{7}}", "3/7"),
        (r"\left(\frac{1}{3}\right)^{10}", r"\frac{1}{59049}", "10"),
        (r"\left(\frac{1}{3}\right)^{30}", "1/205891132094649", "0"),
        ("(3/4)^2", "9/16", "2"),
        ("1.5^2", "2.25", "2"),
        (r"1 - \left(\frac{4}{5}\right)^6", "0.737856", "6"),
        (r"4 \times 3^4", "324", "4"),
        (r"\frac{126}{6^4}", r"\frac{7}{72}", "4"),
        (r"\frac{4}{2018^2 + 1}", r"\frac{4}{4072325}", "0"),
        (r"\frac{60 \cdot 10^{15} - 6}{17}", "3529411764705882", "17"),
        (r"2^{99 \cdot 99}", "2^{9801}", "99"),
        (r"\frac{\pi}{6} \left( 5^{3/2} - 1 \right)", r"\frac{\pi (5\sqrt{5} - 1)}{6}", "1"),
    ],
)
def test_numeric_match_grades_the_value_of_an_expression_with_a_power(answer, equal, wrong):
    spec = {"type": "numeric_match"}
    replies = [_chat(rf"\boxed{{{value}}}") for value in (answer, equal, wrong)]
    assert _score(spec, replies, [rf"\({answer}\)"] * 3) == [1, 1, 0]
    assert _score(spec, [_chat(rf"\boxed{{{answer}}}")], [equal]) == [1]


@pytest.mark.parametrize(
    "answer, reply",
    [
        (r"2^{1/6}", r"The value is \(2^{1/6}\) units."),
        (r"45^\circ", "45"),
        (r"x^2 + 1", r"x^{2} + 1"),
        (r"\frac{10^{999} - 1}{3}", "333...333 with 999 digits of 3"),
        ("5 cm^2", "5"),
        (r"3 \cdot 10^{-3}", "0.003"),
        ("(1/3)^{99999}", "(1/3)^{99999}"),
        ("2^{1/0}", "2^{1/0} "),
    ],
)
def test_numeric_match_still_accepts_answers_with_other_powers(answer, reply):
    expected = 0 if "1/0" in answer else 1
    assert _score({"type": "numeric_match"}, [_chat(reply)], [answer]) == [expected]


@pytest.mark.parametrize(
    "reply",
    [
        "(9^{9999})^{9999}",
        "2^{65535}" + r" \cdot 2^{65535}" * 20,
        "2^{" * 200 + "2" + "}" * 200,
        "(" * 2000 + "2" + ")" * 2000 + "^{1/2}",
        "2^{99999999/3}",
        "9" * 5000 + "^{1/2}",
        "+".join(f"{n}^-9300" for n in range(101, 125)),
        "/".join(["7^9000"] * 30),
    ],
)
def test_numeric_match_gives_up_on_endless_powers(reply):
    started = time.perf_counter()
    assert (
        _score({"type": "numeric_match"}, [_chat(rf"\boxed{{{reply}}}")] * 20, ["7"] * 20)
        == [0] * 20
    )
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize(
    "reply, last_number",
    [
        ("9^{9^9}", "9"),
        ("9^9^9", "9"),
        ("(-8)^{1/3}", "1/3"),
        ("(1/0)^2", "2"),
        (r"10^{300.5} \cdot 10^{300.5}", "300.5"),
        (r"\frac{1}{10^{300.5} \cdot 10^{300.5}}", "0"),
    ],
)
def test_numeric_match_power_without_a_value_gets_no_points_and_does_not_raise(reply, last_number):
    spec = {"type": "numeric_match"}
    answers = [last_number, "2^{2000}", "2^{-2000}", "2^{2000} + 1", "3^7", r"\sqrt{2}"]
    replies = [_chat(rf"\boxed{{{reply}}}")] * len(answers)
    assert _score(spec, replies, answers) == [0] * len(answers)
    assert _score(spec, replies[:1], [reply]) == [1]


@pytest.mark.parametrize(
    "reply, answer",
    [
        ("**0.5** (1/2)", "0.5"),
        ("**0.5**(1/2)", "0.5"),
        ("**Answer:** **5** (5.0)", "5"),
        ("**2^{1/6}**.", r"\sqrt[6]{2}"),
        ("**0.25^{1/2}** (0.25^{1/2})", "1/2"),
        ("**4**(1/2)**", "2"),
        ("**3**0.5** (3**0.5)", "1/2"),
        ("2^3^2", "512"),
        (r"4^\frac12", "2"),
        ("2^3/4", "2"),
        ("1000(1.05)^3", "1157.625"),
    ],
)
def test_numeric_match_reads_bold_answers_and_other_notations_of_a_power(reply, answer):
    assert _score({"type": "numeric_match"}, [_chat(reply)], [answer]) == [1]


def test_numeric_match_grades_the_value_of_a_root_or_pi():
    spec = {"type": "numeric_match"}
    gold = [r"\(\sqrt{2}\)", r"\(\frac{\pi}{2}\)", r"2\pi", r"\frac{3\sqrt{2}}{2}", r"\pi"]
    correct = ["1.41421356", "1.57079633", "6.28318531", "2.12132034", "3.14159265"]
    assert _score(spec, correct, gold) == [1] * len(gold)
    assert _score(spec, ["2", "2", "2", "2", "0"], gold) == [0] * len(gold)
    assert _score(spec, [_chat(r"<answer>√2</answer>"), r"\boxed{\pi/2}"], correct[:2]) == [1, 1]
    assert _score(
        spec,
        [r"\frac{1}{\pi}", r"−2\sqrt{9}", r"\sqrt{-4}", r"\frac{\pi}{0}"],
        ["0.31830989", "-6", "-4", "0"],
    ) == [1, 1, 0, 0]
    assert _score(spec, [r"Try \sqrt{8}. Final answer: 7", "spin 4", "2 + 3"], ["7", "4", "3"]) == [
        1,
        1,
        1,
    ]
    assert _score(spec, [r"2\sqrt{5} \text{ cm}", "0"], [r"2\sqrt{5}", r"\sqrt{0}"]) == [1, 1]
    assert _score(spec, ["spin 2", "half pi is about 1.57079633"], gold[:2]) == [0, 1]
    assert _score(spec, [r"Try \sqrt{8}. Final answer: 2", "pi"], [gold[0], correct[-1]]) == [0, 1]
    closing = [
        "\\[\n\\sqrt{2}\n\\]",
        "It is $\\frac{\\pi}{2}$.",
        "Answer: $2\\pi$.\n\nHope this helps!",
    ]
    assert _score(spec, closing, gold[:3]) == [1, 1, 1]
    assert _score({**spec, "tolerance": 0}, ["1.414214"], [gold[0]]) == [0]
    assert _score(spec, ["√-1"], ["-1"]) == [0]
    assert _score({"type": "exact_match"}, ["2"], [r"\sqrt{4}"]) == [0]


def test_numeric_match_grades_every_term_of_a_root_or_pi_answer():
    replies = [r"\boxed{4 + 2\sqrt{2}}", "6.828427125", "4", r"3\sqrt{2} + 4", "The total is 4"]
    for gold in (r"\(2\sqrt{2} + 4\)", r"2\left(\sqrt{2} + 2\right)", "4 + 2√2"):
        for spec in (
            {"type": "numeric_match"},
            {"type": "numeric_match", "extract": "last_number"},
        ):
            assert _score(spec, [_chat(x) for x in replies], [gold] * 5) == [1, 1, 0, 0, 0]
    assert _score({"type": "exact_match"}, [replies[0]], [r"2\sqrt{2} + 4"]) == [0]


@pytest.mark.parametrize(
    "answer, reply, score",
    [
        ("√2 − 1", "<answer>−1+sqrt(2)</answer>", 1),
        (r"\frac{\pi-2}{8}", r"\frac{\pi}{8} - \frac{1}{4}", 1),
        (r"\frac{1+\sqrt{5}}{2}", "(1+√5)/2", 1),
        (r"\frac{1+\sqrt{5}}{2}", "2", 0),
        (r"\frac{\pi}{2\sqrt{3}}", r"\dfrac{\pi \sqrt{3}}{6}", 1),
        (r"\frac{289}{16} \pi", r"\frac{289\pi}{16}", 1),
        (r"\sqrt{\frac{5}{2}}", r"\frac{\sqrt{10}}{2}", 1),
        (r"\sqrt{2+\sqrt{3}}", r"\frac{\sqrt{6}+\sqrt{2}}{2}", 1),
        (r"\frac{\pi^2}{6}", "1.6449340668", 1),
        (r"\frac{\pi^2}{6}", "6", 0),
        (r"4(\sqrt{13} + 1)^2", r"56 + 8\sqrt{13}", 1),
        (r"120\pi^{-5}", r"\frac{120}{\pi^5}", 1),
        (r"\sqrt[3]{54}", r"3\sqrt[3]{2}", 1),
        (r"\sqrt[3]{-8}", "-2", 1),
        ("9π^2 cm^2", "88.8264396", 1),
        (r"\binom{16}{10}", "8008", 1),
        (r"\binom{16}{10}", "10", 0),
        (r"\binom{2016}{2}", "2031120", 1),
        (r"\binom{149}{49}", r"\dbinom{149}{100}", 1),
        (r"2^{5} \cdot \binom{4}{2} + 1", "193", 1),
        ("2.5", "√4+1/2", 1),
        ("1.5", "√4+1/2", 0),
        ("0", "√4-2", 1),
        ("1", r"\sqrt{-2}+1", 0),
        ("0", r"\frac{1+\pi}{0}", 0),
        ("0", "0π^999999", 0),
        ("0", r"\sqrt[0]{2} - 1", 0),
        (r"\binom{99999999}{4999999}", "4999999", 1),
        (r"\binom{9000}{4500}", r"\binom{9000}{4500}", 1),
        (r"\binom{n}{2}", "2", 1),
        (r"3\sqrt{2}", "By the binomial theorem it is 4.2426406871", 1),
        (r"3\sqrt{2}", "word " * 60 + "binomial 4.2426406871", 1),
        (r"3\sqrt{2}", r"With \binom{4}{2} pairs it is 4.2426406871", 1),
        ("1", "1/2(√5+1)", 1),
        ("3.46", "2√3 (3.46)", 1),
        ("7", r"Try $2+\sqrt{3}$. Final answer: 7", 1),
        ("1", "(" * 200 + "√2 + 1", 1),
        ("3", "2+3", 1),
    ],
)
def test_numeric_match_reads_a_whole_root_or_pi_expression(answer, reply, score):
    assert _score({"type": "numeric_match"}, [_chat(reply)], [answer]) == [score]


@pytest.mark.parametrize(
    "answer, equal, wrong",
    [
        (r"\( e^{-2} \)", r"\boxed{\frac{1}{e^2}}", "-2"),
        (r"\frac{1}{e}", "0.367879441", "1"),
        (r"\frac{11e}{24}", "1.245879171", "24"),
        ("e", "2.718281828", "2.718"),
        (r"\sqrt{e}", "e^{1/2}", "0.5"),
        (r"\frac{1}{\sqrt{e^{\pi}}}", r"e^{-\pi/2}", "2"),
        (r"\left(\frac{1}{e}\right)^{\frac{1}{e}}", r"e^{-\frac{1}{e}}", "1"),
        ("e^100", "e^{100}", "100"),
        ("e-1", "1.718281828", "-1"),
        ("e^2", "7.389056", "2"),
    ],
)
def test_numeric_match_reads_eulers_number(answer, equal, wrong):
    spec = {"type": "numeric_match"}
    assert _score(spec, [_chat(equal), _chat(wrong)], [answer] * 2) == [1, 0]
    assert _score(spec, [answer], [equal]) == [1]


@pytest.mark.parametrize(
    "answer, equal, wrong",
    [
        (r"\(\ln 2\)", "0.69314718", "2"),
        (r"\frac{\pi}{8} \ln 2", r"\boxed{\dfrac{\pi \ln 2}{8}}", "2"),
        (r"2\ln\frac{3}{2}", r"ln(2.25)", "2"),
        (r"\frac{12}{\text{ln } 2}", r"\frac{12}{\ln 2}", "2"),
        (r"\ln\sqrt{2}", r"\frac{\ln 2}{2}", "2"),
        (r"\ln{1}", "0", "1"),
        (r"\ln(e^{-2})", "-2", "2"),
        (r"e^{\ln 3}", "3", "1"),
    ],
)
def test_numeric_match_reads_natural_logarithms(answer, equal, wrong):
    spec = {"type": "numeric_match"}
    assert _score(spec, [_chat(equal), _chat(wrong)], [answer] * 2) == [1, 0]
    assert _score(spec, [answer], [equal]) == [1]


def test_numeric_match_ln_domain_and_scope():
    spec = {"type": "numeric_match"}
    assert _score(spec, [r"\ln(0)", "ln(-1)", r"\ln 2\pi"], ["0", "-1", "2.17758609"]) == [0, 0, 0]
    assert _score(spec, [r"\ln 2", "kiln 2"], [r"\log 2", "2"]) == [1, 1]
    assert _score(spec, ["ln(" * 10 + "2" + ")" * 10], ["2"]) == [0]
    assert _score(spec, ["Try log 2.\nAnswer: 0.69314718"], [r"\ln 2"]) == [1]


@pytest.mark.parametrize(
    "reply",
    ["**ln 2**", "**Answer: ln 2**", "The integral equals ln 2.", "ln 2 square units"]
    + ["`ln(2)`", "Ln 2", "ln|2|", "the natural logarithm of 2"],
)
def test_numeric_match_ln_in_words_keeps_its_points(reply):
    spec = {"type": "numeric_match"}
    assert _score(spec, [_chat(reply)], [r"\ln 2"]) == [1]
    assert _score(spec, [_chat(r"\ln 2")], [reply]) == [1]


def test_numeric_match_reads_bold_answers_by_value():
    spec = {"type": "numeric_match"}
    replies = ["**2 pi**", r"**\ln 5**", r"**\frac{\ln 4}{2}**"]
    assert _score(spec, replies, [r"2\pi", r"\ln 2", r"\ln 2"]) == [1, 0, 1]


def test_eulers_number_does_not_replace_scientific_notation_or_prose():
    spec = {"type": "numeric_match"}
    assert (
        _score(spec, ["2e-3", "2e+3", "2e3", "The value is 2."], ["0.002", "2000", "2000", "2"])
        == [1] * 4
    )
    assert (
        _score(spec, ["e^99999", "e^{1/0}", "e^{-9999}", "e^-9999"], ["99999", "0", "0", "0"])
        == [0] * 4
    )
    assert _score({"type": "exact_match"}, ["2.718281828"], ["e"]) == [0]


@pytest.mark.parametrize("answer", ["5", r"\sqrt{5}", "100(e - 1)", r"\frac{1}{e}", "m^2"])
@pytest.mark.parametrize(
    "ending",
    [
        "",
        "\nPortanto, e isso é tudo.",
        " e isso conclui.",
        " (i.e. done)",
        "\nHence option e is wrong.",
    ],
)
def test_the_word_e_after_an_answer_costs_no_reward(answer, ending):
    assert _score({"type": "numeric_match"}, [f"The answer is {answer}.{ending}"], [answer]) == [1]


@pytest.mark.parametrize(
    "reply",
    [
        "e^{99999}",
        "(-e)^{99999}",
        r"\left(\frac{1}{e}\right)^{99999}",
        "(e^e)^{e^e}",
        "e^{-1/0}",
        r"e^{10^{300} \cdot 10^{300}}",
        "e^{" * 9 + "5" + "}" * 9,
        "e^{" * 200 + "5" + "}" * 200,
        "e^{" + "9" * 5000 + "}",
        "e^{" * 20000,
    ],
)
def test_huge_or_nested_exponents_of_e_give_no_reward(reply):
    answers = ["0", "1", "5", "9", "300", "99999", "e^{-2}"]
    assert _score({"type": "numeric_match"}, [reply] * len(answers), answers) == [0] * len(answers)


@pytest.mark.parametrize(
    "reply, answer",
    [
        ("As soluções são: 3 e -4", "-4"),
        (r"\boxed{3 e -3}", "-3"),
        ("Soluções: 1 e (-2)", "-2"),
        ("Le soluzioni sono: -√2 e √2", "√2"),
        ("Respostas: 3 e 4", "4"),
        ("La risposta è 42\ne questo è tutto", "42"),
        ("The answer is 12 (Appendix e)", "12"),
        ("12: see Appendix e", "12"),
    ],
)
def test_the_word_e_between_or_after_numbers_keeps_the_last_number(reply, answer):
    assert _score({"type": "numeric_match"}, [reply], [answer]) == [1]


@pytest.mark.parametrize(
    "reply, answer, score",
    [
        ("There are 2 steps.\nThe answer is e.", "e", 1),
        ("There are 2 steps.\n$$\\sqrt{e}$$", r"\sqrt{e}", 1),
        ("The answer is e.\nPortanto, e isso é tudo.", "e", 1),
        ("There are 2 steps.\nThe answer is e.", "2e", 0),
        ("The answer is e^{-2}.\nPortanto, e isso é tudo.", "e^{-2}", 1),
        # A choice letter when the reference is a plain number.
        ("The value is 5.\nThe answer is e.", "5", 1),
    ],
)
def test_a_last_line_that_is_only_e_counts_after_lines_with_numbers(reply, answer, score):
    assert _score({"type": "numeric_match"}, [reply], [answer]) == [score]


def test_small_powers_of_e_are_not_all_equal():
    spec = {"type": "numeric_match"}
    replies = [r"\frac{1}{e^{20}}", "2.061153622e-9", "0", "e^{-50}", "-20"]
    assert _score(spec, replies, ["e^{-20}"] * 5) == [1, 1, 0, 0, 0]
    assert _score(spec, ["e^{-50}", "e^{-20}"], ["0.000000002061153622"] * 2) == [0, 1]
    # The word "e" does not make the tolerance relative.
    endings = ["", " e pronto.", "\nPortanto, e isso é tudo."]
    replies = [f"The answer is 0.00000050001{end}" for end in endings]
    assert _score(spec, replies, ["0.0000005"] * 3) == [1] * 3


@pytest.mark.parametrize(
    "reply, sign",
    [
        (r"\boxed{\infty}", 1),
        (r"$\boxed{+\infty}$.", 1),
        ("**Final Answer:** $+\\infty$", 1),
        ("The limit is infinity.", 1),
        (r"\lim_{n\to\infty} \sqrt[n]{n!} = \infty", 1),
        ("<think>2</think><answer>∞</answer>", 1),
        ("Step 2\nAnswer: ∞", 1),
        (r"\boxed{-\infty}", -1),
        ("minus infinity", -1),
        ("−∞", -1),
        ("There are infinitely many.", 0),
        ("The limit is not infinity.", 0),
        ("2 as n goes to infinity", 0),
        (r"\infty - \infty", 0),
        (r"(2, \infty)", 0),
        (r"<think>\boxed{\infty}", 0),
        (r"\ln 0", 0),
        ("1/0", 0),
        ("inf", 0),
        ("1e99999", 0),
    ],
)
def test_numeric_match_compares_an_infinite_answer_by_its_sign(reply, sign):
    spec = {"type": "numeric_match"}
    answers = [r"\(+\infty\)", "∞", r"$-\infty$"]
    assert _score(spec, [_chat(reply)] * 3, answers) == [sign == 1, sign == 1, sign == -1]


def test_numeric_match_keeps_finite_answers_next_to_an_infinity():
    spec = {"type": "numeric_match"}
    right = [r"As x tends to \infty, the answer is 2", "Answer: 2\n(as n goes to infinity)"]
    right += [r"\lim_{x\to\infty} f(x) = 2", "The answer is 2 when n = ∞"]
    assert _score(spec, right, ["2"] * 4) == [1] * 4
    assert _score(spec, ["Step 2\nAnswer: ∞", r"\ln 0"], ["2", "0"]) == [0, 0]
    assert _score(dict(spec, extract = "last_number"), ["Step 2\n∞"], ["2"]) == [1]


@pytest.mark.parametrize("mode", ["auto", "full"])
@pytest.mark.parametrize(
    "answer, reply",
    [
        (r"2, \infty", "Answers:\n2\n$\\infty$"),
        (r"(2, \infty)", "The interval is\n(2, ∞)\nUpper limit: ∞"),
        (r"\{1, \infty\}", "1\n∞"),
        ("2\n\\infty", r"2, \infty"),
        ("2\n\\infty", r"\boxed{2}"),
    ],
)
def test_numeric_match_keeps_several_answers_with_an_infinity(mode, answer, reply):
    spec = {"type": "numeric_match", "extract": mode}
    assert _score(spec, [reply, "∞"], [answer] * 2) == [1, 0]


def test_numeric_match_reads_an_expected_infinity_in_display_math():
    assert _score({"type": "numeric_match"}, ["∞", "-∞"], ["\\[\n\\infty\n\\]"] * 2) == [1, 0]


def test_numeric_match_reads_scientific_notation_answers():
    cases = [
        (r"3.086 \times 10^{13}", "3.086e13", "13"),
        (r"1.83 \times 10^{-37}", "1.83e-37", "-37"),
        (r"4.5 \times 10^{23}", "4.5e23", "23"),
        (r"3.00 \times 10^{4}", "30000", "4"),
        (r"4.8\times10^{8}", "480000000", "8"),
        (r"8\times10^{22}", "8e22", "22"),
        (r"1.01\times10^{3}", "1010", "3"),
        (r"8\times10^{5}", "800000", "5"),
        (r"6\times10^{29}", "6e29", "29"),
        (r"2.4\times10^{6}", "2400000", "6"),
        (r"9.46\times10^{4}", "94600", "4"),
        (r"11\times10^{-8}", "1.1e-7", "-8"),
    ]
    latex, correct, exponents = zip(*cases)
    spec = {"type": "numeric_match", "tolerance": 0}
    assert _score(spec, correct, latex) == [1] * len(cases)
    assert _score(spec, exponents, latex) == [0] * len(cases)
    assert _score({**spec, "extract": "last_number"}, latex, correct) == [1] * len(cases)


@pytest.mark.parametrize(
    "notation, equivalent, exponent",
    [
        (".5e2", "50", "2"),
        ("-.5e-2", "-0.005", "-2"),
        ("+.125E+3", "125", "3"),
        ("−.25E−2", "-0.0025", "-2"),
    ],
)
def test_numeric_match_leading_decimal_exponents(notation, equivalent, exponent):
    spec = {"type": "numeric_match", "tolerance": 0}
    assert _score(spec, [equivalent, exponent], [notation, notation]) == [1, 0]
    assert _score({**spec, "extract": "last_number"}, [notation], [equivalent]) == [1]


def test_numeric_match_leading_decimal_exponents_keep_last_number_and_float_limits():
    spec = {"type": "numeric_match", "tolerance": 0, "extract": "last_number"}
    assert _score(spec, ["Earlier .5e2, final answer 7", ".5e400"], ["7", "400"]) == [1, 0]


def test_numeric_match_scientific_notation_keeps_last_number_and_float_limits():
    spec = {"type": "numeric_match", "tolerance": 0}
    completions = [
        "Answer: −0.5 × 10^3,",
        r"\boxed{.45 \times 10^{+4}}",
        r"Earlier 2 \times 10^3, final answer 7",
        "1.83e-37",
        r"\boxed{2\times10^{2017}}",
    ]
    assert _score(spec, completions, ["-500", "4500", "7", "1.83e-37", "2017"]) == [
        1,
        1,
        1,
        1,
        0,
    ]
    assert _grpo_module().parse_number(r"2\times10^{2017}") is None


@pytest.mark.parametrize(
    "notation, equivalent, exponent",
    [
        (r"1,200 \times 10^3", "1200000", "3"),
        ("−1,200.5 × 10^-2", "-12.005", "-2"),
        (r"1/2 \times 10^3", "500", "3"),
        (r"-1 / 2 \times 10^{+3}", "-500", "3"),
        (r"\boxed{-\dfrac{1}{2} \times 10^{3}}", "-500", "3"),
        (r"\frac{1}{3} \times 10^{2}", "33.333333333333336", "2"),
        (r"1,000/2 \times 10^3", "500000", "3"),
        (r"1/100 \times 10^{310}", "1e308", "310"),
    ],
)
def test_numeric_match_scientific_notation_grouped_and_fractional_mantissas(
    notation, equivalent, exponent
):
    spec = {"type": "numeric_match", "tolerance": 0}
    assert _score(spec, [equivalent, exponent], [notation, notation]) == [1, 0]
    assert _score({**spec, "extract": "last_number"}, [notation], [equivalent]) == [1]


def test_numeric_match_scientific_notation_fraction_limits():
    parse_number = _grpo_module().parse_number
    assert parse_number(r"1/0 \times 10^3") is None
    assert parse_number(r"\frac{0}{0} \times 10^3") is None
    assert parse_number("4 - 3 1/0 ×10^3") is None
    assert parse_number(r"4 - 3 \frac{1}{0} \times10^3") is None
    assert parse_number(r"1/2 \times 10^{1000000000}") is None
    assert parse_number(r"1/2 \times 10^{-1000000000}") == 0.0
    assert parse_number(r"0/2 \times 10^{1000000000}") == 0.0
    assert parse_number(r"1/2 \times 10^3, then 7") == 7.0
    assert parse_number(r"1,,200 \times 10^3") != 1200000.0


@pytest.mark.parametrize(
    "notation",
    [
        r"\boxed{3 \cdot 10^{6}}",
        "3 · 10^6",
        "3 * 10^6",
        "3x10^6",
        r"$3\,\times\,10^{6}$ m",
        "* 3 × 10^6",
        r"\text{is }3 \times 10^6",
        "30 × 10^5",
        "3e6",
        "3,000,000",
    ],
)
def test_numeric_match_scientific_notation_spellings_agree(notation):
    spec = {"type": "numeric_match", "tolerance": 0}
    answers = [r"3 \times 10^{6}", r"3\cdot10^{6}", "3000000", "6"]
    assert _score(spec, [notation] * 4, answers) == [1, 1, 1, 0]
    assert _score(spec, answers, [notation] * 4) == [1, 1, 1, 0]


@pytest.mark.parametrize(
    "text, value",
    [
        ("10^{6}", 1e6),
        ("The answer is **10^6**.", 1e6),
        ("-10^{6}", -1e6),
        ("10^{-3}", 0.001),
        (r"1 \times 10^{0}", 1.0),
        ("-$5 \\times 10^3$", -5000.0),
        (r"3 \times 10^2, then 5 \times 10^3", 5000.0),
        (r"5 \times 10^3 or 10^2", 100.0),
        # Inside an expression or not a power of ten: the last number is read.
        (r"\sqrt{2} \times 10^3", 3.0),
        (r"2 \times 3 \times 10^3", 3.0),
        ("5 - 10^3", 3.0),
        (r"\frac{1}{10^{10}}", 10.0),
        (r"\frac{10^3}{\pi}", 3.0),
        (r"\frac{1}{-2 \times 10^3}", 3.0),
        (r"\sqrt{-10^3}", 3.0),
        ("2 × -10^3", 3.0),
        (r"\dfrac{2 \times 10^3}{x}", 3.0),
        ("2^{10^6}", 6.0),
        (r"\log_{10}(10^3)", 3.0),
        (r"\log_{10} 10^3", 3.0),
        (r"\lg\left(10^3\right)", 3.0),
        (r"\sqrt{10^6}", 6.0),
        (r"\sqrt[3]{10^6}", 6.0),
        (r"\sqrt[3]{10}^{6}", 6.0),
        (r"\frac{1}{10}^{3}", 3.0),
        (r"\sqrt{2}{\times}10^{3}", 3.0),
        (r"2\pi\,10^{3}", 3.0),
        (r"10^{6} -10^{3}", 3.0),
        ("(a + b) - 10^3", 3.0),
        ("5 - 10**3", 3.0),
        ("2**10**3", 3.0),
        ("2 ** 10**3", 3.0),
        (r"10^{ 6 } - 10^{ 3 }", 3.0),
        ("**10** 3", 3.0),
        ("10 **3**", 3.0),
        ("f(x) -10^3", 3.0),
        (r"\sqrt{\left(10^6\right)}", 6.0),
        ("1/(10^3)", 3.0),
        ("110^2", 2.0),
        ("2^{10}", 10.0),
        (r"3 \times 10^{2.5}", 2.5),
        (r"3 \times 10^{6} - 2", 2.0),
        ("2 × 3 = 6", 6.0),
        (r"3 \times 10", 10.0),
    ],
)
def test_parse_number_reads_powers_of_ten(text, value):
    assert _grpo_module().parse_number(text) == value


@pytest.mark.parametrize(
    "completion, answer",
    [
        (r"$v\approx3\times10^{8}$", r"3 \times 10^{8}"),
        (r"\boxed{\approx-3\times10^{8}}", r"-3 \times 10^{8}"),
        (r"\boxed{\sim10^{6}}", "10^{6}"),
        (r"\boxed{\,3\times10^{8}}", r"3 \times 10^{8}"),
        (r"$v=\,3\times10^{8}$", r"3 \times 10^{8}"),
        ("The answer is (C) -3 × 10^8", r"-3 \times 10^{8}"),
        (r"\boxed{\text{(C)} -3\times10^{8}}", r"-3 \times 10^{8}"),
        (r"\boxed{\text{about }-3\times10^{8}}", r"-3 \times 10^{8}"),
        ("Speed (m/s)\n- 3 × 10^8", r"3 \times 10^{8}"),
        ("Speed v1\n* 10^8", "10^{8}"),
        (r"\boxed{3\times{10}^{8}}", r"3 \times 10^{8}"),
        (r"\boxed{3{\times}10^{8}}", r"3 \times 10^{8}"),
        ("The answer is 3 * 10**8.", r"3 \times 10^{8}"),
        ("The answer is 3 * 10 ** 8.", r"3 \times 10^{8}"),
        ("**10**8**", "10^{8}"),
        ("**Question 2**\n\n3 × 10^8", r"3 \times 10^{8}"),
        ("Speed (m/s) **3 × 10^8**", r"3 \times 10^{8}"),
        (r"$E\propto3\times10^{8}$", r"3 \times 10^{8}"),
        ("(f) -3 × 10^8", r"-3 \times 10^{8}"),
    ],
)
def test_numeric_match_reads_powers_of_ten_next_to_latex_and_labels(completion, answer):
    spec = {"type": "numeric_match", "tolerance": 0}
    assert _score(spec, [completion, "8"], [answer, answer]) == [1, 0]


def test_numeric_match_tells_tiny_scientific_answers_apart():
    spec = {"type": "numeric_match"}
    answer = r"1.6 \times 10^{-19}"
    completions = [answer, "1.6e-19", r"9 \times 10^{-31}", "0"]
    assert _score(spec, completions, [answer] * 4) == [1, 1, 0, 0]
    assert _score(spec, [r"9 \times 10^{-31}"], ["1.6e-19"]) == [0]
    assert _score(spec, ["0", "1.6e-19"], ["1.6 × 10^{−19}"] * 2) == [0, 1]
    # Non-power answers stay absolute, whatever powers the working used.
    assert _score(spec, ["We used 10^3. Final answer: 0.0000015"], ["0.000001"]) == [1]
    assert _score(spec, ["0.0010000005", r"1 \times 10^{-3}"], ["0.001", "0.001"]) == [1, 1]
    wide = {"type": "numeric_match", "tolerance": 5e6}
    assert _score(wide, ["7000000", "9000000"], [r"3 \times 10^{6}"] * 2) == [1, 0]
    assert _score({**wide, "tolerance": 5}, ["4", "4 × 10^0"], ["0.5", "0.5"]) == [1, 1]


@pytest.mark.parametrize("mode", ["auto", "last_number"])
@pytest.mark.parametrize(
    "answer, value, exponent",
    [
        (r"15\mbox{ cm}^2", "15", "2"),
        (r"864 \mbox{ inches}^2", "864", "2"),
        (r"\boxed{36 \text{ cm}^2}", "36", "2"),
        (r"36\,\mathrm{m}^{3}", "36", "3"),
        (r"36\,\mathrm{m^{2}}", "36", "2"),
        (r"36 \text{ sq. units}^{ 2 }", "36", "2"),
        (r"9.8 \text{ m/s}^2", "9.8", "2"),
        (r"9.8 \frac{\text{m}}{\text{s}^2}", "9.8", "2"),
        (r"$36$ cm$^2$", "36", "2"),
        (r"36 \text{ cm}$^2$", "36", "2"),
        ("The area is 36 cm^2.", "36", "2"),
        ("36cm^2", "36", "2"),
        ("36 m**3", "36", "3"),
        ("36 $m^2$", "36", "2"),
        (r"36 \(m^2\)", "36", "2"),
        (r"36 \[m^{2}\]", "36", "2"),
        ("9.8 m/s^2", "9.8", "2"),
        ("7.9 g/cm^3", "7.9", "3"),
        ("5 kg·m^2", "5", "2"),
        ("250 cm^-1", "250", "-1"),
        ("-1/2 ft^2", "-0.5", "2"),
        (r"\frac{3}{4} \text{ in}^2", "0.75", "2"),
        (r"\frac1{2,\!000} cm^2", "0.0005", "2"),
        (r"3 \times 10^{4} \text{ m}^2", "30000", "2"),
        ("1,200 square units, or 1,200 units^2", "1200", "2"),
    ],
)
def test_numeric_match_ignores_the_exponent_of_a_unit(mode, answer, value, exponent):
    spec = {"type": "numeric_match"}
    assert _score({**spec, "extract": mode}, [answer, answer], [value, exponent]) == [1, 0]
    assert _score(spec, [value, exponent, answer], [answer] * 3) == [1, 0, 1]


def test_numeric_match_ignores_unit_exponents_next_to_pi_and_tiny_numbers():
    spec = {"type": "numeric_match"}
    area = r"\boxed{9\pi \text{ cm}^2}"
    assert _score(spec, [r"9\pi", r"16\pi \text{ cm}^2"], [area, area]) == [1, 0]
    assert _score(spec, ["9", "28.27433388"], [area, area]) == [0, 1]
    assert _score(spec, ["9", "28.27433388"], [r"$9\pi$ cm$^2$"] * 2) == [0, 1]
    assert _score(spec, ["9", "28.27433388"], [r"9\pi $\mathrm{cm}^{2}$"] * 2) == [0, 1]
    assert _score(spec, [r"1\pi \text{ cm}^2", "3.14159265"], [r"\pi \text{ cm}^2"] * 2) == [1, 1]
    assert _score(spec, [r"\sqrt{9} cm^2"], ["3"]) == [1]
    for root in (r"\sqrt{9\mathrm{cm}^2}", "sqrt(9 cm^2)"):
        assert _score(spec, [root, root], ["3", "9"]) == [1, 0]
    for density in (r"\pi/cm^2", r"\frac{\pi}{\text{cm}^2}"):
        assert _score(spec, [density, "3.14159265", "2"], [density] * 3) == [1, 1, 0]
    assert _score(spec, [r"\pi/2 cm^2", r"\pi/"], ["1.57079633", "3.14159265"]) == [1, 0]
    tiny = r"1.6 \times 10^{-19} \text{ m}^2"
    assert _score(spec, ["1.6e-19", "0"], [tiny, tiny]) == [1, 0]
    assert _score(spec, ["1.6e-19", "0"], ["1.6e-19 m^2"] * 2) == [1, 0]
    exact = {"type": "exact_match", "extract": "last_number"}
    assert _score(exact, ["The area is 36 cm^2"], ["36"]) == [1]


@pytest.mark.parametrize("mode", ["auto", "last_number"])
def test_numeric_match_keeps_symbolic_values_across_tex_unit_spacing(mode):
    spec = {"type": "numeric_match", "extract": mode}
    for unit in (
        "cm^2/s",
        "m^2/s^2",
        "g/cm^3",
        r"\frac{\mathrm{m}}{\mathrm{s}^2}",
        r"\frac{\mathrm{m}}{\mathrm{s^2}}",
    ):
        rate = r"\pi " + unit
        assert _score(spec, [rate, "3.14159265", "2", "3"], [rate] * 4) == [1, 1, 0, 0]
    for value, expected in ((r"\pi", "3.14159265"), (r"\sqrt{9}", "3")):
        area = "\n".join([r"\[", value, r"\mathrm{cm}^{2}", r"\]"])
        assert _score(spec, [area, expected, "9", "2"], [area] * 4) == [1, 1, 0, 0]
    for unit in (r"\mbox{ cm$^2$}", r"\text{ m\(^2\)}", r"\mathrm{cm}$^{2}$"):
        assert _score(spec, ["9", "28.27433388"], [r"9\pi" + unit] * 2) == [0, 1]
    for gap in (r"\;", r"\:", r"\ ", "~", r"\quad ", r"\,"):
        area = r"\pi" + gap + r"\mathrm{cm}^{2}"
        assert _score(spec, ["9", "28.27433388", area], ["9" + area] * 2 + [area]) == [0, 1, 1]
        values = [prefix + gap + "m^2" for prefix in (r"\sqrt{9}", "pi", "9pi")]
        assert _score(spec, values, ["3", "3.14159265", "28.27433388"]) == [1, 1, 1]


@pytest.mark.parametrize("mode", ["auto", "last_number"])
def test_numeric_match_distinguishes_secant_from_seconds(mode):
    spec = {"type": "numeric_match", "extract": mode}
    for expr in (
        "3 sec^2(x)",
        r"3 $\mathrm{sec}^{2}$(x)",
        r"3 \(sec^2\) x",
        "3 sec^2 x",
        r"3 \mathrm{sec}^{2}\ x",
        r"3 sec^2 \theta",
        "3 sec^2~x",
        "3 sec^2 -x",
    ):
        assert _score(spec, ["3", expr], [expr, expr]) == [0, 1]
    units = ["3 sec^2", r"3 \mathrm{sec}^2", "3 seconds^2", r"$3 \mathrm{sec^2}$."]
    assert _score(spec, units, ["3"] * len(units)) == [1] * len(units)


@pytest.mark.parametrize(
    "text, value",
    [
        ("x^2", 2),
        ("3x^2", 2),
        ("3 $x^2$", 2),
        ("3 + $m^2$", 2),
        ("3m^2", 2),
        ("3*m^2", 2),
        ("3 / m^2", 2),
        ("3 + s^2", 2),
        ("3·s^2", 2),
        ("m^2", 2),
        (r"\text{cm}^2", 2),
        ("2^{10}", 10),
        ("5 + 3^2", 2),
        (r"3\mathrm{e}^2", 2),
        (r"3\mathrm{sin}^2", 2),
        ("cm^2: 36", 36),
        ("36 cm^2 or 0.0036 m^2", 0.0036),
        (r"2 \times 10^3", 2000),
        ("36 cm^12", 12),
    ],
)
def test_parse_number_keeps_exponents_that_do_not_belong_to_a_unit(text, value):
    assert _grpo_module().parse_number(text) == value


def test_parse_number_reads_long_unit_text_quickly():
    parse_number = _grpo_module().parse_number
    start = time.perf_counter()
    for text in (r"\text{" + "a " * 50_000, r"\text{ab" * 20_000, "7 cm" + " " * 100_000):
        parse_number(text + "^")
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize("mode", ["auto", "last_number"])
def test_numeric_match_tiny_e_notation_uses_the_same_tolerance_as_powers_of_ten(mode):
    spec = {"type": "numeric_match", "extract": mode}
    completions = [_chat("1.6e-19"), "0", "9e-31", "-1.6e-19", "1.600001e-19"]
    for answer in ("1.6e-19", "1.6E−19", r"1.6 \times 10^{-19}"):
        assert _score(spec, completions, [answer] * 5) == [1, 0, 0, 0, 1]
    assert _score(spec, ["9e-31"], ["0.0000001"]) == [0]
    for tiny in (".5e-19", "5.E−20"):
        assert _score(spec, ["5e-20", "0", "-19"], [tiny] * 3) == [1, 0, 0]
    assert _score(spec, ["Used 1e-9. Final: 0.0000015"], ["0.000001"]) == [1]
    assert _score({**spec, "tolerance": 0.01}, ["0"], ["1.6e-19"]) == [1]


def test_numeric_match_preserves_math_minus():
    for mode in ("auto", "last_number"):
        spec = {"type": "numeric_match", "extract": mode}
        assert _score(
            spec,
            [_chat("−3"), "3", "-3", "−3", "1e−3", "−1/2", r"\frac{1}{−2}", "−.5"],
            ["-3", "−3", "−3", "3", "0.001", "-0.5", "-0.5", "0.5"],
        ) == [1, 0, 1, 0, 1, 1, 1, 0]
    assert _score({"type": "exact_match"}, ["−3"], ["-3"]) == [0]


def test_numeric_match_compares_whole_fractions():
    spec = {"type": "numeric_match"}
    answers = ["1/2", "1/2", "1/2", "1/2", "2", "0", "0", "1/2", "0.5", "-0.5", "1/2"]
    completions = [
        "3/2",
        "2",
        "0.5",
        "2 / 4",
        "1/2",
        "1/0",
        "0/0",
        _chat(r"<think>work</think><answer>\frac{2}{4}</answer>"),
        r"\boxed{\dfrac{1}{2}}",
        r"$-\tfrac{1}{2}$",
        "#### 5/10.",
    ]
    assert _score(spec, completions, answers) == [0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1]
    assert _score(spec, [r"\frac{1}{0}", "2/4", "-1/2"], ["0", r"\boxed{\frac{1}{2}}", "1/-2"]) == [
        0,
        1,
        1,
    ]
    assert _score(
        {**spec, "extract": "last_number"}, ["3/2", "1 / 2", "total 1 then 2"], ["2", ".5", "2"]
    ) == [0, 1, 1]
    assert _score({**spec, "tolerance": 0.001}, ["1/3", "1/3"], ["0.333", "0.33"]) == [1, 0]
    # A fraction ending a sentence is still one number; an earlier one is not the answer.
    assert _score(
        spec,
        [
            "So the answer is 3/2",
            r"<answer>x = \frac{1}{2}</answer>",
            "On 12/25 she had 3 apples",
            "1/2.5",
            "1,000/4",
            "Use 1/2 cup.",
        ],
        ["2", "0.5", "3", "2.5", "250", "0.5"],
    ) == [0, 1, 1, 1, 1, 1]
    assert _score({**spec, "extract": "last_line"}, ["work\nAnswer: 3/4"], ["0.75"]) == [1]


@pytest.mark.parametrize("mode", ["auto", "last_number"])
def test_numeric_match_keeps_fractions_before_a_comma(mode):
    spec = {"type": "numeric_match", "extract": mode}
    half = _chat("The probability is 1/2, or one half.")
    assert _score(
        spec,
        [half, half, "1/0, undefined", "0.5", "1/2,500"],
        ["0.5", "2", "0", "1/2, exactly", "0.5"],
    ) == [1, 0, 0, 1, 0]


@pytest.mark.parametrize("mode", ["auto", "last_number"])
@pytest.mark.parametrize(
    "fraction, value, denominator",
    [
        ("1,000/2", "500", "2"),
        ("1/2,500, roughly", "0.0004", "2500"),
        ("-3,000 / 1,000,", "-3", "1000"),
        (r"-\frac{1,500}{3}", "-500", "3"),
        (r"$\frac{1}{1,000}$", "0.001", "1000"),
    ],
)
def test_numeric_match_reads_thousands_separators_in_fractions(mode, fraction, value, denominator):
    spec = {"type": "numeric_match", "extract": mode}
    completions = [fraction, fraction, value, denominator]
    assert _score(spec, completions, [value, denominator, fraction, fraction]) == [1, 0, 1, 0]


@pytest.mark.parametrize("mode", ["auto", "last_number"])
@pytest.mark.parametrize(
    "fraction, value, misread",
    [
        (r"\frac12", "0.5", "12"),
        (r"$\dfrac59$", "5/9", "59"),
        (r"-\tfrac 34", "-0.75", "34"),
        (r"\frac3 4.", "0.75", "4"),
        (r"\frac{3}4", "0.75", "4"),
        (r"\frac{−13}4", "-3.25", "4"),
        (r"\frac3{20}", "0.15", "20"),
        (r"\frac1{2,\!000}", "0.0005", "2000"),
        (r"\boxed{\frac12}", r"\boxed{\frac{1}{2}}", "12"),
        (r"\frac12 \times 10^{3}", "500", "1000"),
    ],
)
def test_numeric_match_reads_latex_fractions_without_braces(mode, fraction, value, misread):
    spec = {"type": "numeric_match", "extract": mode}
    completions = [fraction, _chat(fraction), value, misread]
    assert _score(spec, completions, [value, misread, fraction, fraction]) == [1, 0, 1, 0]


def test_numeric_match_leaves_unclear_latex_fraction_shorthand_alone():
    from core.training.grpo import parse_number

    assert parse_number(r"\frac10") is None
    # TeX takes one digit per argument: these are not 1/23 or 1/2.5.
    assert parse_number(r"\frac123") == 123
    assert parse_number(r"\frac12.5") == 12.5
    assert parse_number(r"\frac{x}2") == 2


def test_numeric_match_rejects_malformed_thousands_separators_in_fractions():
    parse_number = _grpo_module().parse_number
    assert [parse_number(t) for t in ("12,34/2", "1/2,50", "1/2,5000")] == [2, 250, 25000]


@pytest.mark.parametrize("mode", ["auto", "last_number"])
@pytest.mark.parametrize(
    "mixed, value, fraction",
    [
        ("3 1/2", "3.5", "0.5"),
        ("The total is 3 1/2.", "7/2", "1/2"),
        (r"$3\frac{1}{2}$", "3.5", "0.5"),
        (r"\boxed{1\,\dfrac{4}{5}}", "1.8", "0.8"),
        ("-2 1/4", "-2.25", "0.25"),
        ("4\n-3 1/2", "-3.5", "0.5"),
        ("[3 1/2]", "3.5", "0.5"),
        (r"−2\tfrac{1}{4}", "-2.25", "0.25"),
        ("1,000 1/2", "1000.5", "0.5"),
        (r"x \approx3\frac{1}{2}", "3.5", "0.5"),
        (r"x \ge-3\frac{1}{2}", "-3.5", "0.5"),
        (r"3\,1/2", "3.5", "0.5"),
        ("-$2 1/2", "-2.5", "0.5"),
        (r"3\frac{1}{2} \times 10^3", "3500", "500"),
        (r"-3\frac12 \times 10^3", "-3500", "3"),
        ("-2 1/2 × 10^-2", "-0.025", "0.005"),
    ],
)
def test_numeric_match_reads_mixed_numbers(mode, mixed, value, fraction):
    spec = {"type": "numeric_match", "extract": mode}
    completions = [mixed, _chat(mixed), value, fraction]
    assert _score(spec, completions, [value, fraction, mixed, mixed]) == [1, 0, 1, 0]


@pytest.mark.parametrize("mode", ["auto", "last_number"])
def test_numeric_match_does_not_reward_a_mixed_radicand(mode):
    spec = {"type": "numeric_match", "extract": mode}
    replies = [
        "√(3 1/2)",
        r"\sqrt{3 1/2}",
        "∛(3 1/2)",
        "∜(3 1/2)",
        r"\sqrt [3]{3 1/2}",
        r"\sqrt[ 3 ]{3 1/2}",
        "√(3 1/2 ×10^3)",
    ]
    assert _score(spec, replies, ["3.5"] * 6 + ["3500"]) == [0] * 7


@pytest.mark.parametrize(
    "text, value",
    [
        ("3 -1/2", -0.5),
        ("4 -3 1/2", 0.5),
        (r"4 +3\frac{1}{2}", 0.5),
        ("4 −3 1/2 ×10^3", 500),
        ("4 - [3 1/2]", 0.5),
        ("-(3 1/2)", 0.5),
        (r"−\left[3 1/2 \times10^3\right]", 500),
        (r"4 - \left[3\frac{1}{2} \times10^3\right]", 3),
        (r"4 - \left[3 1/2 \times10^3\right]", 500),
        ("[4] +3 1/2", 0.5),
        ("|4| -3 1/2", 0.5),
        (r"\lvert4\rvert -3 1/2", 0.5),
        (r"\lbrack4\rbrack -3 1/2", 0.5),
        ("4 - [1 ×10^3]", 1000),
        ("-$3 -1/2", -0.5),
        ("-$3 5/2", 2.5),
        ("-$3 5/2 ×10^3", 2500),
        (r"3-\frac{1}{2} \times10^3", 3),
        ("3 -1/2 ×10^3", 3),
        ("2 / 3 1/2 ×10^3", 500),
        (r"3-\frac{1}{2}", -0.5),
        (r"3 + \frac{1}{2}", 0.5),
        ("3 5/2", 2.5),
        ("3 0/2", 0.0),
        ("3, 1/2", 0.5),
        ("Step 3: 1/2", 0.5),
        ("Step 3\n1/2", 0.5),
        ("Step 3\r1/2", 0.5),
        ("1e-3 1/2", 0.5),
        ("3 1/+2", 0.5),
        ("1 / 3 1/2", 0.5),
        ("2 ^ 3 1/2", 0.5),
        ("x_3 1/2", 0.5),
        ("2/3 1/2", 0.5),
        ("2^3 1/2", 0.5),
        ("0.3 1/2", 0.5),
    ],
)
def test_numeric_match_keeps_fractions_that_only_follow_a_number(text, value):
    from core.training.grpo import parse_number
    assert parse_number(text) == value


def test_numeric_match_reads_gsm8k_answers_and_tolerates_formatting():
    completions = [
        _chat("<think>2+2</think><answer>1,234</answer>"),
        _chat("So the total is $72."),
        _chat("about 3.1416"),
        _chat("no number here"),
        _chat("#### 5"),
    ]
    answers = ["Work... #### 1234", "72", "3.14159", "9", "6"]
    assert _score({"type": "numeric_match"}, completions, answers) == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert _score({"type": "numeric_match", "tolerance": 0.001}, completions, answers)[2] == 1.0


def test_numeric_match_reads_a_minus_sign_before_a_currency_sign_or_as_u2212():
    spec = {"type": "numeric_match"}
    completions = ["The balance is -$5.", "-$1,250.50", "\u22125", "-\u20ac3", "$3-$5", "-$5"]
    answers = ["-5", "-1250.5", "-5", "-3", "5", "5"]
    assert _score(spec, completions, answers) == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]


@pytest.mark.parametrize("mode", ["auto", "last_number"])
def test_numeric_match_keeps_the_currency_sign_on_fractions(mode):
    spec = {"type": "numeric_match", "extract": mode}
    for amount in ("-$1,000/2,", "−€1000 / 2", r"-$\frac{1,000}{2}"):
        assert _score(
            spec, [_chat(amount), amount, "-500", "500"], ["-500", "500", amount, amount]
        ) == [1, 0, 1, 0]
    assert _score(
        spec,
        ["- $1/2", "$3-$1/2", "$3 -$1/2", "$-1/2", "-$1/0"],
        ["0.5", "0.5", "0.5", "-0.5", "0"],
    ) == [1, 1, 1, 1, 0]


def test_numeric_match_keeps_a_spaced_minus_before_a_currency_sign_positive():
    spec = {"type": "numeric_match"}
    completions = ["Answer:\n- $5", "$8 - $5", "$3 -$5", "10 -$5", "-$5", "\u2212$5"]
    answers = ["5", "5", "5", "5", "5", "5"]
    assert _score(spec, completions, answers) == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]


def test_numeric_match_keeps_the_minus_before_an_escaped_dollar():
    spec = {"type": "numeric_match"}
    completions = [r"\boxed{-\$5}", r"so it fell by $-\$1,250.50$", r"-\$1/2", "\u2212\\$5"]
    assert _score(spec, completions, ["-5", "-1250.5", "-0.5", "-5"]) == [1.0, 1.0, 1.0, 1.0]
    assert _score(spec, ["-5", "5"], [r"-\$5", r"-\$5"]) == [1.0, 0.0]
    assert _score(spec, ["Answer:\n- \\$5", r"$\$8-\$5$", r"\$5"], ["5", "5", "5"]) == [
        1.0,
        1.0,
        1.0,
    ]


def test_numeric_match_reads_latex_digit_group_commas():
    answers = [
        r"$5! \times 5! = \boxed{14,\!400}$",
        r"$\boxed{10{,}000}$",
        r"\boxed{\$16,\!386.16}",
        r"\boxed{1,\!000,\!000}",
        r"\boxed{\dfrac{2469}{20,\!000}}",
        r"\boxed{\frac{12}{5,\!525}}",
        r"\boxed{14,\!400}",
        r"\boxed{1,\!000,\!000}",
    ]
    completions = [
        "14400",
        "10,000",
        "$16,386.16",
        r"\boxed{1{,}000{,}000}",
        "0.12345",
        "12/5525",
        "400",
        "#### 0",
    ]
    assert _score({"type": "numeric_match"}, completions, answers) == [1, 1, 1, 1, 1, 1, 0, 0]
    spec = {"type": "numeric_match", "extract": "last_number"}
    assert _score(spec, [r"So there are $14,\!400$ ways."], ["14400"]) == [1]
    for tiny in (r"1{,}000 \times 10^{-10}", r"1,\!000 \times 10^{-10}"):
        assert _score(spec, ["1e-7", "0"], [tiny, tiny]) == [1, 0]
        assert _score(spec, [tiny], ["0.0000002"]) == [0]
    # A {,} that does not follow a digit is not a digit-group comma.
    assert _score({"type": "numeric_match"}, [r"$(x{,}1/2)$"], ["0.5"]) == [1]


@pytest.mark.parametrize("mode", ["auto", "last_number"])
def test_numeric_match_reads_spaced_digit_groups(mode):
    spec = {"type": "numeric_match", "extract": mode}
    boxed = r"\boxed{12\,345}"
    completions = [boxed, boxed, r"-1\,234\,567", "12\u202f345.67", "12\u00a0345", "12\u2009345"]
    answers = ["12345", "345", "-1234567", "12345.67", "12345", "12345"]
    assert _score(spec, completions, answers) == [1, 0, 1, 1, 1, 1]
    fractions = [r"2\,100/200", "-2\u202f100/200", r"1\,000/4", r"1/2\,000"]
    assert _score(spec, fractions, ["2.5", "-2.5", "250", "0.0005"]) == [1] * 4
    mixed = [r"1,234\,100/200", r"\approx2\,100/200", r"2\,100,000/200,000"]
    assert _score(spec, mixed, ["1234.5", "2.5", "2.5"]) == [1] * 3
    shorthand = [r"\frac12\,345", r"\frac{1}2\,345", r"\frac1{2\,000}"]
    assert _score(spec, shorthand, ["345", "345", "0.0005"]) == [1] * 3
    grouped = [r"\boxed{1\,234}_5", r"(1\,234)_5"]
    assert _score(spec, grouped, ["1234_5", "1234_6"]) == [1, 0]
    assert _score(spec, [r"2\,100/2\,000", r"12\,345/67\,890"], ["1.05", "12345/67890"]) == [1, 1]
    signed = [r"2\,100/+200\,000", r"2\,100/-200\,000", r"2\,100/+200"]
    assert _score(spec, signed, ["0.0105", "-0.0105", "10.5"]) == [1] * 3
    separate = [r"10^2\,345", r"1_2\,345", r"\sqrt2\,345", r"\sqrt[3]2\,345"]
    separate += [r"\frac{1\,000}2\,345", r"\sqrt[ 3 ]2\,345", r"\sqrt[n]2\,345"]
    separate += [r"x_1 = 10^−2\,345", r"\frac{\sqrt{2}}3\,345"]
    assert _score(spec, separate, ["345"] * len(separate)) == [1] * len(separate)


def test_numeric_match_keeps_separate_numbers_apart():
    completions = ["12 345", r"1\,23\,456", "1\u200923\u2009456", "6 + 6 = 12\n345 + x"]
    answers = ["345", "456", "456", "345"]
    assert _score({"type": "numeric_match"}, completions, answers) == [1, 1, 1, 1]


def test_numeric_match_handles_oversized_mixed_numbers():
    mixed = "9" * 4301 + r"\,100/200"
    replies = [mixed, mixed + "; final: 7"]
    assert _score({"type": "numeric_match"}, replies, ["7", "7"]) == [0, 1]


def test_numeric_match_requires_three_digits_after_a_latex_group_comma():
    completions = [
        r"(1{,}2)",
        r"1,\!23",
        r"1{,}2345",
        r"\frac{1{,}000}{4}",
        r"\frac{1}{2,\!000}",
    ]
    answers = ["12", "123", "12345", "250", "0.0005"]
    assert _score({"type": "numeric_match"}, completions, answers) == [0, 0, 0, 1, 1]


def test_numeric_match_reads_latex_digit_group_commas_in_plain_fractions():
    completions = [r"1,\!000/4", "1/20{,}000", "1,000/3", r"1,\!000/3, roughly", "4"]
    answers = [
        "250",
        r"\frac{1}{20,\!000}",
        r"\boxed{\frac{1,000}{3}}",
        r"\frac{1000}{3}",
        r"1,\!000/4",
    ]
    assert _score({"type": "numeric_match"}, completions, answers) == [1, 1, 1, 1, 0]


@pytest.mark.parametrize("mode", ["auto", "last_number"])
def test_numeric_match_does_not_grade_a_base_n_answer_by_its_base(mode):
    spec = {"type": "numeric_match", "extract": mode}
    answers = ["4210_{5}", "204_5", "4343_6", "52_8", "40_9", "2516_8"]
    boxed = [rf"\boxed{{{answer}}}" for answer in answers]
    assert _score(spec, boxed, answers) == [1] * 6
    wrong = ["4211_{5}", "304_5", "1_6", "8", "41_9", "1234_8"]
    assert _score(spec, wrong, answers) == [0] * 6
    assert _score(spec, ["2516_7", "2516_{ 7 }", "3_7 = 2516", "3_7 = 2516_8"], ["2516_8"] * 4) == [
        0,
        0,
        1,
        1,
    ]
    # The question names the base, so leaving the subscript out is still right.
    assert (
        _score(spec, ["4210", "204_{5}", "= 2516_{ 8 }$."], ["4210_{5}", "204_5", "2516_8"])
        == [1] * 3
    )
    assert _score(spec, ["-101_2", "1,101_2", "10.1_2"], ["-101", "1101", "10.1"]) == [1] * 3
    replies = ["(2516)_8", r"\left(2516\right)_{8}", "(1)_10", ".1_2", "0.1_2"]
    refs = ["2516_8", "2516_8", "10_2", "0.1_2", ".1_2"]
    assert _score(spec, replies, refs) == [1, 1, 0, 1, 1]


@pytest.mark.parametrize("mode", ["auto", "last_number", "boxed"])
def test_numeric_match_keeps_the_base_outside_a_box(mode):
    spec = {"type": "numeric_match", "extract": mode}
    replies = [r"\boxed{2516 _{8}}", r"\boxed{2516} _ 8", r"\boxed{2516}_{7}", r"\boxed{2516_7}"]
    assert _score(spec, replies, ["2516_8"] * 3 + [r"\boxed{2516}_8"]) == [1, 1, 0, 0]


def test_numeric_match_keeps_subscripts_that_are_not_a_base():
    completions = ["x_1 = 7", r"\log_2 8 = 3", "a_{10}", "x1_2", "7 = x_2"]
    assert _score({"type": "numeric_match"}, completions, ["7", "3", "10", "2", "2"]) == [1] * 5


def test_auto_answer_ignores_reasoning():
    draft = r"<think>Try \boxed{5}.</think>"
    completions = [
        _chat(draft + " Final answer: 4"),
        _chat(r"Try \boxed{4}.</think> Final answer: 5"),
        draft,
        "  <think>Maybe 5",
        r"first attempt </think> wait <think>\boxed{5}",
        "<think><answer>4</answer></think> #### 5",
        r"<think>4</think><answer>5</answer>",
        "5",
    ]
    assert _score({"type": "numeric_match"}, completions, ["5"] * 8) == [0, 1, 0, 0, 0, 1, 1, 1]
    assert _score({"type": "exact_match"}, ["<think>no</think> Yes"], ["yes"]) == [1]
    assert _score({"type": "numeric_match"}, ["4"], [draft + " 4"]) == [1]
    extract = _grpo_module().extract_answer
    assert extract(draft, "boxed") == "5"
    assert extract(draft, "full") == draft


def test_exact_match_normalizes_case_space_and_markers():
    completions = ["<answer> Paris </answer>", "\\boxed{x^2}", "paris", "PARIS"]
    answers = ["paris", "x^2", "Paris.", "Paris"]
    assert _score({"type": "exact_match"}, completions, answers) == [1.0, 1.0, 1.0, 1.0]
    strict = _score({"type": "exact_match", "case_sensitive": True}, completions, answers)
    assert strict == [0.0, 1.0, 0.0, 0.0]
    assert _score({"type": "exact_match", "extract": "full"}, ["<answer>a</answer>"], ["a"]) == [
        0.0
    ]


def test_answer_rewards_score_zero_without_an_answer():
    assert _score({"type": "exact_match"}, ["a"], None) == [0.0]
    assert _score({"type": "numeric_match"}, ["1"], [None]) == [0.0]


def test_regex_match_search_and_full_match():
    spec = {"type": "regex_match", "pattern": r"<answer>\d+</answer>"}
    assert _score(spec, ["x <answer>12</answer> y", "<answer>a</answer>"]) == [1.0, 0.0]
    full = {**spec, "full_match": True}
    assert _score(full, ["x <answer>12</answer>", " <answer>12</answer>\n"]) == [0.0, 1.0]


def test_a_pathological_pattern_gives_up_instead_of_hanging():
    grpo = _grpo_module()
    if not grpo._HAS_TIMEOUT:
        pytest.skip("the regex module is not installed")
    start = time.monotonic()
    scores = _score({"type": "regex_match", "pattern": r"^(a+)+$"}, ["a" * 40 + "!"])
    assert scores == [0.0]
    assert time.monotonic() - start < 10


def test_length_penalty():
    spec = {"type": "length_penalty", "target_chars": 10}
    assert _score(spec, ["x" * 5, "x" * 10, "x" * 15, "x" * 100]) == [0.0, 0.0, -0.5, -1.0]


def test_xml_format_duplicate_tags_do_not_earn_full_credit():
    spec = {"type": "xml_format"}
    think = "<think>a</think>"
    answer = "<answer>b</answer>"
    assert _score(
        spec,
        [
            _chat(think + answer + answer),
            think + think + answer,
            "a</think>" + answer + "</answer>",
            "<think>" + think + answer,
            "prefix" + think + answer,
            "a < b</think>" + answer,
        ],
    ) == [0.25, 0.25, 0.25, 0.375, 0.5, 1.0]
    assert _score({**spec, "answer_tag": None}, [think + think, "a</think>"]) == [0.0, 1.0]
    custom = {**spec, "think_tag": "work", "answer_tag": "final"}
    assert _score(
        custom, ["<work>a</work><final>b</final>", "a</work><final>b</final></final>"]
    ) == [1.0, 0.25]


def test_xml_format_strict_opened_and_partial():
    spec = {"type": "xml_format"}
    scores = _score(
        spec,
        [
            "<think>a</think>\n<answer>b</answer>",
            "reasoning already opened in the prompt</think><answer>b</answer>",
            "<think>a</think> no answer",
            "plain",
        ],
    )
    assert scores[:2] == [1.0, 1.0]
    assert 0.0 < scores[2] < 1.0
    assert scores[3] == 0.0
    think_only = {"type": "xml_format", "answer_tag": None}
    assert _score(think_only, ["<think>a</think> final"]) == [0.5]
    assert _score(think_only, ["<think>a</think>"]) == [1.0]


def test_reward_names_are_unique_and_weights_kept():
    grpo = _grpo_module()
    funcs, weights = grpo.build_reward_functions(
        [
            {"type": "exact_match", "weight": 1},
            {"type": "exact_match", "weight": -0.5},
            {"type": "xml_format"},
        ]
    )
    assert [f.__name__ for f in funcs] == ["exact_match", "exact_match_2", "xml_format"]
    assert weights == [1.0, -0.5, 1.0]


@pytest.mark.parametrize(
    "rewards, message",
    [
        ([], "at least one reward"),
        ([{"type": "regex_match"}], "needs a pattern"),
        ([{"type": "regex_match", "pattern": "("}], "Invalid regex_match pattern"),
        ([{"type": "exact_match", "weight": 0}], "weight 0"),
        ([{"type": "eval"}], "Unknown GRPO reward type"),
    ],
)
def test_validate_rewards(rewards, message):
    grpo = _grpo_module()
    with pytest.raises(grpo.GRPOConfigError, match = message):
        grpo.validate_rewards(rewards)


# ---------------------------------------------------------------- prompt-only dataset


def _dataset(rows):
    datasets = pytest.importorskip("datasets")
    return datasets.Dataset.from_list(rows)


def test_grpo_uses_the_rule_answer_of_a_reward_spec_not_a_saved_completion():
    g = _grpo_module()
    prompt = [{"role": "user", "content": "Double 7"}]
    row = {"prompt": prompt, "reward_spec": {"method": "rule", "ground_truth": 14}}
    rows = _dataset([row])
    held = _dataset(
        [
            {"prompt": "Double 0", "reward_spec": {"method": "rule", "ground_truth": 0}},
            {"prompt": "Rate it", "reward_spec": {"method": "reward_model", "ground_truth": 1}},
        ]
    )
    host = _prepare_harness()
    result = host._prepare_grpo_dataset(rows, _grpo(), eval_dataset = held)
    assert result is not None, host.progress
    info, evaluation = result
    assert info["dataset"][0] == {"prompt": prompt, "answer": "14"}
    assert list(evaluation["answer"]) == ["0", ""]
    assert any("reward_spec" in p.get("warning", "") for p in host.progress)

    rows = rows.add_column("completion", ["#### 7"])
    mapped, _, col = g.build_prompt_dataset(rows, rewards = GSM8K_REWARDS)
    assert col == "reward_spec"
    assert _score({"type": "numeric_match"}, ["14", "7"], [mapped[0]["answer"]] * 2) == [1, 0]
    assert g.build_prompt_dataset(rows, answer_column = "completion")[0][0]["answer"] == "#### 7"
    assert g.build_prompt_dataset(rows, rewards = [{"type": "xml_format"}])[2] is None
    for name, label in (("answer", "1"), ("ground_truth", "2"), ("reward_model", {"answer": "3"})):
        labeled = rows.add_column(name, [label])
        assert g.build_prompt_dataset(labeled, rewards = GSM8K_REWARDS)[2] == name


@pytest.mark.parametrize(
    "spec",
    [
        {"method": "reward_model", "ground_truth": "14"},
        {"method": "rule", "ground_truth": ["7", "14"]},
        {"method": "rule", "ground_truth": '[{"input": "1", "output": "2"}]'},
        {"method": "rule", "text": "14"},
    ],
)
def test_grpo_does_not_grade_against_a_rollout_when_its_reward_spec_has_no_answer(spec):
    g = _grpo_module()
    rows = _dataset([{"prompt": "Double 7", "reward_spec": spec, "completion": "7"}])
    with pytest.raises(g.GRPOConfigError, match = "none was found"):
        g.build_prompt_dataset(rows, rewards = GSM8K_REWARDS)


def test_grpo_uses_a_prompt_completion_pair_as_the_reference():
    g = _grpo_module()
    prompt = [{"role": "user", "content": "Double 7"}]
    reply = [{"role": "assistant", "content": "#### 14"}]
    for question, answer in (("Double 7", "#### 14"), (prompt, reply)):
        rows = _dataset([{"prompt": question, "completion": answer}])
        host = _prepare_harness()
        result = host._prepare_grpo_dataset(rows, _grpo(), eval_dataset = rows)
        assert result is not None, host.progress
        info, held = result
        for data in (info["dataset"], held):
            assert data[0] == {"prompt": prompt, "answer": "#### 14"}
            assert _score({"type": "numeric_match"}, ["14", "7"], data["answer"][:] * 2) == [1, 0]
        assert g.build_prompt_dataset(rows, rewards = [{"type": "xml_format"}])[2] is None
        labeled = rows.add_column("answer", ["42"])
        assert g.build_prompt_dataset(labeled, rewards = GSM8K_REWARDS)[2] == "answer"
        explicit, _, _ = g.build_prompt_dataset(labeled, answer_column = "completion")
        assert explicit[0]["answer"] == "#### 14"

    numbers = _dataset([{"prompt": "Double 7", "completion": 14}])
    mapped, _, _ = g.build_prompt_dataset(numbers, rewards = GSM8K_REWARDS)
    assert mapped["answer"][:] == ["14"]

    turns = (reply, prompt, reply + prompt)
    rows = _dataset([{"prompt": prompt, "completion": turn} for turn in turns])
    mapped, _, _ = g.build_prompt_dataset(rows, rewards = GSM8K_REWARDS)
    assert mapped["answer"][:] == ["#### 14", "", ""]
    with pytest.raises(g.GRPOConfigError, match = "none was found"):
        graded = rows.add_column("reward_model", [{"style": "model"}] * 3)
        g.build_prompt_dataset(graded, rewards = GSM8K_REWARDS)


def test_openmath_expected_answer_is_the_reference():
    row = {"problem": "Double 7", "generated_solution": "7 + 7", "expected_answer": "14"}
    ds = _dataset([row])
    info, evaluation = _prepare_harness()._prepare_grpo_dataset(ds, _grpo(), eval_dataset = ds)
    assert info["dataset"][0] == evaluation[0]
    assert info["dataset"][0] == {
        "prompt": [{"role": "user", "content": "Double 7"}],
        "answer": "14",
    }
    grpo = _grpo_module()
    assert grpo.build_prompt_dataset(_dataset([{**row, "answer": "0"}]))[2] == "answer"
    chat = [{"role": "user", "content": "Double 7"}, {"role": "assistant", "content": "14"}]
    mapped, _, answer = grpo.build_prompt_dataset(
        _dataset([{"messages": chat, "expected_answer": "0"}])
    )
    assert (answer, mapped[0]["answer"]) == ("messages", "14")


def test_grpo_skips_null_text_in_chat_content_blocks():
    def content(text):
        return [{"type": "thinking", "text": None}, {"type": "text", "text": text}]

    messages = [
        {"role": "user", "content": content("Capital of France?")},
        {"role": "assistant", "content": content("Paris")},
    ]
    rows = _dataset([{"messages": messages}])
    spec = {"type": "exact_match"}
    mapped, _, _ = _grpo_module().build_prompt_dataset(rows, rewards = [spec])
    assert mapped[0]["prompt"] == [{"role": "user", "content": "Capital of France?"}]
    assert mapped[0]["answer"] == "Paris"
    assert _score(spec, ["Paris", "NoneParis"], [mapped[0]["answer"]] * 2) == [1, 0]


def test_question_answer_columns_become_chat_prompts():
    grpo = _grpo_module()
    ds = _dataset([{"question": "1+1?", "answer": "#### 2", "extra": 1}])
    mapped, prompt, answer = grpo.build_prompt_dataset(
        ds, system_prompt = "Think first.", rewards = GSM8K_REWARDS
    )
    assert (prompt, answer) == ("question", "answer")
    assert sorted(mapped.column_names) == ["answer", "prompt"]
    assert mapped[0]["prompt"] == [
        {"role": "system", "content": "Think first."},
        {"role": "user", "content": "1+1?"},
    ]
    assert mapped[0]["answer"] == "#### 2"


def test_grpo_uses_the_row_system_message():
    build = _grpo_module().build_prompt_dataset
    ds = _dataset(
        [
            {"system_instruction": "Double", "question": "7", "answer": 14},
            {"system_instruction": "Triple", "question": "7", "answer": 21},
        ]
    )
    mapped, _, _ = build(ds)
    assert [row["prompt"][0]["content"] for row in mapped] == ["Double", "Triple"]
    assert mapped[0]["prompt"][-1] == {"role": "user", "content": "7"}
    assert build(ds, system_prompt = "Fixed")[0][0]["prompt"][0]["content"] == "Fixed"
    assert build(ds, answer_column = "system_instruction")[0][0]["prompt"] == [
        {"role": "user", "content": "7"}
    ]


def test_explicit_columns_and_numeric_answers():
    grpo = _grpo_module()
    ds = _dataset([{"q": "2*3", "gold": 6}])
    mapped, _, _ = grpo.build_prompt_dataset(ds, "q", "gold", rewards = GSM8K_REWARDS)
    assert mapped[0]["prompt"] == [{"role": "user", "content": "2*3"}]
    assert mapped[0]["answer"] == "6"


def test_qa_answer_lists_and_dicts_compare_against_their_first_answer():
    grpo = _grpo_module()
    rewards = [{"type": "exact_match"}]
    nq = _dataset([{"question": "2+2?", "answer": ["4", "four"]}])
    trivia = _dataset(
        [
            {
                "question": "Who?",
                "answer": {"aliases": ["Dave", "David Seville"], "value": "David Seville"},
            }
        ]
    )
    squad = _dataset(
        [
            {
                "question": "Where?",
                "answers": {"text": ["Paris", "Paris, France"], "answer_start": [0, 0]},
            }
        ]
    )
    assert grpo.build_prompt_dataset(nq, rewards = rewards)[0][0]["answer"] == "4"
    blank_first = _dataset([{"question": "Capital?", "answer": ["", " ", "Berlin"]}])
    assert grpo.build_prompt_dataset(blank_first, rewards = rewards)[0][0]["answer"] == "Berlin"
    assert grpo.build_prompt_dataset(trivia, rewards = rewards)[0][0]["answer"] == "David Seville"
    mapped = grpo.build_prompt_dataset(squad, answer_column = "answers", rewards = rewards)[0]
    assert mapped[0]["answer"] == "Paris"
    exact_match = grpo.build_reward_functions(rewards)[0][0]
    assert exact_match(completions = ["Paris"], answer = [mapped[0]["answer"]]) == [1.0]


def test_messages_drop_the_final_assistant_turn_which_becomes_the_answer():
    grpo = _grpo_module()
    ds = _dataset(
        [
            {
                "messages": [
                    {"role": "user", "content": "Capital of France?"},
                    {"role": "assistant", "content": "Paris"},
                ]
            }
        ]
    )
    mapped, prompt, answer = grpo.build_prompt_dataset(ds, rewards = [{"type": "exact_match"}])
    assert prompt == "messages" and answer == "messages"
    assert mapped[0]["prompt"] == [{"role": "user", "content": "Capital of France?"}]
    assert mapped[0]["answer"] == "Paris"


def test_an_earlier_assistant_turn_is_history_not_the_answer():
    grpo = _grpo_module()
    ds = _dataset(
        [
            {
                "messages": [
                    {"role": "user", "content": "1+1?"},
                    {"role": "assistant", "content": "2"},
                    {"role": "user", "content": "3+3?"},
                ]
            }
        ]
    )
    with pytest.raises(grpo.GRPOConfigError, match = "answer column"):
        grpo.build_prompt_dataset(ds, rewards = [{"type": "numeric_match"}])
    mapped, _, answer = grpo.build_prompt_dataset(ds, rewards = [{"type": "xml_format"}])
    assert answer is None and "answer" not in mapped.column_names
    assert [m["content"] for m in mapped[0]["prompt"]] == ["1+1?", "2", "3+3?"]


def test_capitalized_roles_are_read_like_lowercase_ones():
    grpo = _grpo_module()
    ds = _dataset(
        [
            {
                "messages": [
                    {"role": "System", "content": "Be brief."},
                    {"role": "User", "content": "Capital of France?"},
                    {"role": "Assistant", "content": "Paris"},
                ]
            }
        ]
    )
    mapped, _, _ = grpo.build_prompt_dataset(
        ds, system_prompt = "Think first.", rewards = [{"type": "exact_match"}]
    )
    assert mapped[0]["prompt"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Capital of France?"},
    ]
    assert mapped[0]["answer"] == "Paris"


def test_missing_columns_fail_clearly():
    grpo = _grpo_module()
    ds = _dataset([{"text": "hello"}])
    with pytest.raises(grpo.GRPOConfigError, match = "prompt column"):
        grpo.build_prompt_dataset(ds, rewards = [{"type": "xml_format"}])
    ds = _dataset([{"prompt": "hello"}])
    with pytest.raises(grpo.GRPOConfigError, match = "answer column"):
        grpo.build_prompt_dataset(ds, rewards = [{"type": "exact_match"}])
    with pytest.raises(grpo.GRPOConfigError, match = "'nope' is not in the dataset"):
        grpo.build_prompt_dataset(ds, "nope", rewards = [{"type": "xml_format"}])
    # Format-only rewards need no answer column.
    mapped, _, answer = grpo.build_prompt_dataset(ds, rewards = [{"type": "xml_format"}])
    assert answer is None and mapped.column_names == ["prompt"]


# ---------------------------------------------------------------- trainer arguments and metrics


def test_config_kwargs_leave_core_defaults_unset():
    grpo = _grpo_module()
    kwargs = grpo.grpo_config_kwargs(_request().grpo.model_dump(), 1024)
    assert kwargs["num_generations"] == 4
    assert kwargs["max_completion_length"] == 256
    assert kwargs["max_prompt_length"] == 1024 - 256
    assert kwargs["use_vllm"] is False
    for key in ("beta", "loss_type", "vllm_importance_sampling_correction"):
        assert key not in kwargs
    explicit = grpo.grpo_config_kwargs(
        _grpo(
            beta = 0.04, loss_type = "bnpo", importance_sampling_correction = False, max_prompt_length = 100
        ),
        1024,
    )
    assert explicit["beta"] == 0.04 and explicit["loss_type"] == "bnpo"
    assert explicit["vllm_importance_sampling_correction"] is False
    assert explicit["max_prompt_length"] == 100


def test_total_steps_count_every_generation():
    grpo = _grpo_module()
    assert grpo.total_grpo_steps(100, 4, 2, 4, 1, 0) == 50
    assert grpo.total_grpo_steps(100, 4, 2, 4, 2, 0) == 100
    assert grpo.total_grpo_steps(100, 4, 2, 4, 1, 7) == 7


def test_total_steps_drop_the_partial_last_prompt_batch_like_trl():
    grpo = _grpo_module()
    assert grpo.total_grpo_steps(11, 4, 2, 4, 1, 0) == 5
    assert grpo.total_grpo_steps(11, 4, 2, 4, 2, 0) == 10
    assert grpo.total_grpo_steps(7473, 4, 2, 4, 1, 0) == 3736
    assert grpo.total_grpo_steps(1, 4, 2, 4, 1, 0) == 1


def test_rl_metrics_from_logs():
    grpo = _grpo_module()
    assert grpo.rl_metrics_from_logs({"loss": 1.0, "learning_rate": 1e-5}) is None
    assert grpo.rl_metrics_from_logs(None) is None
    metrics = grpo.rl_metrics_from_logs(
        {
            "loss": 0.01,
            "reward": 1.5,
            "reward_std": 0.4,
            "kl": float("nan"),
            "completions/mean_length": 120.0,
            "rewards/numeric_match/mean": 0.75,
            "rewards/numeric_match/std": 0.4,
            "rewards/xml_format/mean": 0.5,
        }
    )
    assert metrics == {
        "reward": 1.5,
        "reward_std": 0.4,
        "completion_length": 120.0,
        "rewards": {"numeric_match": 0.75, "xml_format": 0.5},
    }


# ---------------------------------------------------------------- route


def _load_route():
    spec = importlib.util.spec_from_file_location(
        "training_route_module_grpo", _BACKEND / "routes" / "training.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def _inline_to_thread(func, /, *args, **kwargs):
    return func(*args, **kwargs)


_real_find_spec = importlib.util.find_spec


def _start(
    request,
    *,
    device = "cuda",
    mlx = False,
    vllm = True,
):
    route = _load_route()
    captured: dict = {}

    class DummyBackend:
        current_job_id = None

        def is_training_active(self):
            return False

        def start_training(self, **kwargs):
            captured.update(kwargs)
            return True

    def find_spec(name, *args, **kwargs):
        if name == "vllm":
            return SimpleNamespace(name = "vllm") if vllm else None
        return _real_find_spec(name, *args, **kwargs)

    from utils.hardware import hardware as hw

    with (
        patch.object(route, "get_training_backend", return_value = DummyBackend()),
        patch.object(route.asyncio, "to_thread", new = _inline_to_thread),
        patch.object(route, "_remote_untrainable_model_format", return_value = None),
        patch.object(route, "load_model_defaults", return_value = {}),
        patch.object(route, "_validate_training_platform", return_value = None),
        patch.object(hw, "DEVICE", SimpleNamespace(value = device)),
        patch("core.training.training.should_use_mlx_training_backend", return_value = mlx),
        patch("importlib.util.find_spec", side_effect = find_spec),
        patch(
            "core.inference.get_inference_backend",
            return_value = SimpleNamespace(active_model_name = None),
        ),
        patch(
            "core.export.get_export_backend",
            return_value = SimpleNamespace(current_checkpoint = None),
        ),
    ):
        asyncio.run(route.start_training(request, current_subject = "test-user"))
    return captured


def _refusal(request, **kw):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as info:
        _start(request, **kw)
    assert info.value.status_code == 400
    return str(info.value.detail)


def test_route_forwards_grpo_to_the_worker_config():
    from core.training.training import _build_training_worker_config

    captured = _start(_request(load_in_4bit = False))
    assert captured["rl_method"] == "grpo"
    assert captured["training_type"] == "LoRA/QLoRA"
    assert captured["grpo"]["rewards"][0]["type"] == "numeric_match"
    assert captured["grpo"]["num_generations"] == 4
    config = _build_training_worker_config({**captured, "model_name": "unsloth/test"})
    assert config["rl_method"] == "grpo"
    assert config["grpo"] == captured["grpo"]
    assert config["packing"] is False


def test_supervised_runs_carry_no_rl_settings():
    from core.training.training import _build_training_worker_config

    captured = _start(_request(training_type = "LoRA/QLoRA"))
    assert captured["rl_method"] is None and captured["grpo"] is None
    config = _build_training_worker_config({**captured, "model_name": "unsloth/test"})
    assert config["rl_method"] is None and config["grpo"] is None


@pytest.mark.parametrize(
    "kwargs, start_kw, expected",
    [
        ({}, {"mlx": True}, "Apple Silicon"),
        ({}, {"device": "cpu"}, "needs a GPU"),
        ({"is_embedding": True}, {}, "embedding and decision"),
        ({"is_dataset_image": True}, {}, "text prompts only"),
        ({"early_stopping_patience": 3}, {}, "early_stopping_patience"),
        ({"offload_layers": 4}, {}, "offload_layers to 0"),
        ({"parallel_mode": "ddp"}, {}, "one training process"),
        (
            {"batch_size": 3, "gradient_accumulation_steps": 1},
            {},
            "multiple of grpo.num_generations",
        ),
        ({"max_seq_length": 256}, {}, "leaves no room for the prompt"),
        ({"grpo": _grpo(max_prompt_length = 2000)}, {}, "exceeds max_seq_length"),
        (
            {"grpo": {"rewards": [{"type": "regex_match", "pattern": "(unclosed"}]}},
            {},
            "Invalid regex_match",
        ),
        ({"grpo": {"rewards": [{"type": "regex_match"}]}}, {}, "needs a pattern"),
        ({"grpo": _grpo(use_vllm = True)}, {"vllm": False}, "not installed"),
        ({"grpo": _grpo(use_vllm = True), "use_dora": True}, {}, "DoRA, LoftQ and PiSSA"),
        (
            {"grpo": _grpo(use_vllm = True), "use_pissa": True, "load_in_4bit": False},
            {},
            "DoRA, LoftQ and PiSSA",
        ),
        ({"use_pissa": True, "load_in_4bit": True}, {}, "needs a 16-bit model"),
        ({"grpo": _grpo(vllm_gpu_memory_utilization = 0.5)}, {}, "only with use_vllm on"),
        ({"grpo": _grpo(importance_sampling_correction = False)}, {}, "only with use_vllm on"),
    ],
)
def test_route_refuses_unsupported_grpo_runs_with_a_400(kwargs, start_kw, expected):
    detail = _refusal(_request(**kwargs), **start_kw)
    assert expected in detail


def test_use_vllm_is_accepted_when_vllm_is_installed():
    captured = _start(_request(grpo = _grpo(use_vllm = True, vllm_gpu_memory_utilization = 0.4)))
    assert captured["grpo"]["use_vllm"] is True
    assert captured["grpo"]["vllm_gpu_memory_utilization"] == 0.4


def test_loraplus_and_pissa_reach_a_grpo_run():
    # LoRA+ rides on Unsloth's patched GRPOConfig; PiSSA trains with HF generate on a 16-bit base.
    captured = _start(_request(load_in_4bit = False, use_pissa = True, loraplus_lr_ratio = 16))
    assert captured["rl_method"] == "grpo"
    assert captured["use_pissa"] is True
    assert captured["loraplus_lr_ratio"] == 16


def test_grpo_resumes_with_its_stored_settings():
    route = _load_route()
    assert "rl_method" in route._RESUME_CHECKPOINT_STRUCTURE_FIELDS
    assert "grpo" in route._RESUME_CHECKPOINT_STRUCTURE_FIELDS


def test_openai_batcher_never_batches_grpo():
    from routes import openai_fine_tuning

    request = _request(local_datasets = ["/tmp/x.jsonl"], lora_dropout = 0)
    supervised = _request(
        training_type = "LoRA/QLoRA", local_datasets = ["/tmp/x.jsonl"], lora_dropout = 0
    )
    with patch("core.training.training.should_use_mlx_training_backend", return_value = False):
        assert openai_fine_tuning._batchable(request) is False
        # The supervised twin differs only in the objective (packing / learning rate follow it).
        assert supervised.rl_method is None


# ---------------------------------------------------------------- worker / trainer wiring


def _tree(path):
    return ast.parse(path.read_text(encoding = "utf-8"))


def _function(tree, name):
    return next(
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    )


def test_worker_sends_grpo_runs_to_the_grpo_trainer():
    source = ast.unparse(_function(_tree(_WORKER), "run_training_process"))
    assert "is_grpo = config.get('rl_method') == 'grpo'" in source
    calls = [
        node
        for node in ast.walk(_function(_tree(_WORKER), "run_training_process"))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "_train_worker"
    ]
    assert len(calls) == 1
    grpo_kw = next(k for k in calls[0].keywords if k.arg == "grpo")
    assert ast.unparse(grpo_kw.value) == "grpo_settings"
    assert "grpo=grpo_settings" in source.replace(" ", "")  # the dataset loader gets the mapping
    assert "_grpo_model_error(trainer)" in source
    assert "'fast_inference': True" in source


def test_train_worker_hands_grpo_runs_to_train_grpo():
    module = ast.Module(body = _trainer_methods("_train_worker"), type_ignores = [])
    namespace = {"Dataset": object}
    exec(compile(ast.fix_missing_locations(module), str(_TRAINER), "exec"), namespace)
    calls = []
    host = SimpleNamespace(_train_grpo = lambda dataset, **kw: calls.append((dataset, kw)) or "grpo")
    assert namespace["_train_worker"](host, "ds", grpo = {"rewards": []}, max_steps = 2) == "grpo"
    assert calls == [("ds", {"grpo": {"rewards": []}, "max_steps": 2})]


def test_grpo_model_error_refuses_non_text_models():
    namespace = {"Optional": object}
    body = [
        n
        for n in _tree(_WORKER).body
        if isinstance(n, ast.FunctionDef) and n.name == "_grpo_model_error"
    ]
    exec(compile(ast.Module(body = body, type_ignores = []), str(_WORKER), "exec"), namespace)
    check = namespace["_grpo_model_error"]
    assert check(SimpleNamespace(is_vlm = False, is_audio_vlm = False, _audio_type = None)) is None
    assert "images or audio" in check(SimpleNamespace(is_vlm = True))
    assert "audio" in check(SimpleNamespace(_audio_type = "snac"))
    assert "diffusion" in check(SimpleNamespace(diffusion_lm_profile = "llada"))


def test_worker_forwards_rl_metrics_in_progress_events():
    namespace = {
        "time": time,
        "TrainingProgress": object,
        "_process_memory_peaks": lambda: None,
        "Any": object,
        "Callable": object,
    }

    def _send_status(queue, message):
        queue.append({"type": "status", "message": message})

    namespace["_send_status"] = _send_status
    body = [
        n
        for n in _tree(_WORKER).body
        if isinstance(n, ast.FunctionDef) and n.name == "_create_trainer_progress_callback"
    ]
    exec(compile(ast.Module(body = body, type_ignores = []), str(_WORKER), "exec"), namespace)

    class Queue(list):
        put = list.append

    queue = Queue()
    on_progress = namespace["_create_trainer_progress_callback"](queue)
    from core.training.training import TrainingProgress

    progress = TrainingProgress(step = 3, total_steps = 10, loss = 0.0)
    progress.rl_metrics = {"reward": 1.25, "rewards": {"numeric_match": 0.5}}
    on_progress(progress)
    events = [e for e in queue if e["type"] == "progress"]
    assert events and events[-1]["rl_metrics"] == {
        "reward": 1.25,
        "rewards": {"numeric_match": 0.5},
    }
    # A new reward at the same loss is a new measurement, not a repeat.
    progress.rl_metrics = {"reward": 2.0}
    on_progress(progress)
    assert [e["rl_metrics"] for e in queue if e["type"] == "progress"][-1] == {"reward": 2.0}


def test_parent_keeps_an_rl_metric_history():
    from core.training.training import TrainingBackend

    backend = TrainingBackend()
    for step, reward in ((1, 0.5), (2, 1.0), (2, 1.0)):
        backend._handle_event(
            {
                "type": "progress",
                "step": step,
                "loss": 0.01,
                "total_steps": 5,
                "rl_metrics": {"reward": reward, "kl": 0.0},
            }
        )
    backend._handle_event({"type": "progress", "step": 3, "loss": 0.02, "total_steps": 5})
    assert backend.rl_metric_history == [
        {"step": 1, "reward": 0.5, "kl": 0.0},
        {"step": 2, "reward": 1.0, "kl": 0.0},
    ]
    assert backend._progress.rl_metrics == {"reward": 1.0, "kl": 0.0}


def _trainer_methods(*names):
    tree = _tree(_TRAINER)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "UnslothTrainer")
    return [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]


def test_progress_callback_reports_rl_metrics():
    source = "\n".join(ast.unparse(n) for n in _trainer_methods("_create_progress_callback"))
    assert "rl_metrics = merged_rl_metrics(logs)" in source
    assert "rl_metrics=rl_metrics" in source


class _WordTokenizer:
    """One token per whitespace-separated word of the rendered prompt."""

    chat_template = "{{ messages }}"

    def apply_chat_template(
        self,
        messages,
        tokenize = False,
        add_generation_prompt = False,
    ):
        return " ".join(m["content"] for m in messages) + (
            " <assistant>" if add_generation_prompt else ""
        )

    def __call__(
        self,
        text,
        add_special_tokens = True,
    ):
        return {"input_ids": text.split()}


def _grpo_trainer_harness(monkeypatch, tmp_path):
    """Runs UnslothTrainer._train_grpo with TRL and Unsloth replaced by recorders."""
    from utils.datasets.chat_templates import allow_null_thinking

    grpo = _grpo_module()
    datasets = pytest.importorskip("datasets")
    recorded: dict = {}

    class FakeConfig:
        def __init__(self, **kwargs):
            recorded["config"] = kwargs
            self.__dict__.update(kwargs)
            if (
                self.per_device_train_batch_size * self.gradient_accumulation_steps
            ) % self.num_generations:
                self.per_device_train_batch_size = self.num_generations

    class FakeTrainer:
        def __init__(self, **kwargs):
            recorded["trainer"] = kwargs
            self.args = kwargs["args"]
            self.callbacks = []

        def add_callback(self, callback):
            self.callbacks.append(callback)

        def train(self, resume_from_checkpoint = None):
            recorded["resume"] = resume_from_checkpoint
            funcs = recorded["trainer"]["reward_funcs"]
            recorded["scores"] = [
                f(
                    prompts = [None],
                    completions = [_chat("<think>a</think><answer>4</answer>")],
                    answer = ["#### 4"],
                )
                for f in funcs
            ]

    trl = ModuleType("trl")
    trl.GRPOConfig, trl.GRPOTrainer = FakeConfig, FakeTrainer
    muon = ModuleType("unsloth.optimizers.muon")
    muon.build_training_args = lambda cls, **kw: cls(**kw)
    monkeypatch.setitem(sys.modules, "trl", trl)
    monkeypatch.setitem(sys.modules, "unsloth.optimizers.muon", muon)

    finalized = []

    class Host:
        model_name = "unsloth/test"
        model = object()
        should_stop = False

        def __init__(self):
            self.tokenizer = _WordTokenizer()
            self.progress = []

        def _update_progress(self, **kw):
            self.progress.append(kw)

        def _record_warning(self, message):
            self.progress.append({"warning": message})

        def _create_progress_callback(self):
            return "progress-callback"

        def _apply_muon_ddp_optim_args(self, config_args):
            pass

        def _finalize_training(
            self,
            output_dir,
            label = "",
        ):
            finalized.append((output_dir, label))

    namespace = {
        "Dataset": object,
        "time": time,
        "logger": SimpleNamespace(info = lambda *a, **k: None, error = lambda *a, **k: None),
        "get_training_chat_template": lambda tok, name, fmt: tok,
        "allow_null_thinking": allow_null_thinking,
        "build_reward_functions": grpo.build_reward_functions,
        "grpo_config_kwargs": grpo.grpo_config_kwargs,
        "total_grpo_steps": grpo.total_grpo_steps,
        "drop_overlong_prompts": grpo.drop_overlong_prompts,
        "tool_call_rendering": __import__(
            "core.training.preference", fromlist = ["x"]
        ).tool_call_rendering,
        "evaluation_enabled": __import__(
            "core.training.eval_dataset", fromlist = ["x"]
        ).evaluation_enabled,
        "GRPOConfigError": grpo.GRPOConfigError,
        "is_bfloat16_supported": lambda: True,
        "_build_report_targets": lambda args: "none",
        "_hf_stdout_progress_disabled": lambda: True,
        "apply_save_strategy": apply_save_strategy,
        "math": math,
        "_optimizer_overrides": _optimizer_overrides,
        "_tensorboard_overrides": _tensorboard_overrides,
        "checked_resume_checkpoint": lambda path: path,
        "_drop_hf_stdout_callbacks": lambda trainer: None,
        "_parallel_launch": SimpleNamespace(is_main_rank = lambda: True),
        "os": __import__("os"),
    }
    helpers = [
        n
        for n in _tree(_TRAINER).body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("_set_wandb_env", "_warmup_args", "_base_training_args")
    ]
    methods = _trainer_methods(
        "_train_grpo",
        "_begin_run",
        "_use_training_template",
        "_rl_training_args",
        "_run_trainer",
        "_fail_run",
    )
    module = ast.Module(
        body = helpers
        + [ast.ClassDef(name = "Base", bases = [], keywords = [], body = methods, decorator_list = [])],
        type_ignores = [],
    )
    exec(compile(ast.fix_missing_locations(module), str(_TRAINER), "exec"), namespace)
    host_cls = type("GRPOHost", (Host, namespace["Base"]), {})
    dataset = datasets.Dataset.from_list(
        [{"prompt": [{"role": "user", "content": f"q{i}"}], "answer": "#### 4"} for i in range(6)]
    )
    return host_cls(), dataset, recorded, finalized


def test_train_grpo_writes_tensorboard_logs_to_the_chosen_folder(monkeypatch, tmp_path):
    from utils.paths import tensorboard_root

    monkeypatch.setenv("TENSORBOARD_LOGGING_DIR", "unset")
    host, dataset, _, _ = _grpo_trainer_harness(monkeypatch, tmp_path)
    host._train_grpo(
        {"dataset": dataset},
        grpo = _request(grpo = _grpo()).grpo.model_dump(),
        output_dir = str(tmp_path),
        max_steps = 3,
        enable_tensorboard = True,
        tensorboard_dir = "tb",
    )
    assert os.environ["TENSORBOARD_LOGGING_DIR"] == str(tensorboard_root() / "tb")


def test_train_grpo_builds_unsloth_grpo_with_the_built_in_rewards(monkeypatch, tmp_path):
    host, dataset, recorded, finalized = _grpo_trainer_harness(monkeypatch, tmp_path)
    host.tokenizer.chat_template = '{% if "thinking" in message %}'
    settings = _request(grpo = _grpo(beta = 0.02, temperature = 0.7)).grpo.model_dump()
    host._train_grpo(
        {"dataset": dataset},
        grpo = settings,
        output_dir = str(tmp_path),
        num_epochs = 1,
        learning_rate = 5e-6,
        batch_size = 4,
        gradient_accumulation_steps = 2,
        max_steps = 3,
        max_seq_length = 1024,
        resume_from_checkpoint = None,
        optim = "adamw_8bit",
        lr_scheduler_type = "cosine",
        warmup_steps = 2,
    )
    config = recorded["config"]
    assert host.tokenizer.chat_template == "{% if message.thinking is string %}"
    assert config["num_generations"] == 4
    assert config["max_completion_length"] == 256
    assert config["max_prompt_length"] == 768
    assert config["beta"] == 0.02 and config["temperature"] == 0.7
    assert config["reward_weights"] == [2.0, 0.5]
    assert config["max_steps"] == 3 and "num_train_epochs" not in config
    assert config["learning_rate"] == 5e-6 and config["lr_scheduler_type"] == "cosine"
    assert config["warmup_steps"] == 2
    assert config["remove_unused_columns"] is False
    assert "loss_type" not in config and "vllm_importance_sampling_correction" not in config
    assert "loraplus_lr_ratio" not in config
    trainer_kwargs = recorded["trainer"]
    assert trainer_kwargs["train_dataset"] is dataset
    assert [f.__name__ for f in trainer_kwargs["reward_funcs"]] == ["numeric_match", "xml_format"]
    assert recorded["scores"] == [[1.0], [1.0]]
    assert finalized == [(str(tmp_path), "GRPO")]
    assert any(p.get("total_steps") == 3 for p in host.progress)
    assert not any(p.get("error") for p in host.progress)


def test_train_grpo_counts_steps_with_the_batch_unsloth_runs(monkeypatch, tmp_path):
    host, dataset, recorded, _ = _grpo_trainer_harness(monkeypatch, tmp_path)
    host._train_grpo(
        {"dataset": dataset},
        grpo = _request().grpo.model_dump(),
        output_dir = str(tmp_path),
        num_epochs = 1,
        batch_size = 2,
        gradient_accumulation_steps = 3,
        max_steps = 0,
        max_seq_length = 1024,
        resume_from_checkpoint = None,
    )
    assert recorded["config"]["per_device_train_batch_size"] == 2
    assert [p["total_steps"] for p in host.progress if "total_steps" in p] == [2]
    assert not any(p.get("error") for p in host.progress)


def test_train_grpo_puts_loraplus_on_the_grpo_config(monkeypatch, tmp_path):
    host, dataset, recorded, _ = _grpo_trainer_harness(monkeypatch, tmp_path)
    host._train_grpo(
        {"dataset": dataset},
        grpo = _request().grpo.model_dump(),
        output_dir = str(tmp_path),
        num_epochs = 1,
        learning_rate = 5e-6,
        batch_size = 4,
        gradient_accumulation_steps = 2,
        max_steps = 2,
        max_seq_length = 1024,
        resume_from_checkpoint = None,
        loraplus_lr_ratio = 16,
    )
    assert recorded["config"]["loraplus_lr_ratio"] == 16.0


def test_train_grpo_takes_only_the_optimizer_settings_that_were_set(monkeypatch, tmp_path):
    common = dict(grpo = _request().grpo.model_dump(), max_steps = 2, max_seq_length = 1024)
    host, dataset, recorded, _ = _grpo_trainer_harness(monkeypatch, tmp_path)
    host._train_grpo(
        {"dataset": dataset},
        output_dir = str(tmp_path),
        max_grad_norm = 0.1,
        adam_beta1 = 0.85,
        adam_beta2 = 0.99,
        **common,
    )
    config = recorded["config"]
    assert (config["max_grad_norm"], config["adam_beta1"], config["adam_beta2"]) == (
        0.1,
        0.85,
        0.99,
    )

    host, dataset, recorded, _ = _grpo_trainer_harness(monkeypatch, tmp_path)
    host._train_grpo({"dataset": dataset}, output_dir = str(tmp_path), **common)
    assert not {"max_grad_norm", "adam_beta1", "adam_beta2"} & set(recorded["config"])


def test_train_grpo_reports_a_missing_chat_template(monkeypatch, tmp_path):
    host, dataset, recorded, finalized = _grpo_trainer_harness(monkeypatch, tmp_path)
    host.tokenizer = SimpleNamespace(chat_template = None)
    host._train_grpo(dataset, grpo = _grpo(), output_dir = str(tmp_path), max_seq_length = 1024)
    assert any("chat template" in (p.get("error") or "") for p in host.progress)
    assert "trainer" not in recorded and not finalized


def test_dataset_loader_routes_grpo_before_sft_formatting():
    source = "\n".join(ast.unparse(n) for n in _trainer_methods("load_and_format_dataset"))
    grpo_at = source.index("return self._prepare_grpo_dataset(")
    assert grpo_at < source.index("if raw_text_mode:")
    assert grpo_at < source.index("format_and_template_dataset(")


def test_text_model_load_takes_the_fast_inference_kwargs():
    source = "\n".join(ast.unparse(n) for n in _trainer_methods("load_model"))
    assert "**self._fast_inference_kwargs" in source


def test_train_grpo_logs_in_to_wandb_with_the_studio_token(monkeypatch, tmp_path):
    host, dataset, recorded, _ = _grpo_trainer_harness(monkeypatch, tmp_path)
    inits = []
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init = lambda **kw: inits.append(kw)))
    monkeypatch.delenv("WANDB_API_KEY", raising = False)
    monkeypatch.setenv("WANDB_PROJECT", "from-env")
    host._train_grpo(
        {"dataset": dataset},
        grpo = _request().grpo.model_dump(),
        output_dir = str(tmp_path),
        batch_size = 4,
        gradient_accumulation_steps = 2,
        max_steps = 1,
        enable_wandb = True,
        wandb_token = "wb-test-token",
        wandb_project = "grpo-proj",
    )
    import os

    assert os.environ["WANDB_API_KEY"] == "wb-test-token"
    assert inits == [{"project": "grpo-proj"}]
    assert "config" in recorded


@pytest.mark.parametrize(
    "project, variable, opened",
    [
        ("grpo-proj", "from-env", "grpo-proj"),
        ("llm-finetuning", "from-env", "from-env"),
        ("llm-finetuning", "", "llm-finetuning"),
        ("", "from-env", "from-env"),
        (None, "", "unsloth-training"),
    ],
)
def test_train_grpo_hands_the_wandb_project_to_the_callback_without_a_token(
    monkeypatch, tmp_path, project, variable, opened
):
    host, dataset, recorded, _ = _grpo_trainer_harness(monkeypatch, tmp_path)
    inits = []
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init = lambda **kw: inits.append(kw)))
    monkeypatch.setenv("WANDB_API_KEY", "host-login")
    monkeypatch.setenv("WANDB_PROJECT", variable)
    host._train_grpo(
        {"dataset": dataset},
        grpo = _request().grpo.model_dump(),
        output_dir = str(tmp_path),
        max_steps = 1,
        enable_wandb = True,
        wandb_token = None,
        wandb_project = project,
    )
    assert inits == []
    assert os.environ["WANDB_PROJECT"] == opened
    assert os.environ["WANDB_API_KEY"] == "host-login"
    assert "config" in recorded


def test_train_grpo_drops_prompts_over_the_prompt_budget(monkeypatch, tmp_path):
    # TRL 0.28+ ignores max_prompt_length, so an overlong prompt must never reach generation.
    host, _, recorded, _ = _grpo_trainer_harness(monkeypatch, tmp_path)
    datasets = pytest.importorskip("datasets")
    rows = [{"prompt": [{"role": "user", "content": "short q"}], "answer": "1"}] * 3
    rows.append({"prompt": [{"role": "user", "content": " ".join(["w"] * 50)}], "answer": "1"})
    host._train_grpo(
        {"dataset": datasets.Dataset.from_list(rows)},
        grpo = _request(grpo = _grpo(max_prompt_length = 16)).grpo.model_dump(),
        output_dir = str(tmp_path),
        batch_size = 4,
        gradient_accumulation_steps = 1,
        max_steps = 1,
        max_seq_length = 512,
    )
    assert recorded["config"]["max_prompt_length"] == 16
    assert len(recorded["trainer"]["train_dataset"]) == 3
    assert any("Dropped 1 prompts" in str(p.get("status_message")) for p in host.progress)


def test_every_prompt_over_budget_is_a_clear_error():
    grpo = _grpo_module()
    datasets = pytest.importorskip("datasets")
    ds = datasets.Dataset.from_list([{"prompt": [{"role": "user", "content": "a b c d e"}]}])
    with pytest.raises(grpo.GRPOConfigError, match = "max_prompt_length"):
        grpo.drop_overlong_prompts(ds, _WordTokenizer(), 2)


class _Processor:
    """Like a vision processor; typed_only skips plain-text content, as LLaVA's template does."""

    chat_template = "{% if content['type'] == 'text' %}"

    def __init__(self, typed_only = False):
        self.tokenizer = _WordTokenizer()
        self.typed_only = typed_only

    def apply_chat_template(
        self,
        conversation,
        tokenize = False,
        add_generation_prompt = False,
    ):
        if isinstance(conversation[0], list):
            return [self.apply_chat_template(turns) for turns in conversation]
        words = []
        for turn in conversation:
            content = turn["content"]
            if isinstance(content, list):
                words += [part["text"] for part in content if part["type"] == "text"]
            elif not self.typed_only:
                words.append(content)
        return " ".join(words + ["<assistant>"] * add_generation_prompt)

    def __call__(
        self,
        images = None,
        text = None,
    ):
        return {"input_ids": [text[0].split()]}


def test_prompts_are_counted_with_the_tokenizer_inside_a_processor():
    grpo = _grpo_module()
    chat = [{"role": "user", "content": "a b c"}]
    assert grpo.prompt_token_count(_Processor(), chat) == 4
    ds = _dataset([{"prompt": chat}, {"prompt": [{"role": "user", "content": "a b c d e f"}]}])
    kept, dropped = grpo.drop_overlong_prompts(ds, _Processor(), 5)
    assert dropped == 1 and kept[0]["prompt"] == chat


def test_a_template_without_a_tool_role_is_named_in_the_error():
    class NoTools(_WordTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            raise ValueError("Conversation roles must alternate")

    count = _grpo_module().prompt_token_count
    chat = [{"role": "user", "content": "a"}, {"role": "tool", "content": "3"}]
    with pytest.raises(_grpo_module().GRPOConfigError, match = "cannot show tool results.*alternate"):
        count(NoTools(), chat)
    with pytest.raises(ValueError, match = "^Conversation roles must alternate$"):
        count(NoTools(), chat[:1])


def test_a_batched_tokenizer_result_counts_its_tokens_not_its_rows():
    class Batched(_WordTokenizer):
        def __call__(
            self,
            text,
            add_special_tokens = True,
        ):
            return {"input_ids": [text.split()]}

    chat = [{"role": "user", "content": "a b c"}]
    assert _grpo_module().prompt_token_count(Batched(), chat) == 4


@pytest.mark.parametrize("typed_only", [False, True])
def test_train_grpo_with_a_processor_shows_the_model_every_prompt(
    monkeypatch, tmp_path, typed_only
):
    host, dataset, recorded, finalized = _grpo_trainer_harness(monkeypatch, tmp_path)
    host.tokenizer = processor = _Processor(typed_only)

    def rollout(self, resume_from_checkpoint = None):
        render = recorded["trainer"]["processing_class"].apply_chat_template
        prompts = recorded["trainer"]["train_dataset"]["prompt"][:]
        recorded["batch"] = render(conversation = prompts)  # TRL 1.x
        recorded["single"] = [render(prompt) for prompt in prompts]

    monkeypatch.setattr(sys.modules["trl"].GRPOTrainer, "train", rollout)
    host._train_grpo(
        {"dataset": dataset},
        grpo = _request().grpo.model_dump(),
        output_dir = str(tmp_path),
        batch_size = 4,
        gradient_accumulation_steps = 1,
        max_steps = 1,
        max_seq_length = 1024,
        eval_dataset = dataset,
        eval_steps = 1,
    )
    assert finalized, host.progress[-1]
    assert recorded["batch"] == recorded["single"] == [f"q{i}" for i in range(6)]
    assert "apply_chat_template" not in vars(processor)


def test_a_processor_whose_template_shows_plain_text_renders_the_same_ids():
    from core.training.preference import tool_call_rendering

    chats = [[{"role": "user", "content": f"a b {i}"}] for i in range(3)]
    processor, seen = _Processor(), []
    render = processor.apply_chat_template
    ids = lambda: [
        processor.tokenizer(processor.apply_chat_template(c))["input_ids"] for c in chats
    ]
    before = ids()
    processor.apply_chat_template = lambda turns, **kw: seen.append(turns) or render(turns, **kw)
    own = processor.apply_chat_template
    with tool_call_rendering(processor, _dataset([{"prompt": c} for c in chats])):
        assert processor.apply_chat_template is own
        assert len(seen) == 1  # one probe for the whole run, not one per batch
        assert ids() == before
        assert seen[1:] == chats


# ---------------------------------------------------------------- held-out reward evaluation


def test_route_admits_grpo_evaluation():
    captured = _start(_request(eval_steps = 0.1, eval_split = "test"))
    assert captured["eval_steps"] == 0.1 and captured["eval_split"] == "test"
    assert captured["rl_method"] == "grpo"


def test_eval_rl_metrics_from_logs():
    grpo = _grpo_module()
    train_logs = {"loss": 0.0, "reward": 0.5, "rewards/exact_match/mean": 0.5}
    eval_logs = {
        "eval_loss": 0.01,
        "eval_reward": 0.75,
        "eval_reward_std": 0.1,
        "eval_completions/mean_length": 42.0,
        "eval_rewards/exact_match/mean": 0.75,
        "eval_runtime": 3.0,
    }
    assert grpo.eval_rl_metrics_from_logs(train_logs) is None
    assert grpo.eval_rl_metrics_from_logs({"eval_loss": 1.0}) is None
    assert grpo.eval_rl_metrics_from_logs(eval_logs) == {
        "eval_reward": 0.75,
        "eval_reward_std": 0.1,
        "eval_completion_length": 42.0,
        "eval_rewards": {"exact_match": 0.75},
    }
    assert grpo.rl_metrics_from_logs(eval_logs) is None
    assert grpo.merged_rl_metrics(train_logs) == {"reward": 0.5, "rewards": {"exact_match": 0.5}}
    assert grpo.merged_rl_metrics(eval_logs)["eval_reward"] == 0.75
    assert grpo.merged_rl_metrics({"loss": 1.0}) is None


def _eval_rows(n, words = 1):
    return [
        {"prompt": [{"role": "user", "content": " ".join([f"e{i}"] * words)}], "answer": "#### 4"}
        for i in range(n)
    ]


def test_train_grpo_evaluates_on_the_eval_prompts(monkeypatch, tmp_path):
    host, dataset, recorded, _ = _grpo_trainer_harness(monkeypatch, tmp_path)
    datasets = pytest.importorskip("datasets")
    eval_rows = _eval_rows(3) + _eval_rows(1, words = 50)
    host._train_grpo(
        {"dataset": dataset},
        grpo = _request(grpo = _grpo(max_prompt_length = 16)).grpo.model_dump(),
        output_dir = str(tmp_path),
        batch_size = 4,
        gradient_accumulation_steps = 1,
        max_steps = 2,
        max_seq_length = 512,
        eval_dataset = datasets.Dataset.from_list(eval_rows),
        eval_steps = 0.5,
    )
    config = recorded["config"]
    assert config["eval_strategy"] == "steps" and config["eval_steps"] == 0.5
    # One training generation round of completions (batch_size * grad accum), whole groups of num_generations.
    assert config["per_device_eval_batch_size"] == 4 and config["num_generations"] == 4
    assert len(recorded["trainer"]["eval_dataset"]) == 3


@pytest.mark.parametrize("eval_steps, has_eval", [(0, True), (0.1, False), (None, True)])
def test_train_grpo_without_evaluation_sets_no_eval(monkeypatch, tmp_path, eval_steps, has_eval):
    host, dataset, recorded, _ = _grpo_trainer_harness(monkeypatch, tmp_path)
    datasets = pytest.importorskip("datasets")
    host._train_grpo(
        {"dataset": dataset},
        grpo = _request().grpo.model_dump(),
        output_dir = str(tmp_path),
        batch_size = 4,
        gradient_accumulation_steps = 2,
        max_steps = 1,
        eval_dataset = datasets.Dataset.from_list(_eval_rows(2)) if has_eval else None,
        eval_steps = eval_steps,
    )
    assert "eval_strategy" not in recorded["config"]
    assert "per_device_eval_batch_size" not in recorded["config"]
    assert recorded["trainer"]["eval_dataset"] is None


def test_train_grpo_with_only_overlong_eval_prompts_trains_without_evaluation(
    monkeypatch, tmp_path
):
    host, dataset, recorded, finalized = _grpo_trainer_harness(monkeypatch, tmp_path)
    datasets = pytest.importorskip("datasets")
    host._train_grpo(
        {"dataset": dataset},
        grpo = _request(grpo = _grpo(max_prompt_length = 16)).grpo.model_dump(),
        output_dir = str(tmp_path),
        batch_size = 4,
        gradient_accumulation_steps = 1,
        max_steps = 1,
        max_seq_length = 512,
        eval_dataset = datasets.Dataset.from_list(_eval_rows(2, words = 50)),
        eval_steps = 0.1,
    )
    assert recorded["trainer"]["eval_dataset"] is None
    assert any("no evaluation" in str(p.get("warning")) for p in host.progress)
    assert finalized


def _prepare_harness():
    grpo = _grpo_module()
    from core.training.eval_dataset import split_dataset_for_evaluation

    class Host:
        should_stop = False

        def __init__(self):
            self.progress = []

        def _update_progress(self, **kw):
            self.progress.append(kw)

        def _record_warning(self, message):
            self.progress.append({"warning": message})

        def _resolve_eval_split_from_dataset(self, dataset):
            return split_dataset_for_evaluation(dataset)

    namespace = {
        "Optional": __import__("typing").Optional,
        "logger": SimpleNamespace(info = lambda *a, **k: None),
        "_raise_if_empty_train_split": lambda dataset, label: None,
        "detect_streaming_dataset": lambda dataset: False,
        "build_prompt_dataset": grpo.build_prompt_dataset,
        "GRPOConfigError": grpo.GRPOConfigError,
        "check_answers": getattr(grpo, "check_answers", None),
        "unseen_options": getattr(grpo, "unseen_options", None),
        "GRPO_EVAL_MAX_PROMPTS": grpo.GRPO_EVAL_MAX_PROMPTS,
        "hold_out_problems": getattr(grpo, "hold_out_problems", None),
    }
    module = ast.Module(
        body = [
            ast.ClassDef(
                name = "Base",
                bases = [],
                keywords = [],
                body = _trainer_methods("_prepare_grpo_dataset"),
                decorator_list = [],
            )
        ],
        type_ignores = [],
    )
    exec(compile(ast.fix_missing_locations(module), str(_TRAINER), "exec"), namespace)
    return type("PrepHost", (Host, namespace["Base"]), {})()


def _qa_rows(n, prefix = "q"):
    return [{"question": f"{prefix}{i}", "answer": "#### 4"} for i in range(n)]


def test_grpo_rows_without_a_prompt_are_left_out():
    rows = [{"question": " ", "answer": "#### 1"}] * 1200 + _qa_rows(2)
    host = _prepare_harness()
    info, evaluation = host._prepare_grpo_dataset(
        _dataset(rows), _grpo(), eval_dataset = _dataset(rows[-3:])
    )
    assert len(evaluation) == 2
    assert {"warning": "Skipped 1 of 3 eval rows: the prompt is empty."} in host.progress
    assert [p[-1]["content"] for p in info["dataset"]["prompt"]] == ["q0", "q1"]
    assert {"warning": "Skipped 1,200 of 1,202 rows: the prompt is empty."} in host.progress

    chats = [{"prompt": [{"role": "user", "content": text}], "answer": "4"} for text in ("", "q")]
    info, _ = _prepare_harness()._prepare_grpo_dataset(_dataset(chats), _grpo())
    assert [p[-1]["content"] for p in info["dataset"]["prompt"]] == ["q"]

    host = _prepare_harness()
    assert host._prepare_grpo_dataset(_dataset(rows[:5]), _grpo()) is None
    assert "empty in every row" in host.progress[-1]["error"]


@pytest.mark.parametrize(
    "empty",
    [
        {"question": None, "choices": None, "answer": None},
        {"question": " ", "choices": ["Mars", "Earth"], "answer": "unknown"},
    ],
)
def test_grpo_skipped_prompts_do_not_hide_the_choices(empty):
    question = "Which planet is larger?"
    rows = [
        {"question": question, "choices": ["Earth", "Mars"], "answer": "A"},
        {"question": question, "choices": ["Mars", "Earth"], "answer": "B"},
    ]
    info, held = _prepare_harness()._prepare_grpo_dataset(
        _dataset([empty, *rows]),
        _grpo(rewards = [{"type": "exact_match"}]),
        eval_dataset = _dataset(rows),
    )
    for split in (info["dataset"], held):
        assert [row["prompt"][-1]["content"] for row in split] == [
            f"{question}\n\nA. Earth\nB. Mars",
            f"{question}\n\nA. Mars\nB. Earth",
        ]
        assert list(split["answer"]) == ["A", "B"]


def test_grpo_prompt_detection_ignores_unused_images(tmp_path):
    datasets = pytest.importorskip("datasets")
    rows = datasets.Dataset.from_dict(
        {
            "question": [None, "2+2?"],
            "answer": [None, "A"],
            "choices": [None, ["4", "5"]],
            "image": [None, str(tmp_path / "missing.png")],
        }
    ).cast_column("image", datasets.Image())
    mapped, _, _ = _grpo_module().build_prompt_dataset(rows)
    assert mapped[0]["prompt"][-1]["content"] == "2+2?\n\nA. 4\nB. 5"


def test_grpo_skipped_prompts_do_not_hide_the_final_assistant_answer():
    chat = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]
    rows = _dataset([{"messages": None}, {"messages": []}, {"messages": chat}])
    host = _prepare_harness()
    result = host._prepare_grpo_dataset(rows, _grpo(), eval_dataset = rows)
    assert result is not None, host.progress
    info, held = result
    assert list(info["dataset"]) == list(held) == [{"prompt": chat[:1], "answer": "4"}]


def test_prepare_grpo_dataset_keeps_qa_context():
    dataset = pytest.importorskip("datasets").Dataset.from_list
    train = dataset(
        [
            {"context": "Double", "question": "7", "answer": 14},
            {"context": "Triple", "question": "7", "answer": 21},
        ]
    )
    held = dataset(
        [
            {"context": None, "question": "2 - 2", "answer": 0},
            {"context": "Square", "question": "7", "answer": 49},
        ]
    )
    info, evaluation = _prepare_harness()._prepare_grpo_dataset(
        train, _grpo(system_prompt = "Math"), eval_dataset = held
    )
    prompts = info["dataset"]["prompt"]
    assert [p[-1]["content"] for p in prompts] == ["Double\n\n7", "Triple\n\n7"]
    assert prompts[0][0] == {"role": "system", "content": "Math"}
    assert [p[-1]["content"] for p in evaluation["prompt"]] == ["2 - 2", "Square\n\n7"]
    assert [str(a) for a in evaluation["answer"]] == ["0", "49"]
    g = _grpo_module()
    explicit, selector, _ = g.build_prompt_dataset(train, prompt_column = "question")
    assert selector == "question" and explicit[0]["prompt"][-1]["content"] == "7"
    structured = dataset([{"context": [1], "question": "7", "answer": 14}])
    assert g.build_prompt_dataset(structured)[1] == "question"
    with pytest.raises(g.GRPOConfigError, match = "context and question"):
        g.build_prompt_dataset(held.remove_columns("context"), g.build_prompt_dataset(train)[1])


def test_prepare_grpo_dataset_keeps_boolq_race_and_multirc_reading_material():
    dataset = pytest.importorskip("datasets").Dataset.from_list
    g = _grpo_module()
    rewards = [{"type": "exact_match"}]
    for source, extra, suffix in (
        ("passage", {}, ""),
        ("article", {"options": ["yes", "no"]}, "\n\nA. yes\nB. no"),
        ("paragraph", {}, ""),
        ("paragraph", {"options": ["yes", "no"]}, "\n\nA. yes\nB. no"),
    ):
        rows = dataset(
            [
                {source: text, "question": "Did it rain?", "answer": key, **extra}
                for text, key in [("It rained.", "A"), ("It was dry.", "B")]
            ]
        )
        info, held = _prepare_harness()._prepare_grpo_dataset(
            rows, _grpo(rewards = rewards), eval_dataset = rows.select([1, 0])
        )
        expected = [f"{text}\n\nDid it rain?{suffix}" for text in ("It rained.", "It was dry.")]
        for data, order in ((info["dataset"], 1), (held, -1)):
            assert [p[-1]["content"] for p in data["prompt"]] == expected[::order]
            assert list(data["answer"]) == ["A", "B"][::order]
        assert g.build_prompt_dataset(rows, "question")[1] == "question"
        _, selector, answer = g.build_prompt_dataset(rows)
        with pytest.raises(g.GRPOConfigError, match = source):
            g.build_prompt_dataset(rows.remove_columns(source), selector, answer)

    for row, expected in (
        ({"passage": "Read.", "context": "Original."}, "Original.\n\nWho?"),
        ({"passage": ["metadata"]}, "Who?"),
        ({"passage": "Read.", "article": "Other."}, "Who?"),
        ({"paragraph": "Other.", "passage": "Read."}, "Read.\n\nWho?"),
        ({"paragraph": "Other.", "article": "Read."}, "Read.\n\nWho?"),
        ({"paragraph": "Other.", "context": "Read."}, "Read.\n\nWho?"),
        ({"paragraph": "Other.", "passage": ["metadata"]}, "Who?"),
        (
            {"paragraph": "Other.", "premise": "Read.", "choice1": "Ann", "choice2": "Bob"},
            "Read.\n\nWho?\n\nA. Ann\nB. Bob",
        ),
        ({"article": "Read.", "question": "Read. Who?"}, "Read. Who?"),
    ):
        source = dataset([{"question": "Who?", "answer": "B", **row}])
        assert g.build_prompt_dataset(source)[0][0]["prompt"][-1]["content"] == expected
    urls = dataset(
        [{"article": "one\ntwo", "question": "Which?", "options": ["one", "two"], "answer": "A"}]
    )
    assert g.build_prompt_dataset(urls)[0][0]["prompt"][-1]["content"] == (
        "one\ntwo\n\nWhich?\n\nA. one\nB. two"
    )
    source = dataset([{"question": "Who?", "passage": "B"}])
    assert g.build_prompt_dataset(source, answer_column = "passage")[1] == "question"


def test_prepare_grpo_dataset_keeps_the_passage_of_nested_answers():
    dataset = pytest.importorskip("datasets").Dataset.from_list
    rows = dataset(
        [
            {
                "context": f"{city} won.",
                "question": "Who?",
                "answers": {"text": [city], "answer_start": [0]},
            }
            for city in ("Paris", "Rome")
        ]
    )
    rewards = [{"type": "exact_match"}]
    for column in (None, "answers"):
        info, held = _prepare_harness()._prepare_grpo_dataset(
            rows, _grpo(answer_column = column, rewards = rewards), eval_dataset = rows
        )
        for data in (info["dataset"], held):
            prompts = [prompt[-1]["content"] for prompt in data["prompt"]]
            assert prompts == ["Paris won.\n\nWho?", "Rome won.\n\nWho?"]
            assert list(data["answer"]) == ["Paris", "Rome"]
    g = _grpo_module()
    explicit = g.build_prompt_dataset(rows, prompt_column = "question", answer_column = "answers")
    assert explicit[0][0]["prompt"][-1]["content"] == "Who?"
    assert g.build_prompt_dataset(rows.add_column("answer", ["A", "B"]))[2] == "answer"


ANSWER_ONLY_REWARDS = [{"type": "numeric_match"}, {"type": "exact_match"}]


def _reward_model_rows(references, **columns):
    return _dataset(
        [
            {
                "prompt": [{"role": "user", "content": f"q{i}"}],
                "reward_model": {"style": "rule", "ground_truth": reference},
                "extra_info": {"answer": "not this", "index": i},
                **columns,
            }
            for i, reference in enumerate(references)
        ]
    )


@pytest.mark.parametrize("column", [None, "reward_model"])
def test_reward_model_rows_are_scored_against_their_ground_truth(column):
    request = _request(grpo = _grpo(answer_column = column, rewards = ANSWER_ONLY_REWARDS))
    settings = _start(request)["grpo"]
    for references in (["4", "0"], [4, 0], [0.5, 1.5]):
        rows = _reward_model_rows(references)
        host = _prepare_harness()
        info, held = host._prepare_grpo_dataset(rows, settings, eval_dataset = rows)
        assert "answer column 'reward_model'" in host.progress[-1]["status_message"]
        for data in (info["dataset"], held):
            assert [prompt[-1]["content"] for prompt in data["prompt"]] == ["q0", "q1"]
            assert list(data["answer"]) == [str(r) for r in references]
            for spec in ANSWER_ONLY_REWARDS:
                assert _score(spec, [str(references[0])] * 2, list(data["answer"])) == [1, 0]
        assert not [p for p in host.progress if "warning" in p]


def test_nested_ground_truth_is_the_last_choice():
    build = _grpo_module().build_prompt_dataset
    rows = _reward_model_rows(["4", "0"])
    for name in ("ground_truth", "answer", "solution", "label", "expected_answer"):
        rows = rows.add_column(name, ["1", "2"] if name != "ground_truth" else ["3", "4"])
        mapped, _, column = build(rows, rewards = GSM8K_REWARDS)
        assert (column, list(mapped["answer"])) == (name, rows[name][:])
        rows = rows if name == "ground_truth" else rows.remove_columns(name)
    row = {"context": "c", "question": "q", "ground_truth": "4"}
    rows = _dataset([{**row, "reward_model": {"ground_truth": "4"}}])
    mapped, _, column = build(rows, rewards = [{"type": "xml_format"}])
    assert column is None and mapped[0] == {"prompt": [{"role": "user", "content": "c\n\nq"}]}


@pytest.mark.parametrize(
    "cell, answer",
    [
        ({"answer": "4", "score": 1}, "4"),
        ({"target": 98, "numbers": [1, 2]}, "98"),
        ({"ground_truth": ["4"], "style": "rule"}, "4"),
        ({"ground_truth": {"target": ["Paris"]}, "style": "rule"}, "Paris"),
        ({"ground_truth": {"target": 0, "numbers": None}}, "0"),
        ({"ground_truth": r"{1, 2}", "style": "rule"}, r"{1, 2}"),
        ({"ground_truth": "[0, 1]", "style": "rule"}, "[0, 1]"),
        ({"value": "first", "ground_truth": "4"}, "first"),
        ({"text": ["first"], "answer": "4"}, "first"),
        ({"content": None, "value": "4", "text": "6"}, "4"),
        ({"value": None, "text": "6"}, "6"),
        ({"value": None, "text": "6", "ground_truth": "8"}, "6"),
        ({"value": 0, "text": "6"}, "0"),
        ({"value": False, "text": "6"}, "False"),
        ({"value": "", "text": "6"}, ""),
        ({"content": None, "value": None, "text": None, "target": "4"}, "4"),
    ],
)
def test_a_dict_answer_gives_its_answer_field(cell, answer):
    rows = _dataset([{"prompt": "q", "gold": cell}])
    mapped, _, _ = _grpo_module().build_prompt_dataset(rows, answer_column = "gold")
    assert mapped[0]["answer"] == answer


@pytest.mark.parametrize(
    "cell",
    [
        {"style": "model"},
        {"style": "rule", "ground_truth": " "},
        {"style": "rule", "ground_truth": None},
        {"style": "rule", "ground_truth": {"inputs": ["1"], "outputs": ["2"]}},
        {"style": "rule", "ground_truth": {"target": 98, "numbers": [1, 2]}},
        {"style": "rule", "ground_truth": {"target": ["4", "four"]}},
        {"style": "rule", "ground_truth": ["4", "four"]},
        {"style": "rule", "ground_truth": []},
        {"style": "rule", "ground_truth": '{"inputs": ["1"], "outputs": ["2"]}'},
        {"style": "rule", "ground_truth": '[{"input": "1", "output": "2"}]'},
    ],
)
def test_rows_without_a_reference_stop_the_run(cell):
    grpo = _grpo_module()
    rows = _dataset([{"prompt": f"q{i}", "reward_model": cell} for i in range(3)])
    with pytest.raises(grpo.GRPOConfigError, match = "none was found"):
        grpo.build_prompt_dataset(rows, rewards = GSM8K_REWARDS)
    host = _prepare_harness()
    assert host._prepare_grpo_dataset(rows, _grpo(answer_column = "reward_model")) is None
    error = host.progress[-1]["error"]
    assert "3 of 3 rows have no answer in column 'reward_model'" in error
    assert "always score 0 on numeric_match (" in error
    assert "row 1: {" in error and "\n" not in error


@pytest.mark.parametrize(
    "cells, answers",
    [
        (["4", "0", "5"], ["4", "0", "5"]),
        ([4, 0, 5], ["4", "0", "5"]),
        ([["4"], ["0"], ["5", "five"]], ["4", "0", ""]),
        ([{"target": ["4"]}, {"target": ["0"]}, {"target": ["5", "five"]}], ["4", "0", ""]),
        (["4", "0", '{"inputs": ["1"], "outputs": ["2"]}'], ["4", "0", ""]),
    ],
)
def test_a_ground_truth_column_is_found_like_the_nested_one(cells, answers):
    rows = _dataset([{"question": "q", "ground_truth": cell} for cell in cells])
    nested = _dataset([{"question": "q", "reward_model": {"ground_truth": c}} for c in cells])
    for data, column in ((rows, "ground_truth"), (nested, "reward_model")):
        host = _prepare_harness()
        info, held = host._prepare_grpo_dataset(data, _grpo(), eval_dataset = data)
        assert list(info["dataset"]["answer"]) == list(held["answer"]) == answers
        warnings = [p["warning"] for p in host.progress if "warning" in p]
        assert len(warnings) == 2 * answers.count("")
        assert all(f"1 of 3 rows have no answer in column '{column}'" in w for w in warnings)
        assert all("row 3: " in w for w in warnings)


def test_a_ground_truth_column_without_one_answer_is_not_picked():
    grpo = _grpo_module()
    for cell in (["4", "four"], {"inputs": ["1"]}, '{"inputs": ["1"]}', ""):
        rows = _dataset([{"question": "q", "ground_truth": cell}])
        with pytest.raises(grpo.GRPOConfigError, match = "none was found"):
            grpo.build_prompt_dataset(rows, rewards = GSM8K_REWARDS)
    rows = _dataset([{"question": "q", "ground_truth": ["4", "four"]}])
    mapped, _, _ = grpo.build_prompt_dataset(rows, answer_column = "ground_truth")
    assert mapped[0]["answer"] == "4"


def test_blank_answers_are_reported_before_training():
    def prepare(
        answers,
        rewards = GSM8K_REWARDS,
        held = None,
    ):
        make = lambda values: _dataset([{"question": "q", "answer": a} for a in values])
        host = _prepare_harness()
        out = host._prepare_grpo_dataset(
            make(answers), _grpo(rewards = rewards), eval_dataset = held and make(held)
        )
        return out, [p["warning"] for p in host.progress if "warning" in p], host.progress[-1]

    out, _, last = prepare(["4", "", None])
    assert out is None and "2 of 3 rows have no answer in column 'answer'" in last["error"]
    assert "row 2: ''" in last["error"]

    out, warnings, _ = prepare(["4", "5", " "], held = ["4", ""])
    assert len(out[0]["dataset"]) == 3 and len(out[1]) == 2
    assert "1 of 3 rows" in warnings[0] and "row 3: ' '" in warnings[0]
    assert "Eval dataset: 1 of 2 rows" in warnings[1]

    out, warnings, _ = prepare(["4"], held = ["", ""])
    assert len(out[1]) == 2 and "Eval dataset: 2 of 2 rows" in warnings[0]

    unscored = [{"type": "exact_match", "weight": 0}, {"type": "xml_format"}]
    for rewards in ([{"type": "xml_format"}], unscored):
        out, warnings, _ = prepare(["", ""], rewards)
        assert out is not None and not warnings

    chats = [
        {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": text}]}
        for text in ("4", "", "")
    ]
    host = _prepare_harness()
    assert host._prepare_grpo_dataset(_dataset(chats), _grpo()) is None
    assert "2 of 3 rows have no answer in column 'messages'" in host.progress[-1]["error"]


@pytest.mark.parametrize("role, text", [("from", "value"), ("role", "content")])
def test_a_chat_column_picked_as_prompt_and_answer_gives_its_last_reply(role, text):
    chats = [[{role: "user", text: "q"}, {role: "assistant", text: a}] for a in ("4", "5", "")]
    rows = _dataset([{"chat": chat} for chat in chats])
    host = _prepare_harness()
    picked = _grpo(prompt_column = "chat", answer_column = "chat")
    info, held = host._prepare_grpo_dataset(rows, picked, eval_dataset = rows)
    assert list(info["dataset"]["answer"]) == list(held["answer"]) == ["4", "5", ""]
    assert [prompt[-1]["content"] for prompt in info["dataset"]["prompt"]] == ["q"] * 3
    assert "1 of 3 rows" in host.progress[0]["warning"] and "row 3: " in host.progress[0]["warning"]


def test_eval_answers_are_checked_in_the_column_the_eval_split_uses():
    chat = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "4"}]
    rows = _dataset([{"messages": chat}] * 2)
    host = _prepare_harness()
    eval_rows = rows.add_column("answer", ["4", ""])
    _, held = host._prepare_grpo_dataset(rows, _grpo(), eval_dataset = eval_rows)
    assert list(held["answer"]) == ["4", ""]
    (warning,) = [p["warning"] for p in host.progress if "warning" in p]
    assert "1 of 2 rows have no answer in column 'answer'" in warning and "row 2: ''" in warning


def _choice_rows(
    choices,
    answers,
    column = "choices",
    answer_column = "answer",
):
    return [
        {"question": f"Which{i}?", column: options, answer_column: answer}
        for i, (options, answer) in enumerate(zip(choices, answers))
    ]


_XY = [["x", "y"], ["y", "x"]]


@pytest.mark.parametrize(
    "rows, options",
    [
        (_choice_rows(_XY, [0, 1]), ["0. x\n1. y", "0. y\n1. x"]),
        (_choice_rows(_XY, ["0", "1"], "options"), ["0. x\n1. y", "0. y\n1. x"]),
        (_choice_rows(_XY, [1, 2]), ["1. x\n2. y", "1. y\n2. x"]),
        (_choice_rows([["0.5", "1.5"]] * 2, [0, 1]), ["0. 0.5\n1. 1.5"] * 2),
        (_choice_rows([[3, 5], [7, 9]], [5, 7]), ["- 3\n- 5", "- 7\n- 9"]),
        (_choice_rows(_XY, ["B", "A"], "options"), ["A. x\nB. y", "A. y\nB. x"]),
        (_choice_rows(_XY, ["y is right.\n#### B", "A"]), ["A. x\nB. y", "A. y\nB. x"]),
        (_choice_rows([["A)5", "B)7"]] * 2, ["B", "A"]), ["A)5\nB)7"] * 2),
        (_choice_rows(_XY, ["x", "x"]), ["- x\n- y", "- y\n- x"]),
        (_choice_rows([["x", "y"], []], ["", "free"]) + _choice_rows(_XY[:1], ["y"]), None),
        (
            _choice_rows(
                [
                    {"text": ["x", "y"], "label": ["A", "B"]},
                    {"text": ["x", "y"], "label": ["1", "2"]},
                ],
                ["B", "1"],
                answer_column = "answerKey",
            ),
            ["A. x\nB. y", "1. x\n2. y"],
        ),
        (
            _choice_rows(
                [[{"label": "A", "text": "x"}, {"label": "B", "text": "y"}]] * 2, ["B", "A"]
            ),
            ["A. x\nB. y"] * 2,
        ),
        (
            _choice_rows(
                [{"A": "x", "B": "y", "C": "z"}, {"A": "x", "B": "y"}], ["C", "A"], "options"
            ),
            ["A. x\nB. y\nC. z", "A. x\nB. y"],
        ),
    ],
)
def test_prepare_grpo_dataset_lists_the_answer_options(rows, options):
    data = pytest.importorskip("datasets").Dataset.from_list(rows)
    g = _grpo_module()
    # The one-row eval split has too few answers to tell the numbering, so it uses train's.
    info, held = _prepare_harness()._prepare_grpo_dataset(
        data, _grpo(rewards = [{"type": "exact_match"}]), eval_dataset = data.select([0])
    )
    prompts = [prompt[-1]["content"] for prompt in info["dataset"]["prompt"]]
    if options is None:
        assert prompts == ["Which0?\n\n- x\n- y", "Which1?", "Which0?\n\n- x\n- y"]
    else:
        assert prompts == [f"Which{i}?\n\n{lines}" for i, lines in enumerate(options)]
    assert held[0]["prompt"] == info["dataset"][0]["prompt"]
    answer_col = "answerKey" if "answerKey" in rows[0] else "answer"
    assert [str(a) for a in info["dataset"]["answer"]] == [str(row[answer_col]) for row in rows]
    explicit = g.build_prompt_dataset(data, "question", answer_col)[0]
    assert explicit[0]["prompt"][-1]["content"] == "Which0?"


@pytest.mark.parametrize(
    "rows",
    [
        _choice_rows([["w", "x", "y"]] * 2, [1, 1]),
        _choice_rows(_XY, ["free text", "x"]),
        _choice_rows([["x"], None], ["x", "y"]),
        [{"question": "Which?\nA. x\nB. y", "choices": ["x", "y"], "answer": "B"}],
    ],
)
def test_prepare_grpo_dataset_leaves_other_choice_columns_alone(rows):
    data = pytest.importorskip("datasets").Dataset.from_list(rows)
    mapped = _grpo_module().build_prompt_dataset(data)[0]
    assert [p[-1]["content"] for p in mapped["prompt"]] == [row["question"] for row in rows]


@pytest.mark.parametrize(
    ("options", "prompts"),
    [
        (
            [["A ) 14", "B ) 15"], ["A ) 7", "B ) 5"]],
            ["Which0?\n\nA ) 14\nB ) 15", "Which1?\n\nA ) 7\nB ) 5"],
        ),
        ([["A)14", "B)15"]] * 2, ["Which0?\n\nA)14\nB)15", "Which1?\n\nA)14\nB)15"]),
        ([["14", "15"]] * 2, ["Which0?\n\nA. 14\nB. 15", "Which1?\n\nA. 14\nB. 15"]),
        ([{"A": "14", "B": "15"}] * 2, ["Which0?\n\nA. 14\nB. 15", "Which1?\n\nA. 14\nB. 15"]),
        ([{"А": "14", "Б": "15"}] * 2, ["Which0?\n\nА. 14\nБ. 15", "Which1?\n\nА. 14\nБ. 15"]),
        ([["A ) १४", "B ) १५"]] * 2, ["Which0?\n\nA ) १४\nB ) १५", "Which1?\n\nA ) १४\nB ) १५"]),
    ],
    ids = ["aqua_rat", "no space", "no label", "dict", "cyrillic dict", "devanagari digits"],
)
def test_grpo_reads_the_letter_of_the_right_option_from_correct(options, prompts):
    ds = pytest.importorskip("datasets").Dataset
    g = _grpo_module()
    spec = {"type": "exact_match"}
    letters = ["Б", "А"] if "А" in options[0] else ["B", "A"]
    rows = ds.from_list(_choice_rows(options, letters, "options", "correct"))
    info, held = _prepare_harness()._prepare_grpo_dataset(
        rows, _grpo(rewards = [spec]), eval_dataset = rows.select([1])
    )
    mapped = info["dataset"]
    assert [p[-1]["content"] for p in mapped["prompt"]] == prompts
    assert held[0] == mapped[1]
    assert list(mapped["answer"]) == letters
    assert _score(spec, [letters[0]] * 2, list(mapped["answer"])) == [1.0, 0.0]
    if "А" not in options[0]:
        typed = g.build_prompt_dataset(rows, answer_column = "correct", rewards = [spec])[0]
        assert [p[-1]["content"] for p in typed["prompt"]] == prompts


@pytest.mark.parametrize(
    ("options", "correct"),
    [
        (["x", "y"], [True, False]),
        (["true", "false"], [True, False]),
        (["x", "y"], [1, 0]),
        (["x", "y"], [1, 1]),
        ({"1": "x", "2": "y"}, [1, 1]),
        (["x", "y"], [0.5, 1.0]),
        (["x", "y"], ["1", "0"]),
        (["x", "y"], ["B", "Z"]),
        (["x", "y"], ["yes", "no"]),
    ],
)
def test_grpo_does_not_take_a_grade_named_correct_for_the_answer(options, correct):
    ds = pytest.importorskip("datasets").Dataset
    g = _grpo_module()
    rows = ds.from_list(_choice_rows([options] * 2, correct, "options", "correct"))
    with pytest.raises(g.GRPOConfigError, match = "answer_column"):
        g.build_prompt_dataset(rows, rewards = [{"type": "exact_match"}])


def test_grpo_uses_correct_only_when_no_other_answer_is_there():
    ds = pytest.importorskip("datasets").Dataset
    g = _grpo_module()
    rows = ds.from_list(_choice_rows([["x", "y"]] * 2, ["B", "A"], "options", "correct"))
    exact = [{"type": "exact_match"}]
    assert g.build_prompt_dataset(rows, rewards = exact)[2] == "correct"
    for name in ("answer", "answerKey", "ground_truth"):
        other = rows.add_column(name, ["A", "B"])
        assert g.build_prompt_dataset(other, rewards = exact)[2] == name
    for rewards in ([{"type": "numeric_match"}], [{"type": "exact_match", "weight": 0}]):
        with pytest.raises(g.GRPOConfigError, match = "answer_column"):
            g.build_prompt_dataset(rows, rewards = rewards)


def test_grpo_question_mentions_choices_without_their_labels():
    question = "What is the units digit of the larger value?\n12\n13"
    rows = _dataset(
        [
            {"question": question, "choices": ["3", "2"], "answer": "A"},
            {"question": question, "choices": ["2", "3"], "answer": "B"},
            {"question": question + "\n(A) 3\n(B) 2", "choices": ["3", "2"], "answer": "A"},
        ]
    )
    build = _grpo_module().build_prompt_dataset
    train, selector, answer = build(rows)
    assert [p[-1]["content"] for p in train["prompt"]] == [
        question + "\n\nA. 3\nB. 2",
        question + "\n\nA. 2\nB. 3",
        question + "\n(A) 3\n(B) 2",
    ]
    assert list(train["answer"]) == ["A", "B", "A"]
    assert build(rows.select([1]), selector, answer)[0][0] == train[1]


@pytest.mark.parametrize(
    ("body", "answer", "suffix"),
    [
        ("0.5\n1.4", 0, "\n\n0. 5\n1. 4"),
        ("0. 5\n1. 4", 0, ""),
        ("a) 5\r\nb) 4", "A", ""),
        ("[A] 5\n[B] 4", "A", ""),
        ("A.5\nB.4", "A", ""),
        ("**A.** 5\n**B.** 4", "A", ""),
        ("`A` 5\n`B` 4", "A", ""),
        ("__A__: 5\n__B__: 4", "A", ""),
        ("**A** -5\n**B** -4", "A", "\n\nA. 5\nB. 4"),
        ("A *5\nB *4", "A", "\n\nA. 5\nB. 4"),
        ("A -5\nB -4", "A", "\n\nA. 5\nB. 4"),
        ("A - 5\nB - 4", "A", ""),
        ("Option A: 5\nOption B: 4", "A", ""),
        ("A : 5\nB : 4", "A", ""),
        ("A . 5\nB . 4", "A", ""),
        ("A. 50\nB. 40", "A", "\n\nA. 5\nB. 4"),
        ("A. 4\nB. 5", "A", "\n\nA. 5\nB. 4"),
    ],
)
def test_grpo_matches_listed_choices_with_their_signs_and_labels(body, answer, suffix):
    question = "Compare.\n" + body
    rows = _dataset([{"question": question, "choices": ["5", "4"], "answer": answer}])
    train, _, _ = _grpo_module().build_prompt_dataset(rows)
    assert train[0]["prompt"][-1]["content"] == question + suffix


def test_grpo_context_mentions_choices_without_their_labels():
    row = {"context": "Gold: Paris\nSilver: Rome", "question": "Who won gold?"}
    first = {**row, "choices": ["Paris", "Rome"], "answer": "A"}
    rows = _dataset(
        [
            first,
            {**row, "choices": ["Rome", "Paris"], "answer": "B"},
            {**first, "question": "Who won gold?\nA. Paris\nB. Rome  "},
        ]
    )
    build = _grpo_module().build_prompt_dataset
    train, selector, answer = build(rows)
    prefix = "Gold: Paris\nSilver: Rome\n\nWho won gold?"
    assert [p[-1]["content"] for p in train["prompt"]] == [
        prefix + "\n\nA. Paris\nB. Rome",
        prefix + "\n\nA. Rome\nB. Paris",
        prefix + "\nA. Paris\nB. Rome",
    ]
    assert list(train["answer"]) == ["A", "B", "A"]
    assert build(rows.select([1]), selector, answer)[0][0] == train[1]


def test_prepare_grpo_dataset_lists_the_options_of_a_class_label_after_the_passage():
    ds = pytest.importorskip("datasets")
    rows = ds.Dataset.from_list(
        [{"context": "Read.", "question": "Which?", "choices": ["w", "x", "y"], "answer": 1}] * 2
    ).cast_column("answer", ds.ClassLabel(names = ["A", "B", "C"]))
    g = _grpo_module()
    mapped, selector, answer_col = g.build_prompt_dataset(rows)
    assert mapped[0]["prompt"][-1]["content"] == "Read.\n\nWhich?\n\n0. w\n1. x\n2. y"
    assert (" + ".join(selector), answer_col) == ("context + question + choices", "answer")
    assert g.build_prompt_dataset(rows, selector, answer_col)[0][0] == mapped[0]
    with pytest.raises(g.GRPOConfigError, match = "choices"):
        g.build_prompt_dataset(rows.remove_columns("choices"), selector, answer_col)


_COPA = {"premise": "It melted.", "question": "cause", "choice1": "Cold.", "choice2": "Heat."}
_SIQA = {"context": "Read.", "question": "Why?", "answerA": "x", "answerB": "y", "answerC": "z"}
_WINO = {"sentence": "The _ is small.", "option1": "yard", "option2": "shed"}


@pytest.mark.parametrize(
    "row, answers, prompt",
    [
        ({**_COPA, "idx": 3}, {"label": [0, 1]}, "It melted.\n\ncause\n\n0. Cold.\n1. Heat."),
        (_SIQA, {"label": [0, 1, 2]}, "Read.\n\nWhy?\n\n0. x\n1. y\n2. z"),
        (_SIQA, {"label": [1, 2, 3]}, "Read.\n\nWhy?\n\n1. x\n2. y\n3. z"),
        (_WINO, {"answer": ["1", "2"]}, "The _ is small.\n\n1. yard\n2. shed"),
        (
            {"goal": "Boil it", "sol1": "in a pot", "sol2": "in a hat"},
            {"label": [0, 1]},
            "Boil it\n\n0. in a pot\n1. in a hat",
        ),
        (
            {"startphrase": "She", "sent1": "x", "ending0": "a b", "ending1": "c d"},
            {"label": [0, 1]},
            "She\n\n0. a b\n1. c d",
        ),
        (
            {"question": "Which?", "A": "x", "B": "y", "C": "z", "D": None},
            {"answer": ["A", "C"]},
            "Which?\n\nA. x\nB. y\nC. z",
        ),
    ],
    ids = ["copa", "siqa", "siqa from 1", "winogrande", "piqa", "swag", "letters"],
)
def test_grpo_prompts_list_the_options_of_numbered_columns(row, answers, prompt):
    ((name, values),) = answers.items()
    rows = _dataset([{**row, name: value} for value in values])
    host = _prepare_harness()
    info, held = host._prepare_grpo_dataset(rows, _grpo(), eval_dataset = rows.select([1]))
    assert [p[-1]["content"] for p in info["dataset"]["prompt"]] == [prompt] * len(values)
    assert info["dataset"]["answer"] == [str(value) for value in values]
    assert held[0] == info["dataset"][1]
    assert not any("warning" in update for update in host.progress)


def test_grpo_eval_rows_need_every_option_column():
    g = _grpo_module()
    rows = _dataset([{**_SIQA, "label": i} for i in range(3)])
    _, columns, answer = g.build_prompt_dataset(rows)
    with pytest.raises(g.GRPOConfigError, match = "answerB"):
        g.build_prompt_dataset(rows.remove_columns("answerB"), columns, answer)


@pytest.mark.parametrize(
    "rows, hidden",
    [
        ([{**_COPA, "label": 1}] * 2, "'choice1', 'choice2'"),
        ([{**_COPA, "label": i} for i in (0, 1, 2)], "'choice1', 'choice2'"),
        (
            [
                {"question": f"q{i}?", "sentence": f"fact number {i}", "label": i % 2}
                for i in range(4)
            ],
            "'sentence'",
        ),
    ],
    ids = ["numbering unknown", "label without an option", "other text column"],
)
def test_grpo_says_when_the_prompt_hides_what_the_answer_names(rows, hidden):
    host = _prepare_harness()
    info, _ = host._prepare_grpo_dataset(_dataset(rows), _grpo())
    assert info["dataset"][0]["prompt"][-1]["content"] == rows[0]["question"]
    (warning,) = [update["warning"] for update in host.progress if "warning" in update]
    assert f"does not see {hidden}." in warning
    host = _prepare_harness()
    info, _ = host._prepare_grpo_dataset(_dataset(rows), _grpo(prompt_column = "question"))
    assert info["dataset"][0]["prompt"][-1]["content"] == rows[0]["question"]
    assert not any("warning" in update for update in host.progress)


def test_grpo_does_not_show_reference_solutions_or_warn_about_plain_answers():
    g = _grpo_module()
    rows = _dataset(
        [
            {
                "problem": f"{i} + 1?",
                "solution1": f"It is {i + 1}",
                "solution2": f"So {i + 1}",
                "answer": i + 1,
            }
            for i in range(30)
        ]
    )
    mapped, selector, answer = g.build_prompt_dataset(rows)
    assert (selector, answer) == ("problem", "answer")
    assert mapped[3]["prompt"][-1]["content"] == "3 + 1?"
    assert g.unseen_options(rows, selector, answer) is None
    reviews = _dataset([{"prompt": f"p {i}", "label": i % 2, "source": "web"} for i in range(4)])
    assert g.unseen_options(reviews, "prompt", "label") is None
    with pytest.raises(g.GRPOConfigError, match = "Could not find a prompt column"):
        g.build_prompt_dataset(_dataset([{**_WINO, "answer": "1"}]))


@pytest.mark.parametrize("cast", [int, str])
@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize("parsed", [1.0, 0.7])
@pytest.mark.parametrize(
    "end",
    ["\\boxed{%d}", "it is %d.", "\\boxed{%d.0}", "it is %d.00.", "it is %d because 4 is even."],
)
def test_grpo_never_shows_worked_solutions_of_small_numeric_answers(cast, first, parsed, end):
    g = _grpo_module()
    rows = []
    for i in range(20):
        answer = first + i % 2
        last = end % answer if i < 20 * parsed else "the value above."
        rows.append(
            {
                "problem": f"Remainder of {i}?",
                "solution1": f"Halve it, so {last}",
                "solution2": f"Look at the last digit, so {last}",
                "answer": cast(answer),
            }
        )
    rows = _dataset(rows)
    mapped, selector, answer_col = g.build_prompt_dataset(rows)
    assert (selector, answer_col) == ("problem", "answer")
    assert [p[-1]["content"] for p in mapped["prompt"]] == rows["problem"][:]
    assert g.unseen_options(rows, selector, answer_col) is None


def _solved(
    answers,
    ends,
    columns = ("solution1", "solution2"),
):
    return _dataset(
        [
            {
                "problem": f"Puzzle {i}?",
                **{c: "It rained, so " + e.replace("@", str(a)) for c, e in zip(columns, ends)},
                "answer": a,
            }
            for i, a in enumerate(answers)
        ]
    )


@pytest.mark.parametrize(
    "rows",
    [
        _solved("ABBA", ["the answer is @.", "the answer is (@)"]),
        _solved("ABBA", ["the answer is @ because it fits", "option (@) fits, the other does not"]),
        _solved([0, 1, 1, 0], ["it is @.0", "see above."]),
        _solved([0, 1, 1, 0], ["\\boxed{@}", "\\boxed{@}"], ("candidate1", "candidate2")),
        _solved([7, 8, 9], ["\\boxed{@}", "\\boxed{5}"], ("candidate1", "candidate2")),
    ],
    ids = ["letters", "letters before the end", "one ending", "candidates", "one right candidate"],
)
def test_grpo_never_shows_worked_solutions_of_other_answers(rows):
    host = _prepare_harness()
    info, held = host._prepare_grpo_dataset(rows, _grpo(), eval_dataset = rows.select([1]))
    assert [p[-1]["content"] for p in info["dataset"]["prompt"]] == rows["problem"][:]
    assert held[0]["prompt"][-1]["content"] == "Puzzle 1?"


@pytest.mark.parametrize(
    "options, answers, prompt",
    [
        ({"answer1": "P = 0.0", "answer2": "P = 1.0"}, [0, 1], "0. P = 0.0\n1. P = 1.0"),
        ({"option1": "0.0", "option2": "1.0"}, [0, 1], "0. 0.0\n1. 1.0"),
        ({"option1": "5 apples", "option2": "many"}, ["5 apples", "many"], "- 5 apples\n- many"),
        ({"option1": "5", "option2": "None of these"}, ["5", "5"], "- 5\n- None of these"),
        (
            {"option0": "0 to 1", "option1": "1 to 2", "option2": "2 to 3"},
            [0, 1, 2],
            "0. 0 to 1\n1. 1 to 2\n2. 2 to 3",
        ),
        ({"A": "A cat", "B": "Vitamin B"}, ["A", "B"], "A. A cat\nB. Vitamin B"),
        ({"A": "A cat", "B": "A dog"}, ["A", "A"], "A. A cat\nB. A dog"),
        ({"option1": "0 then 1", "option2": "1 then 0"}, [0, 1], "0. 0 then 1\n1. 1 then 0"),
        ({"A": "A, then B", "B": "B, then A"}, ["A", "B"], "A. A, then B\nB. B, then A"),
        (
            {"option1": "\\boxed{3}", "option2": "\\boxed{ 4 }"},
            [1, 2],
            "1. \\boxed{3}\n2. \\boxed{ 4 }",
        ),
        (
            {"option1": "Vitamin A", "option2": "None of these"},
            ["A", "A", "B"],
            "A. Vitamin A\nB. None of these",
        ),
    ],
)
def test_grpo_still_lists_options_that_hold_numbers(options, answers, prompt):
    rows = _dataset([{"question": "Which?", **options, "label": answer} for answer in answers])
    mapped, _, _ = _grpo_module().build_prompt_dataset(rows, answer_column = "label")
    assert mapped[0]["prompt"][-1]["content"] == f"Which?\n\n{prompt}"


def test_grpo_preview_warns_only_about_what_ten_rows_can_show():
    g = _grpo_module()
    assert g.auto_columns_warning(_dataset([{**_COPA, "label": 1}])) is None
    assert g.auto_columns_warning(_dataset([{"text": "x"}])) is None
    rows = [
        {"question": f"q{i}?", "sentence": f"fact number {i}", "label": i % 2} for i in range(4)
    ]
    assert "'sentence'" in g.auto_columns_warning(_dataset(rows))


def test_grpo_preview_check_writes_nothing_next_to_the_dataset(tmp_path):
    datasets = pytest.importorskip("datasets")
    rows = [
        {"question": f"q{i}?", "sentence": f"fact number {i}", "label": i % 2} for i in range(4)
    ]
    _dataset(rows).save_to_disk(tmp_path)
    before = sorted(tmp_path.iterdir())
    assert _grpo_module().auto_columns_warning(datasets.load_from_disk(tmp_path))
    assert sorted(tmp_path.iterdir()) == before


def test_prepare_grpo_dataset_keeps_alpaca_instructions():
    dataset = pytest.importorskip("datasets").Dataset.from_list
    train = dataset(
        [
            {"instruction": "Double", "input": "7", "output": "14"},
            {"instruction": "Triple", "input": "7", "output": "21"},
        ]
    )
    held = dataset(
        [
            {"instruction": "What is 2 + 3?", "input": "", "output": "5"},
            {"instruction": "Square", "input": "7", "output": "49"},
        ]
    )
    host = _prepare_harness()
    info, evaluation = host._prepare_grpo_dataset(
        train, _grpo(system_prompt = "Math"), eval_dataset = held
    )
    assert "prompt column 'instruction + input'" in host.progress[-1]["status_message"]
    prompts = info["dataset"]["prompt"]
    assert [p[-1]["content"] for p in prompts] == ["Double\n\n7", "Triple\n\n7"]
    assert prompts[0][0] == {"role": "system", "content": "Math"}
    assert list(info["dataset"]["answer"]) == ["14", "21"]
    assert [p[-1]["content"] for p in evaluation["prompt"]] == ["What is 2 + 3?", "Square\n\n7"]
    for column in ("input", "instruction"):
        explicit, _, _ = _grpo_module().build_prompt_dataset(train, prompt_column = column)
        assert explicit[0]["prompt"][-1]["content"] == train[0][column]


@pytest.mark.parametrize("name", ["answer", "label", "target", "solution", "response"])
def test_grpo_keeps_the_instruction_whatever_the_answer_column_is_called(name):
    rows = _dataset(
        [
            {"instruction": "Double", "input": "7", "output": "7 + 7 is 14", name: "14"},
            {"instruction": "What is 2 + 3?", "input": "", "output": "It is 5", name: "5"},
        ]
    )
    for data in (rows, rows.remove_columns("output"), rows.select([1])):
        g = _grpo_module()
        train, selector, answer = g.build_prompt_dataset(data)
        assert selector == ("instruction", "input")
        prompts = [p[-1]["content"] for p in train["prompt"]]
        assert prompts == ["Double\n\n7", "What is 2 + 3?"][-len(data) :]
        assert g.build_prompt_dataset(data, selector, answer)[0][0] == train[0]
    assert g.build_prompt_dataset(rows, "input")[0][0]["prompt"][-1]["content"] == "7"


@pytest.mark.parametrize("asked", ["question", "query", "instruction"])
@pytest.mark.parametrize("name", ["context", "passage", "document", "Context"])
@pytest.mark.parametrize("answer", [{"answer": "A"}, {"response": "A"}])
def test_grpo_shows_the_text_of_an_instruction_or_a_query(asked, name, answer):
    g = _grpo_module()
    rows = _dataset(
        [
            {asked: " Who won?", name: "A beat B.\n", **answer},
            {asked: "A beat B.\nWho won?", name: "A beat B.", **answer},
            {asked: "Who won?", name: None, **answer},
        ]
    )
    train, selector, answer_col = g.build_prompt_dataset(rows)
    assert selector == (name, asked)
    prompts = [p[-1]["content"] for p in train["prompt"]]
    assert prompts == ["A beat B.\n\nWho won?", "A beat B.\nWho won?", "Who won?"]
    assert g.build_prompt_dataset(rows.select([0]), selector, answer_col)[0][0] == train[0]
    told = rows.add_column("system", ["Read: A beat B."] * 3)
    prompts = g.build_prompt_dataset(told)[0]["prompt"]
    assert [p[-1]["content"] for p in prompts] == ["Who won?", "A beat B.\nWho won?", "Who won?"]


@pytest.mark.parametrize(
    "cells", [["family", "travel"], ["public health", "art"], ["a_1", "a_2"], ["http://a.b/c"]]
)
def test_grpo_leaves_ids_links_and_topics_out_of_the_prompt(cells):
    rows = [{"context": cell, "question": "Who?", "answer": "A"} for cell in cells * 3]
    train, selector, _ = _grpo_module().build_prompt_dataset(_dataset(rows))
    assert selector == "question" and train[0]["prompt"][-1]["content"] == "Who?"
    both = _dataset(rows).add_column("passage", ["A text to read."] * len(rows))
    assert _grpo_module().build_prompt_dataset(both)[1] == ("passage", "question")
    rows.append({"context": "A text to read.", "question": "Who?", "answer": "A"})
    assert _grpo_module().build_prompt_dataset(_dataset(rows))[1] == ("context", "question")


def _task(text, number, answer):
    return {"context": text, "question": f"Compute {number}", "answer": str(answer)}


def test_grpo_keeps_a_short_text_that_changes_the_answer():
    tasks = [_task(t, n, k * n) for n in (7, 8) for t, k in (("Double", 2), ("Triple", 3))]
    train, selector, _ = _grpo_module().build_prompt_dataset(_dataset(tasks * 3))
    assert selector == ("context", "question")
    prompts = [p[-1]["content"] for p in train["prompt"][:2]]
    assert prompts == ["Double\n\nCompute 7", "Triple\n\nCompute 7"]
    # A yes or no comes back beside other texts.
    facts = [("Alice won", "yes"), ("Betty won", "no"), ("Carl won", "no")]
    rows = [{"context": c, "question": "Did Alice win?", "answer": a} for c, a in facts * 3]
    assert _grpo_module().build_prompt_dataset(_dataset(rows))[1] == ("context", "question")


@pytest.mark.parametrize(
    "rows",
    [
        # The same answers under both topics, few questions that come back, answers that vary by themselves.
        [_task(t, n, n) for n in range(4) for t in ("family", "travel")],
        [_task(t, n, n) for n, t in enumerate(["family", "travel"] * 6)]
        + [_task("family", 50, 1), _task("travel", 50, 2)],
        [_task(t, 1, a) for t in ("family", "travel") for a in (1, 2, 3)],
        # Every row has its own answer, as after "Summarize".
        [_task(("family", "travel")[i % 2], 1, i) for i in range(20)],
        # Ids are never read, also when a few are words.
        [_task(f"id_{i}", 1, i) for i in range(6)],
        [_task(f"id_{i}" if i % 4 else "none", i // 4, i) for i in range(16)],
    ],
    ids = ["same answers", "few questions", "varied answers", "own answers", "ids", "mixed ids"],
)
def test_grpo_still_leaves_topics_out_when_questions_come_back(rows):
    assert _grpo_module().build_prompt_dataset(_dataset(rows))[1] == "question"


def test_grpo_prefers_a_real_text_to_a_topic_that_changes_the_answer():
    rows = [_task(t, n, k * n) for n in (7, 8) for t, k in (("family", 2), ("travel", 3))] * 3
    rows = [{**row, "article": f"Report {i} is long."} for i, row in enumerate(rows)]
    assert _grpo_module().build_prompt_dataset(_dataset(rows))[1] == ("article", "question")
    both = [{**row, "passage": row["article"]} for row in rows]
    assert _grpo_module().build_prompt_dataset(_dataset(both))[1] == "question"


def test_grpo_reads_a_stream_of_short_texts_only_so_far():
    from datasets import IterableDataset

    read = []

    def rows():
        for i in range(30_000):
            read.append(i)
            text, factor = (("Double", 2), ("Triple", 3))[i % 2]
            yield {**_task(text, i // 2 % 50, 0), "answer": [i // 2 % 50 * factor + 1]}

    stream = IterableDataset.from_generator(rows)
    stream = stream.cast(stream._resolve_features().features)
    read.clear()
    assert _grpo_module().reading_column(stream, ("question", "answer")) == "context"
    assert len(read) <= 20_200


@pytest.mark.parametrize("head, shown", [(None, True), ("", True), ("family", False)])
def test_grpo_finds_a_text_after_many_empty_rows(head, shown):
    cells = [head] * 10_100 + ["A beat B."]
    rows = {"question": ["Who won?"] * len(cells), "answer": ["A"] * len(cells), "context": cells}
    dataset = pytest.importorskip("datasets").Dataset.from_dict(rows)
    selector = _grpo_module().build_prompt_dataset(dataset, columns_only = True)[1]
    assert selector == (("context", "question") if shown else "question")


def test_prepare_grpo_dataset_maps_the_eval_split_like_train():
    datasets = pytest.importorskip("datasets")
    host = _prepare_harness()
    info, eval_mapped = host._prepare_grpo_dataset(
        datasets.Dataset.from_list(_qa_rows(10)),
        _grpo(),
        eval_dataset = datasets.Dataset.from_list(_qa_rows(300, prefix = "e")),
    )
    assert len(info["dataset"]) == 10
    # Capped: every eval prompt is sampled num_generations times.
    assert len(eval_mapped) == _grpo_module().GRPO_EVAL_MAX_PROMPTS
    assert eval_mapped[0]["prompt"][-1]["content"].startswith("e0")
    assert set(eval_mapped.column_names) == set(info["dataset"].column_names)


def test_prepare_grpo_dataset_eval_conversations_keep_the_last_assistant_answer():
    datasets = pytest.importorskip("datasets")
    host = _prepare_harness()

    def rows(n):
        return [
            {
                "messages": [
                    {"role": "user", "content": f"q{i}"},
                    {"role": "assistant", "content": f"a{i}"},
                ]
            }
            for i in range(n)
        ]

    info, eval_mapped = host._prepare_grpo_dataset(
        datasets.Dataset.from_list(rows(10)),
        {"rewards": [{"type": "exact_match"}]},
        eval_dataset = datasets.Dataset.from_list(rows(4)),
    )
    assert info["dataset"][0]["answer"] == "a0"
    assert [row["answer"] for row in eval_mapped] == ["a0", "a1", "a2", "a3"]


def test_prepare_grpo_dataset_preserves_mixed_chat_fields():
    standard = {
        "messages": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "1"}]
    }
    alternate = {
        "messages": [
            {"from": "human", "value": "B"},
            {"from": "gpt", "value": "2"},
            {"from": "human", "value": "Double that"},
            {"from": "gpt", "value": "4"},
        ]
    }
    info, evaluation = _prepare_harness()._prepare_grpo_dataset(
        _dataset([standard, alternate]),
        {"rewards": [{"type": "numeric_match"}]},
        eval_dataset = _dataset([alternate, standard]),
    )
    expected = {
        "prompt": [
            {"role": "user", "content": "B"},
            {"role": "assistant", "content": "2"},
            {"role": "user", "content": "Double that"},
        ],
        "answer": "4",
    }
    assert info["dataset"][1] == evaluation[0] == expected
    assert (
        info["dataset"][0]
        == evaluation[1]
        == {
            "prompt": [{"role": "user", "content": "A"}],
            "answer": "1",
        }
    )
    empty = [{"role": "user", "content": "", "value": "ignored"}]
    assert _grpo_module()._messages(empty)[0]["content"] == ""


@pytest.mark.parametrize("explicit_answer", [False, True])
def test_prepare_grpo_dataset_preserves_history_reasoning(explicit_answer):
    jinja = pytest.importorskip("jinja2")
    source = _BACKEND.parent.parent / "unsloth" / "chat_templates.py"
    tree = ast.parse(source.read_text(encoding = "utf-8"))
    template = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(target, "id", None) == "qwen3_template" for target in node.targets)
    )
    render = jinja.Environment(trim_blocks = True, lstrip_blocks = True).from_string(template).render
    history = [
        {"role": "user", "content": "What is 17 times 23?"},
        {
            "role": "assistant",
            "content": '<tool_call>{"name":"calculator","arguments":{"expression":"17*23"}}</tool_call>',
            "reasoning_content": "Check the product with the calculator.",
        },
        {"role": "tool", "content": "391"},
    ]
    final = {
        "role": "assistant",
        "content": "391",
        "reasoning_content": "The calculator returned 391.",
    }
    plain = [{"role": "user", "content": "2+2?"}]
    if explicit_answer:
        plain_row = {"prompt": plain, "answer": "4"}
        reasoning_row = {"prompt": history, "answer": "391"}
    else:
        plain_row = {"messages": plain + [{"role": "assistant", "content": "4"}]}
        reasoning_row = {"messages": history + [final]}
    info, evaluation = _prepare_harness()._prepare_grpo_dataset(
        _dataset([plain_row] * 1000 + [reasoning_row]),
        {"rewards": [{"type": "numeric_match"}]},
        eval_dataset = _dataset([reasoning_row, plain_row]),
    )
    expected = render(messages = history, add_generation_prompt = True, tools = [])
    assert history[1]["reasoning_content"] in expected
    for row in (info["dataset"][-1], evaluation[0]):
        assert render(messages = row["prompt"], add_generation_prompt = True, tools = []) == expected
        assert row["answer"] == "391"
    assert info["dataset"][0]["prompt"][0].get("reasoning_content") is None
    assert evaluation[1]["answer"] == "4"


def test_prepare_grpo_dataset_reads_late_reasoning_from_json(tmp_path):
    datasets = pytest.importorskip("datasets")
    question = {"role": "user", "content": "2+2?"}
    answer = {"role": "assistant", "content": "4"}
    history = {"role": "assistant", "content": "Which base?", "thinking": "Ask first."}
    rows = [{"messages": [question, answer]}] * 1000
    rows.append({"messages": [question, history, {"role": "user", "content": "Ten."}, answer]})
    path = tmp_path / "chat.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding = "utf-8")
    dataset = datasets.load_dataset(
        "json", data_files = str(path), split = "train", cache_dir = str(tmp_path / "cache")
    )
    info, _ = _prepare_harness()._prepare_grpo_dataset(
        dataset, {"rewards": [{"type": "numeric_match"}]}
    )
    last = info["dataset"][-1]
    assert last["prompt"][1] == {**history, "reasoning_content": "Ask first."}
    assert last["answer"] == "4"


def _tool_chat(
    name = "add",
    arguments = '{"a": 2}',
    result = "4",
):
    """A chat whose history holds a tool call and its result; the last assistant turn is the answer."""
    call = {"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}
    return [
        {"role": "user", "content": "Use the tool."},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": result, "tool_call_id": "call_1", "name": name},
        {"role": "assistant", "content": "4"},
    ]


def _as_dataset(rows, source, tmp_path):
    datasets = pytest.importorskip("datasets")
    if source == "memory":
        return datasets.Dataset.from_list(rows)
    path = tmp_path / "chat.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding = "utf-8")
    return datasets.load_dataset(
        "json", data_files = str(path), split = "train", cache_dir = str(tmp_path / "cache")
    )


@pytest.mark.parametrize("source", ["memory", "json"])
def test_grpo_prompts_keep_tool_calls_and_results(source, tmp_path):
    plain = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]
    chat = _tool_chat()
    dataset = _as_dataset([{"messages": plain}] * 1000 + [{"messages": chat}], source, tmp_path)
    mapped = _grpo_module().build_prompt_dataset(dataset, rewards = [{"type": "numeric_match"}])[0]
    _, call, result = mapped[-1]["prompt"]
    assert call["tool_calls"] == chat[1]["tool_calls"]
    assert {k: result[k] for k in chat[2]} == chat[2]
    assert mapped[-1]["answer"] == "4"


@pytest.mark.parametrize("source", ["memory", "json"])
@pytest.mark.parametrize("extra", [{"tool_calls": None}, {"tool_calls": []}, {"name": "Ann"}])
def test_grpo_rows_without_tool_calls_stay_the_same(source, extra, tmp_path):
    question = {"role": "user", "content": 'Say "tool_calls".', **extra}
    rows = [{"messages": [question, {"role": "assistant", "content": "4"}]}]
    mapped = _grpo_module().build_prompt_dataset(
        _as_dataset(rows, source, tmp_path), rewards = [{"type": "numeric_match"}]
    )[0]
    turn = {
        k: v for k, v in mapped[0]["prompt"][0].items() if "reason" not in k and k != "thinking"
    }
    assert turn == {"role": "user", "content": question["content"]}


def test_a_grpo_prompt_with_only_a_tool_call_and_result_is_not_empty():
    chat = [{**turn, "content": ""} for turn in _tool_chat()[:3]]
    assert len(_grpo_module().prompt_messages(chat, None)) == 3


def _strict_template(turns):
    """As Mistral's templates: a result needs the nine-character id of a call shown before it."""
    text, ids = "", []
    for turn in turns:
        for call in turn.get("tool_calls") or []:
            assert len(call["id"]) == 9
            ids.append(call["id"])
            text += f"{call['function']['name']} {json.dumps(call['function']['arguments'])} "
        assert turn["role"] != "tool" or turn["tool_call_id"] in ids
        text += turn["content"] + " "
    return text


@pytest.mark.parametrize("tools_in", ["train", "eval"])
def test_train_grpo_renders_tool_calls_for_the_filter_and_the_rollouts(
    monkeypatch, tmp_path, tools_in
):
    host, plain, recorded, finalized = _grpo_trainer_harness(monkeypatch, tmp_path)

    def apply_chat_template(
        conversation,
        tokenize = False,
        add_generation_prompt = False,
    ):
        if isinstance(conversation[0], list):
            return [_strict_template(turns) for turns in conversation]
        return _strict_template(conversation)

    host.tokenizer.apply_chat_template = apply_chat_template
    rows = [{"messages": _tool_chat(name)} for name in ("add", "subtract")]
    tools = _grpo_module().build_prompt_dataset(
        _dataset(rows), rewards = [{"type": "numeric_match"}]
    )[0]
    train, evaluation = (tools, plain) if tools_in == "train" else (plain, tools)
    trainer = sys.modules["trl"].GRPOTrainer

    def rollout(self, resume_from_checkpoint = None):
        render = recorded["trainer"]["processing_class"].apply_chat_template
        prompts = recorded["trainer"][f"{tools_in}_dataset"]["prompt"][:]
        recorded["batch"] = render(conversation = prompts, add_generation_prompt = True)  # TRL 1.x
        recorded["single"] = [render(prompt, add_generation_prompt = True) for prompt in prompts]

    monkeypatch.setattr(trainer, "train", rollout)
    host._train_grpo(
        {"dataset": train},
        grpo = _request().grpo.model_dump(),
        output_dir = str(tmp_path),
        batch_size = 4,
        gradient_accumulation_steps = 1,
        max_steps = 1,
        max_seq_length = 1024,
        eval_dataset = evaluation,
        eval_steps = 1,
    )
    assert finalized, host.progress[-1]
    assert recorded["batch"] == recorded["single"]
    first, second = recorded["batch"]
    assert "add" in first and "subtract" in second and '"a": 2' in first
    assert host.tokenizer.apply_chat_template is apply_chat_template


def test_prepare_grpo_dataset_holds_out_train_prompts_when_asked():
    datasets = pytest.importorskip("datasets")
    host = _prepare_harness()
    info, eval_mapped = host._prepare_grpo_dataset(
        datasets.Dataset.from_list(_qa_rows(400)), _grpo(), split_for_eval = True
    )
    assert eval_mapped is not None and 0 < len(eval_mapped) <= _grpo_module().GRPO_EVAL_MAX_PROMPTS
    assert len(info["dataset"]) + len(eval_mapped) == 400
    held_out = {row["prompt"][-1]["content"] for row in eval_mapped}
    assert not held_out & {row["prompt"][-1]["content"] for row in info["dataset"]}


def _split_grpo(rows, eval_dataset = None):
    host = _prepare_harness()
    info, evaluation = host._prepare_grpo_dataset(
        _dataset(rows), _grpo(), eval_dataset = eval_dataset, split_for_eval = eval_dataset is None
    )
    warnings = [p["warning"] for p in host.progress if "warning" in p]
    return list(info["dataset"]), None if evaluation is None else list(evaluation), warnings


def _problems(rows):
    return {json.dumps([row["prompt"], row.get("tools")]) for row in rows}


def test_a_problem_with_several_solutions_is_either_trained_on_or_evaluated():
    # Every fourth problem has two or three rows, each with another answer.
    rows = [
        {"question": f"q{i}", "answer": f"#### {k}"}
        for i in range(1000)
        for k in range(1 if i % 4 else 2 + i % 3)
    ]
    random.Random(0).shuffle(rows)
    train, evaluation, warnings = _split_grpo(rows)
    assert len(evaluation) == _grpo_module().GRPO_EVAL_MAX_PROMPTS
    assert not _problems(train) & _problems(evaluation)
    from core.training.eval_dataset import split_dataset_for_evaluation

    before, _ = split_dataset_for_evaluation(_dataset(rows))
    evaluated = {row["prompt"][-1]["content"] for row in evaluation}
    # Only the evaluated problems' other rows are gone, and the rest keeps its order.
    kept = [
        (row["question"], row["answer"][5:]) for row in before if row["question"] not in evaluated
    ]
    assert [(row["prompt"][-1]["content"], row["answer"].split()[-1]) for row in train] == kept
    assert 0 < len(before) - len(train) <= len(rows) // 20
    assert [
        w
        for w in warnings
        if w.startswith(f"Left {len(before) - len(train)} of {len(rows):,} rows out")
    ]


def test_a_split_without_repeats_is_the_same_as_before():
    from core.training.eval_dataset import split_dataset_for_evaluation

    train, evaluation, warnings = _split_grpo(_qa_rows(3000))
    before, held = split_dataset_for_evaluation(_dataset(_qa_rows(3000)))
    questions = lambda rows: [row["prompt"][-1]["content"] for row in rows]
    assert questions(train) == before["question"][:]
    assert questions(evaluation) == held["question"][:64]
    assert not warnings


def test_problems_with_too_many_rows_stay_in_training():
    # A twentieth of 2,000 rows is held out; giving up the 1,500 copies of q0 for that would cost the training.
    rows = _qa_rows(500) + [{"question": "q0", "answer": str(i)} for i in range(1500)]
    train, evaluation, _ = _split_grpo(rows)
    assert not _problems(train) & _problems(evaluation) and len(evaluation) > 10
    assert sum(row["prompt"][-1]["content"] == "q0" for row in train) > 1300

    # One problem only: nothing can be held out, so no row is lost and the run says why it has no evaluation.
    rows = [{"question": "same", "answer": str(i)} for i in range(48)]
    train, evaluation, warnings = _split_grpo(rows)
    assert len(train) == 48 and evaluation is None
    assert [w for w in warnings if "no evaluation" in w and "separate evaluation file" in w]


@pytest.mark.parametrize("problems", [1, 2, 4, 7, 16])
def test_a_small_dataset_keeps_half_of_its_training_rows(problems):
    # 16 of 32 rows are held out, so the 16 others could all repeat them.
    train, evaluation, _ = _split_grpo(
        [{"question": f"q{i % problems}", "answer": str(i)} for i in range(32)]
    )
    assert len(train) >= 8
    assert not _problems(train) & _problems(evaluation or [])


def test_an_evaluation_file_of_the_user_is_not_changed():
    rows = [{"question": f"q{i % 50}", "answer": "4"} for i in range(200)]
    train, evaluation, warnings = _split_grpo(rows, eval_dataset = _dataset(rows[:20]))
    assert len(train) == 200 and len(evaluation) == 20 and not warnings


def test_problems_are_compared_as_whole_chats():
    def chat(*texts, system = None):
        turns = [{"role": "system", "content": system}] if system else []
        return turns + [
            {"role": ("user", "assistant")[i % 2], "content": text} for i, text in enumerate(texts)
        ]

    # The same last turn after different chats, or under another system prompt, is another problem.
    different = [chat(f"topic {i}", "ok", "and why?") for i in range(300)]
    different += [chat("and why?", system = f"schema {i}") for i in range(300)]
    train, evaluation, warnings = _split_grpo([{"prompt": p, "answer": "4"} for p in different])
    assert len(train) == 570 and len(evaluation) == 30 and not warnings
    train, evaluation, warnings = _split_grpo(
        [{"prompt": p, "answer": str(k)} for p in different for k in range(2)]
    )
    assert not _problems(train) & _problems(evaluation) and len(evaluation) > 50 and warnings


def test_prepare_grpo_dataset_without_evaluation_returns_no_eval():
    datasets = pytest.importorskip("datasets")
    host = _prepare_harness()
    info, eval_mapped = host._prepare_grpo_dataset(
        datasets.Dataset.from_list(_qa_rows(400)), _grpo()
    )
    assert eval_mapped is None and len(info["dataset"]) == 400


def test_prepare_grpo_dataset_warns_on_an_unusable_eval_split():
    datasets = pytest.importorskip("datasets")
    host = _prepare_harness()
    info, eval_mapped = host._prepare_grpo_dataset(
        datasets.Dataset.from_list(_qa_rows(10)),
        _grpo(),
        eval_dataset = datasets.Dataset.from_list([{"other": "x"}] * 4),
    )
    assert eval_mapped is None and len(info["dataset"]) == 10
    assert any("no evaluation" in str(p.get("warning")) for p in host.progress)


def test_eval_record_merges_into_the_trained_steps_rl_history(monkeypatch):
    import core.training.training as tr
    from storage import studio_db

    monkeypatch.setattr(tr, "account_is_retired", lambda: False)
    monkeypatch.setattr(studio_db, "insert_metrics_with_progress", lambda *a, **k: None)
    backend = tr.TrainingBackend()
    monkeypatch.setattr(backend, "_start_stop_watchdog", lambda *a, **k: None)
    backend.current_job_id = "job-eval"
    backend._db_run_created = True
    backend._db_total_steps_set = True
    backend._db_config = {"model_name": "m", "hf_dataset": "d"}
    base = {"type": "progress", "epoch": 0.1, "learning_rate": 5e-6, "total_steps": 4}
    backend._handle_event({**base, "step": 2, "loss": 0.0, "rl_metrics": {"reward": 0.25}})
    backend._handle_event(
        {**base, "step": 2, "eval_loss": 0.01, "rl_metrics": {"eval_reward": 0.5}}
    )
    backend._handle_event({**base, "step": 3, "loss": 0.0, "rl_metrics": {"reward": 0.75}})
    assert backend.rl_metric_history == [
        {"step": 2, "reward": 0.25, "eval_reward": 0.5},
        {"step": 3, "reward": 0.75},
    ]


def test_grpo_eval_batch_matches_a_training_generation_round(monkeypatch, tmp_path):
    host, dataset, recorded, _ = _grpo_trainer_harness(monkeypatch, tmp_path)
    datasets = pytest.importorskip("datasets")
    host._train_grpo(
        {"dataset": dataset},
        grpo = _request().grpo.model_dump(),
        output_dir = str(tmp_path),
        batch_size = 4,
        gradient_accumulation_steps = 2,
        max_steps = 1,
        eval_dataset = datasets.Dataset.from_list(_eval_rows(4)),
        eval_steps = 1,
    )
    assert recorded["config"]["per_device_eval_batch_size"] == 8
    assert recorded["trainer"]["args"]._unsloth_eval_batch_is_chosen is False
