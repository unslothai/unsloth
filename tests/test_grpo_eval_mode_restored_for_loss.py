# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parent))

from _rl_source import load_rl_wrapper  # noqa: E402


RL_REPLACEMENTS_PATH = (
    Path(__file__).resolve().parents[1] / "unsloth" / "models" / "rl_replacements.py"
)
HELPER_NAME = "_unsloth_grpo_accumulation_steps"
WRAPPER_NAME = "_wrap_grpo_generate_and_score"


def _load_divisor_helper():
    tree = ast.parse(RL_REPLACEMENTS_PATH.read_text(encoding = "utf-8"))
    found = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == HELPER_NAME
    ]
    assert len(found) == 1, f"expected one module-level def {HELPER_NAME}, found {len(found)}"
    namespace: dict = {}
    exec(
        compile(ast.Module(body = found, type_ignores = []), str(RL_REPLACEMENTS_PATH), "exec"),
        namespace,
    )
    return namespace[HELPER_NAME]


def _load_generate_wrapper():
    helpers = ("_park_optimizer_enabled", "_start_rollout_parking", "_end_rollout_parking")
    return load_rl_wrapper((*helpers, WRAPPER_NAME))[WRAPPER_NAME]


@pytest.fixture(autouse = True)
def put_back(monkeypatch):
    calls = []
    helpers = types.SimpleNamespace(
        padding_sides = lambda model: "sides", put_back_padding_sides = calls.append
    )
    monkeypatch.setitem(sys.modules, "unsloth.models._utils", helpers)
    return calls


class _Model:
    def __init__(self, training):
        self.training = training
        self.calls = []
        self.gradient_checkpointing = True

    def for_training(self, use_gradient_checkpointing = True):
        self.gradient_checkpointing = use_gradient_checkpointing
        self.calls.append("for_training")
        self.training = True

    def eval(self):
        self.calls.append("eval")
        self.training = False

    def for_inference(self):
        self.gradient_checkpointing = False
        self.calls.append("for_inference")
        self.training = False


class _Trainer:
    current_gradient_accumulation_steps = 4

    def __init__(
        self,
        training,
        raises = False,
    ):
        self.model = _Model(training)
        self.raises = raises

    def _generate_and_score_completions(self, *args, **kwargs):
        # Mirrors the injection at rl_replacements.py: unconditional, eval batches included.
        self.model.for_training(use_gradient_checkpointing = True)
        if self.raises:
            raise RuntimeError("generation blew up")
        return "completions"


def _wrapped_trainer_cls(**kwargs):
    cls = type("Wrapped", (_Trainer,), {})
    _load_generate_wrapper()(cls)
    return cls(**kwargs)


def test_eval_mode_survives_generation_so_the_divisor_is_one(put_back):
    trainer = _wrapped_trainer_cls(training = False)
    trainer._generate_and_score_completions()
    assert trainer.model.training is False, "generation left the model in training mode"
    assert _load_divisor_helper()(trainer) == 1
    assert put_back == ["sides"]


def test_training_mode_survives_generation_so_the_window_is_kept(put_back):
    trainer = _wrapped_trainer_cls(training = True)
    trainer._generate_and_score_completions()
    assert trainer.model.training is True
    assert _load_divisor_helper()(trainer) == 4
    assert put_back == []


def test_generation_really_does_flip_the_flag_midway():
    trainer = _wrapped_trainer_cls(training = False)
    trainer._generate_and_score_completions()
    assert "for_training" in trainer.model.calls
    assert trainer.model.training is False
    assert trainer.model.gradient_checkpointing is True


def test_eval_mode_is_restored_even_when_generation_raises(put_back):
    trainer = _wrapped_trainer_cls(training = False, raises = True)
    with pytest.raises(RuntimeError):
        trainer._generate_and_score_completions()
    assert trainer.model.training is False
    assert _load_divisor_helper()(trainer) == 1
    assert put_back == ["sides"]


def test_wrapping_twice_does_not_stack():
    cls = type("Twice", (_Trainer,), {})
    wrap = _load_generate_wrapper()
    wrap(cls)
    first = cls._generate_and_score_completions
    wrap(cls)
    assert cls._generate_and_score_completions is first
    assert getattr(first, "_unsloth_restore_training_wrapped", False) is True


def test_a_trainer_without_the_method_is_left_alone():
    cls = type("Bare", (), {})
    _load_generate_wrapper()(cls)
    assert not hasattr(cls, "_generate_and_score_completions")


@pytest.mark.parametrize("mode", ["train", "eval"])
@pytest.mark.parametrize(
    "setup, in_config, expected",
    [
        ("unsloth", True, "unsloth"),
        (True, True, True),
        (False, True, True),
        (False, False, False),
    ],
)
def test_checkpointing_and_dropout_of_the_old_scores(mode, setup, in_config, expected):
    # The old scores are computed right after this switch and compared with a loss in eval mode.
    tree = ast.parse(RL_REPLACEMENTS_PATH.read_text(encoding = "utf-8"))
    texts = [
        node.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        and "self.model.for_training(" in node.value.value
    ]
    assert len(texts) == 1
    (switch,) = [
        node
        for node in ast.parse("if True:" + texts[0]).body[0].body
        if isinstance(node, ast.If) and "for_training" in ast.unparse(node.test)
    ]
    trainer = _Trainer(training = mode == "train")
    trainer.args = SimpleNamespace(gradient_checkpointing = in_config)
    trainer.model._unsloth_gradient_checkpointing = setup
    exec(ast.unparse(switch), {"self": trainer, "mode": mode})
    assert "for_training" in trainer.model.calls
    assert trainer.model.training is (mode == "train")
    assert trainer.model.gradient_checkpointing == expected
