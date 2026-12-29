# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""GRPO reward rewrite: TRL VLM tool-image branch (no prompts_text) and TRL 1.15 (no completions_text)."""

from __future__ import annotations

import ast
import os
import textwrap

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SOURCE = os.path.join(REPO_ROOT, "unsloth", "models", "rl_replacements.py")


def _replacement():
    tree = ast.parse(open(SOURCE, encoding = "utf-8").read())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "replacement_string" for t in node.targets)
            and isinstance(node.value, ast.Constant)
            and "_calculate_rewards(inputs, prompts_text" in node.value.value
        ):
            return node.value.value
    raise AssertionError("reward replacement not found")


class _Proc:
    def batch_decode(
        self,
        ids,
        skip_special_tokens = True,
    ):
        return [f"decoded:{i}" for i in ids]


class _Self:
    processing_class = _Proc()
    reward_funcs = []

    def _calculate_rewards(self, inputs, prompts, completions, completion_ids_list):
        return prompts, completions


def _run(body_prefix):
    src = (
        "def f(self, inputs, prompts, completions, completion_ids, completion_ids_list, images):\n"
        + textwrap.indent(textwrap.dedent(body_prefix), "    ")
        + textwrap.indent(textwrap.dedent(_replacement()), "    ")
        + "\n    return rewards_per_func\n"
    )
    ns = {}
    exec(src, ns)
    return ns["f"]


def test_vision_prompts_get_text_trl_113():
    f = _run("prompts_text = ['p']\ncompletions_text = ['c']\n")
    assert f(_Self(), [], ["msgs"], ["cmsgs"], [1], [[1]], [["img"]]) == (["p"], ["c"])


def test_vision_prompts_get_text_trl_115_without_completions_text():
    f = _run("prompts_text = ['p']\n")
    assert f(_Self(), [], ["msgs"], ["cmsgs"], [7], [[7]], [["img"]]) == (["p"], ["decoded:7"])


def test_tool_image_branch_keeps_messages():
    f = _run("pass\n")
    assert f(_Self(), [], ["msgs"], ["cmsgs"], [7], [[7]], [["tool_img"]]) == (["msgs"], ["cmsgs"])


def test_text_only_keeps_messages():
    f = _run("prompts_text = ['p']\n")
    assert f(_Self(), [], ["msgs"], ["cmsgs"], [7], [[7]], None) == (["msgs"], ["cmsgs"])


def _real_trainer(reward_funcs):
    """TRL's `_calculate_rewards` with our edit, on a trainer that has only what it reads."""
    import contextlib
    import inspect
    import types

    import torch
    from trl.trainer import grpo_trainer as trl_grpo
    from unsloth.models.rl_replacements import grpo_trainer_trl_rewards_read_messages as edit

    method = inspect.unwrap(trl_grpo.GRPOTrainer._calculate_rewards)
    source = textwrap.dedent(inspect.getsource(method))
    if "_unsloth_messages" not in source:  # importing unsloth may have patched the trainer already
        source = edit("_calculate_rewards", source)
    ns = {
        **method.__globals__,
        "torch": torch,
        "gather": lambda x: x,
        "_unsloth_rollout_share": lambda trainer, x: x,
        "profiling_context": lambda *a: contextlib.nullcontext(),
        "profiling_decorator": lambda f: f,
        "__class__": trl_grpo.GRPOTrainer,
    }
    exec(source, ns)
    trainer = types.SimpleNamespace(
        accelerator = types.SimpleNamespace(device = torch.device("cpu"), is_main_process = False),
        processing_class = _Proc(),
        reward_funcs = reward_funcs,
        reward_processing_classes = [None] * len(reward_funcs),
        reward_func_names = [f.__name__ for f in reward_funcs],
        state = None,
        environments = None,
        _log_completion_extra = None,
        _log_metric = None,
    )
    trainer._calculate_rewards = types.MethodType(ns["_calculate_rewards"], trainer)
    return trainer


@pytest.mark.parametrize("trl_first", [None, True, False])
def test_trl_rewards_read_messages_and_user_rewards_read_text(trl_first):
    import trl
    from packaging.version import Version
    from trl.rewards import think_format_reward

    if Version(trl.__version__) < Version("0.24.0"):
        pytest.skip("GRPO hands messages to every reward before TRL 0.24")
    seen = []

    def text_reward(prompts, completions, **kwargs):
        seen.append((prompts, completions))
        return [float(len(c)) for c in completions]

    rewards = [think_format_reward]
    if trl_first is not None:
        rewards.insert(int(trl_first), text_reward)
    messages = [[{"role": "assistant", "content": c}] for c in ("<think>a</think>b", "b")]
    prompts = [[{"role": "user", "content": "q"}]] * 2
    f = _run("prompts_text = ['p', 'p']\ncompletions_text = ['cc', 'ccc']\n")
    args = (
        [{"prompt": p} for p in prompts],
        prompts,
        messages,
        [[1], [2]],
        [[1], [2]],
        [["img"], ["img"]],
    )
    scores = f(_real_trainer(rewards), *args)
    assert scores[:, rewards.index(think_format_reward)].tolist() == [1.0, 0.0]
    if trl_first is not None:
        assert scores[:, rewards.index(text_reward)].tolist() == [2.0, 3.0]
        assert seen == [(["p", "p"], ["cc", "ccc"])]
