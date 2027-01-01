# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""GRPO reward rewrite: tool images, TRL 1.15 (no completions_text) and TRL 1.21 (no prompts_text)."""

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


def test_vision_prompts_get_text_trl_121_without_prompts_text():
    f = _run("prompt_ids = [3]\n")
    out = f(_Self(), [], ["msgs"], ["cmsgs"], [7], [[7]], [["img"]])
    assert out == (["decoded:3"], ["decoded:7"])


def test_tool_image_branch_keeps_messages():
    f = _run("pass\n")
    trainer = _Self()
    trainer.tools = [len]
    assert f(trainer, [], ["msgs"], ["cmsgs"], [7], [[7]], [["tool_img"]]) == (["msgs"], ["cmsgs"])


def test_tools_with_pictures_only_in_the_prompt_keep_messages():
    f = _run("prompts_text = ['p']\n")
    trainer = _Self()
    trainer.tools = [len]
    assert f(trainer, [], ["msgs"], ["cmsgs"], [7], [[7]], [["img"]]) == (["msgs"], ["cmsgs"])


def test_text_only_keeps_messages():
    f = _run("prompts_text = ['p']\n")
    assert f(_Self(), [], ["msgs"], ["cmsgs"], [7], [[7]], None) == (["msgs"], ["cmsgs"])


def _real_trainer(reward_funcs):
    """TRL's `_calculate_rewards` with our edit, on a trainer that has only what it reads."""
    import contextlib
    import types

    import torch
    from trl.trainer import grpo_trainer as trl_grpo
    from unsloth.models import rl_replacements

    # From TRL's file: an earlier test may have put our trainer, from a generated file, in TRL's place.
    with open(trl_grpo.__file__, encoding = "utf-8") as fh:
        text = fh.read()
    trainer_class = next(
        n for n in ast.parse(text).body if getattr(n, "name", None) == "GRPOTrainer"
    )
    method = next(n for n in trainer_class.body if getattr(n, "name", None) == "_calculate_rewards")
    first = min(n.lineno for n in (method, *method.decorator_list))
    source = textwrap.dedent("\n".join(text.split("\n")[first - 1 : method.end_lineno]))
    source = rl_replacements.grpo_trainer_trl_rewards_read_messages("_calculate_rewards", source)
    ns = {
        **vars(trl_grpo),
        "torch": torch,
        "_unsloth_reward_completions": rl_replacements._unsloth_reward_completions,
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


@pytest.fixture
def think_format_reward():
    trl = pytest.importorskip("trl")
    from packaging.version import Version
    from trl.rewards import think_format_reward

    if Version(trl.__version__) < Version("0.24.0"):
        pytest.skip(reason = "GRPO hands messages to every reward before TRL 0.24")
    return think_format_reward


MESSAGES = [[{"role": "assistant", "content": c}] for c in ("<think>a</think>b", "b")]


def _score(trainer, images = (["img"], ["img"])):
    prompts = [[{"role": "user", "content": "q"}]] * 2
    f = _run("prompts_text = ['p', 'p']\ncompletions_text = ['cc', 'ccc']\n")
    inputs = [{"prompt": p} for p in prompts]
    return f(trainer, inputs, prompts, MESSAGES, [[1], [2]], [[1], [2]], images)


def _recorder(seen):
    def text_reward(prompts, completions, **kwargs):
        seen.append(completions)
        return [float(len(c)) for c in completions]

    return text_reward


@pytest.mark.parametrize("trl_first", [None, True, False])
def test_trl_rewards_read_messages_and_user_rewards_read_text(think_format_reward, trl_first):
    seen = []
    text_reward = _recorder(seen)
    rewards = [think_format_reward]
    if trl_first is not None:
        rewards.insert(int(trl_first), text_reward)
    trainer = _real_trainer(rewards)
    scores = _score(trainer)
    assert scores[:, rewards.index(think_format_reward)].tolist() == [1.0, 0.0]
    if trl_first is not None:
        assert scores[:, rewards.index(text_reward)].tolist() == [2.0, 3.0]
        assert seen == [["cc", "ccc"]]
    assert trainer._unsloth_reward_messages is None


def test_a_partial_reads_what_its_function_reads(think_format_reward):
    from functools import partial

    seen = []
    trainer = _real_trainer([think_format_reward, _recorder(seen)])
    trainer.reward_funcs = [partial(partial(f)) for f in trainer.reward_funcs]
    assert _score(trainer).tolist() == [[1.0, 2.0], [0.0, 3.0]]
    assert seen == [["cc", "ccc"]]


def test_similar_module_name_reads_text(think_format_reward):
    seen = []
    own = _recorder(seen)
    own.__module__ = "trl.rewards_of_mine"
    _score(_real_trainer([think_format_reward, own]))
    assert seen == [["cc", "ccc"]]


def test_text_only_rewards_all_read_messages(think_format_reward):
    seen = []
    trainer = _real_trainer([think_format_reward, _recorder(seen)])
    assert _score(trainer, images = None)[:, 0].tolist() == [1.0, 0.0]
    assert seen == [MESSAGES]
    assert not hasattr(trainer, "_unsloth_reward_messages")


def test_async_rewards(think_format_reward):
    import asyncio
    import functools
    import threading

    import trl
    from packaging.version import Version

    if Version(trl.__version__) < Version("0.27.0"):
        pytest.skip(reason = "TRL has async rewards from 0.27")
    seen = []
    text_reward = _recorder(seen)

    @functools.wraps(think_format_reward)
    async def trl_async(**kwargs):
        return think_format_reward(**kwargs)

    async def own_async(**kwargs):
        return text_reward(**kwargs)

    trainer = _real_trainer([own_async, trl_async, think_format_reward])
    trainer.async_loop = trainer.async_reward_loop = (
        asyncio.new_event_loop()
    )  # 0.27 has the second name
    thread = threading.Thread(target = trainer.async_loop.run_forever, daemon = True)
    thread.start()
    try:
        scores = _score(trainer)
    finally:
        trainer.async_loop.call_soon_threadsafe(trainer.async_loop.stop)
        thread.join()
        trainer.async_loop.close()
    assert scores.tolist() == [[2.0, 1.0, 1.0], [3.0, 0.0, 0.0]]
    assert seen == [["cc", "ccc"]]


def test_overridden_calculate_rewards_with_trl_signature(think_format_reward):
    trainer = _real_trainer([think_format_reward])
    patched = trainer._calculate_rewards

    def override(inputs, prompts, completions, completion_ids_list):
        return patched(inputs, prompts, completions, completion_ids_list)

    trainer._calculate_rewards = override
    assert _score(trainer)[:, 0].tolist() == [1.0, 0.0]


def test_messages_are_dropped_when_a_reward_raises(think_format_reward):
    def broken(**kwargs):
        raise RuntimeError("broken")

    trainer = _real_trainer([think_format_reward, broken])
    with pytest.raises(RuntimeError, match = "broken"):
        _score(trainer)
    assert trainer._unsloth_reward_messages is None


class _JudgeRead(Exception):
    pass


class _JudgeTokenizer:
    def __init__(self):
        self.messages, self.texts = [], None

    def apply_chat_template(self, messages, **kwargs):
        self.messages.append(messages)
        return "judge text"

    def __call__(self, text, **kwargs):
        self.texts = text
        raise _JudgeRead


@pytest.mark.parametrize("images", [(["img"], ["img"]), None])
@pytest.mark.parametrize("mixed", [False, True])
def test_reward_model_reads_the_messages(think_format_reward, mixed, images):
    import torch

    judge, seen = torch.nn.Identity(), []
    judge.__name__ = "judge"
    trainer = _real_trainer([_recorder(seen), think_format_reward, judge] if mixed else [judge])
    tokenizer = trainer.reward_processing_classes[-1] = _JudgeTokenizer()
    trainer.chat_template_kwargs = {}
    with pytest.raises(_JudgeRead):
        _score(trainer, images = images)
    assert tokenizer.messages == [[{"role": "user", "content": "q"}, *m] for m in MESSAGES]
    assert tokenizer.texts == ["judge text"] * 2
    if mixed:
        assert seen == [["cc", "ccc"] if images else MESSAGES]
    assert getattr(trainer, "_unsloth_reward_messages", None) is None


def test_reward_model_joins_plain_strings(think_format_reward):
    import torch

    judge = torch.nn.Identity()
    judge.__name__ = "judge"
    trainer = _real_trainer([judge])
    tokenizer = trainer.reward_processing_classes[-1] = _JudgeTokenizer()
    f = _run("prompts_text = ['rendered', 'rendered']\ncompletions_text = ['a', 'b']\n")
    with pytest.raises(_JudgeRead):
        f(
            trainer,
            [{"prompt": "q"}] * 2,
            ["q", "q"],
            ["a", "b"],
            [[1], [2]],
            [[1], [2]],
            [["i"]] * 2,
        )
    assert tokenizer.texts == ["qa", "qb"] and tokenizer.messages == []


@pytest.mark.parametrize(
    "worker", ["_grpo_picture_judge_worker.py", "_grpo_picture_tools_worker.py"]
)
def test_rewards_in_a_real_run(worker):
    import re
    import subprocess
    import sys

    for name in ("trl", "torchvision", "datasets"):
        pytest.importorskip(name)
    # A real load patches Trainer for the whole process, so it gets its own.
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rs",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
    ]
    done = subprocess.run(
        command + [os.path.join(REPO_ROOT, "tests", worker)],
        cwd = REPO_ROOT,
        env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_ALLOW_CPU"},  # keeps TRL as it is
        capture_output = True,
        text = True,
        timeout = 900,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0, output[-6000:]
    if not re.search(r"\b[1-9]\d* passed", output):
        pytest.skip(reason = output[-500:])
