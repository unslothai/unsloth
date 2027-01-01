# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import functools
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import (  # noqa: E402, F401
    _cpu_only_torch,
    _require_stack,
    _skip_if_unsloth_refuses_grpo,
)
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

_spoof.apply()

POLICY = "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration"


def add(a: int, b: int) -> int:
    """
    Add two integers.

    Args:
        a: The first integer.
        b: The second integer.
    """
    return a + b


class Calculator:
    def reset(self, **kwargs):
        return None

    def add(self, a: int, b: int) -> int:
        """
        Add two integers.

        Args:
            a: The first integer.
            b: The second integer.
        """
        return a + b


def _partial(function, **options):
    partial = functools.partial(function, **options)
    partial.__name__ = function.__name__  # TRL before 1.9 stops without one
    return partial


def _sequence_bias(tokenizer, turns):
    bias = []
    for prefix, answer in turns:
        prefix = tokenizer.encode(prefix, add_special_tokens = False)
        answer = tokenizer.encode(answer, add_special_tokens = False) + [tokenizer.eos_token_id]
        bias += [[prefix + answer[:n], 100.0] for n in range(1, len(answer) + 1)]
    return bias


def _train(tmp_path, rewards, turns, **options):
    import trl
    from datasets import Dataset
    from packaging.version import Version
    from PIL import Image
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastVisionModel

    if Version(trl.__version__) < Version("0.24.0"):
        pytest.skip("TRL before 0.24 has no separate reward step")
    _skip_if_unsloth_refuses_grpo()
    plain = dict(use_gradient_checkpointing = False)
    model, processor = FastVisionModel.from_pretrained(
        POLICY,
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 2048,
        device_map = {"": "cpu"},
        **plain,
    )
    model = FastVisionModel.get_peft_model(model, r = 4, target_modules = ["q_proj"], **plain)
    rows = [
        {
            "prompt": [{"role": "user", "content": "Add 2 and 3. Please calculate."}],
            "image": Image.new("RGB", (64, 64), (100 * i, 90, 90)),
            "solution": "$5$",
        }
        for i in range(2)
    ]
    trainer = GRPOTrainer(
        model = model,
        processing_class = processor,
        reward_funcs = rewards,
        train_dataset = Dataset.from_list(rows),
        args = GRPOConfig(
            output_dir = str(tmp_path),
            per_device_train_batch_size = 2,
            num_generations = 2,
            max_completion_length = 80,
            max_steps = 1,
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
            bf16 = False,
            fp16 = False,
            gradient_checkpointing = False,
            generation_kwargs = {"sequence_bias": _sequence_bias(processor.tokenizer, turns)},
        ),
        **options,
    )
    trainer.train()
    assert trainer.state.global_step == 1


ASKED = " calculate.<|im_end|>\n<|im_start|>assistant\n"
CALL = json.dumps({"name": "add", "arguments": {"a": 2, "b": 3}})
RESULT = "\n<tool_response>\n5\n</tool_response><|im_end|>\n<|im_start|>assistant\n"


@pytest.mark.parametrize("calls", [True, False])
@pytest.mark.parametrize("route", ["tools", "environment"])
def test_rewards_read_the_turns_of_a_trainer_with_tools(tmp_path, route, calls):
    import transformers
    import trl
    from packaging.version import Version

    if int(transformers.__version__.split(".")[0]) < 5:
        pytest.skip("TRL runs tools on Transformers 5 only")
    if Version(trl.__version__) < Version("1.10.0"):
        pytest.skip(reason = "TRL's own tool loop loses the pictures of the prompt before 1.10")
    pytest.importorskip("jmespath")
    seen = []

    def last_role(prompts, completions, **kwargs):
        seen.extend(completions)
        assert all(prompt[-1]["role"] == "user" for prompt in prompts)
        return [float(answer[-1]["role"] == "assistant") for answer in completions]

    turns = [(ASKED, "Answer: 6")]
    if calls:
        turns = [(ASKED, f"<tool_call>\n{CALL}\n</tool_call>"), (RESULT, "Answer: 5")]
    with_tools = {"tools": [add]} if route == "tools" else {"environment_factory": Calculator}
    _train(tmp_path, [last_role, _partial(last_role)], turns, **with_tools)
    assert seen
    for answer in seen:
        want = ["assistant", "tool", "assistant"] if calls else ["assistant"]
        assert [turn["role"] for turn in answer] == want
        assert answer[-1]["content"] == ("Answer: 5" if calls else "Answer: 6")


def test_a_configured_trl_reward_reads_messages_and_a_user_reward_text(tmp_path):
    rewards = pytest.importorskip("trl.rewards")
    if not hasattr(rewards, "reasoning_accuracy_reward"):
        pytest.skip("this TRL has no reasoning_accuracy_reward")
    pytest.importorskip("math_verify")
    asked, seen = [], []

    def text_reward(prompts, completions, **kwargs):
        asked.extend(prompts)
        seen.extend(completions)
        return [float(len(answer)) for answer in completions]

    trl_reward = _partial(rewards.reasoning_accuracy_reward, reasoning_delimiters = ["Answer:"])
    _train(
        tmp_path,
        [trl_reward, text_reward, _partial(text_reward)],
        [(ASKED, "Answer: $5$")],
    )
    assert set(seen) == {"Answer: $5$"}
    assert all(isinstance(text, str) and "Add 2 and 3" in text for text in asked)
