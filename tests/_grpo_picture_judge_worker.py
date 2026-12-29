# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""GRPO with pictures and a reward model on a real trainer: the judge reads its own chat template."""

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

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()

POLICY = "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"
JUDGE = "trl-internal-testing/tiny-Qwen3ForCausalLM"
TEMPLATE = (
    "{% for m in messages %}[{{ m['role'] }}]{% if m['content'] is string %}{{ m['content'] }}{% else %}"
    "{% for c in m['content'] %}{{ c['text'] if c['type'] == 'text' else '<' + c['type'] + '>' }}{% endfor %}"
    "{% endif %}{% endfor %}[end]"
)


@pytest.mark.parametrize("mixed", [False, True])
def test_the_judge_reads_its_own_template(tmp_path, mixed):
    import trl
    from datasets import Dataset
    from packaging.version import Version
    from PIL import Image
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForSequenceClassification
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastVisionModel

    if Version(trl.__version__) < Version("0.24.0"):
        pytest.skip("TRL before 0.24 has no separate reward step")
    _skip_if_unsloth_refuses_grpo()
    options = dict(use_gradient_checkpointing = False)
    model, processor = FastVisionModel.from_pretrained(
        POLICY,
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 2048,
        device_map = {"": "cpu"},
        **options,
    )
    model = FastVisionModel.get_peft_model(model, r = 4, target_modules = ["q_proj"], **options)
    tokenizer = AutoTokenizer.from_pretrained(JUDGE)
    tokenizer.chat_template = TEMPLATE
    config = Qwen3Config(
        vocab_size = len(tokenizer),
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
        num_labels = 1,
        pad_token_id = tokenizer.pad_token_id,
    )
    judge = Qwen3ForSequenceClassification(config).eval()
    judge.config._name_or_path = "judge"
    read, forward = [], judge.forward

    def record(*args, **kwargs):
        read.extend(tokenizer.batch_decode(kwargs["input_ids"]))
        return forward(*args, **kwargs)

    judge.forward = record
    answers = []

    def text_reward(completions, **kwargs):
        assert all(isinstance(c, str) for c in completions)
        answers.extend(completions)
        return [float(len(c)) for c in completions]

    rewards = [text_reward, judge] if mixed else [judge]
    question = [{"type": "image"}, {"type": "text", "text": "What is it?"}]
    trainer = GRPOTrainer(
        model = model,
        processing_class = processor,
        reward_funcs = rewards,
        reward_processing_classes = [tokenizer if r is judge else None for r in rewards],
        train_dataset = Dataset.from_list(
            [
                {
                    "prompt": [{"role": "user", "content": question}],
                    "image": Image.new("RGB", (56, 56), (100 * i, 90, 90)),
                }
                for i in range(2)
            ]
        ),
        args = GRPOConfig(
            output_dir = str(tmp_path),
            per_device_train_batch_size = 2,
            num_generations = 2,
            max_completion_length = 4,
            max_steps = 1,
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
            bf16 = False,
            fp16 = False,
            gradient_checkpointing = False,
        ),
    )
    trainer.train()
    assert len(read) >= 2
    for text in read:
        assert text.startswith("[user]<image>What is it?[assistant]") and "[end]" in text
    if mixed:
        assert [t.split("[assistant]")[1].split("[end]")[0] for t in read] == answers
