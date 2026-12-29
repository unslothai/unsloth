# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO with pictures, two steps and an evaluation, on models loaded with and without Unsloth."""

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

TINY = "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"
TARGETS = ["q_proj", "v_proj"]


def _load(with_unsloth):
    if with_unsloth:
        from unsloth import FastVisionModel

        model, processor = FastVisionModel.from_pretrained(
            TINY,
            load_in_4bit = False,
            dtype = torch.float32,
            max_seq_length = 2048,
            device_map = {"": "cpu"},
            use_gradient_checkpointing = False,
        )
        model = FastVisionModel.get_peft_model(
            model, r = 4, target_modules = TARGETS, use_gradient_checkpointing = False
        )
        return model, processor
    import peft
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(TINY, dtype = torch.float32)
    model = peft.get_peft_model(
        model, peft.LoraConfig(r = 4, target_modules = TARGETS, task_type = "CAUSAL_LM")
    )
    return model, AutoProcessor.from_pretrained(TINY)


@pytest.mark.parametrize("with_unsloth", [False, True])
def test_grpo_with_pictures_trains_and_evaluates(tmp_path, with_unsloth):
    from datasets import Dataset
    from PIL import Image
    from trl import GRPOConfig, GRPOTrainer

    _skip_if_unsloth_refuses_grpo()
    assert GRPOTrainer.__name__ == "UnslothGRPOTrainer"
    model, processor = _load(with_unsloth)
    seen = []
    tower = next(m for n, m in model.named_modules() if n.endswith("visual"))
    tower.register_forward_hook(lambda *args: seen.append(torch.is_grad_enabled()))
    question = [{"type": "image"}, {"type": "text", "text": "What is in the picture?"}]
    data = Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": question}],
                "image": Image.new("RGB", (56, 56), (60 * i, 200 - 60 * i, 90)),
            }
            for i in range(4)
        ]
    )
    trainer = GRPOTrainer(
        model = model,
        processing_class = processor,
        reward_funcs = [
            lambda completions, **kwargs: [float(i % 3) for i in range(len(completions))]
        ],
        train_dataset = data,
        eval_dataset = data,
        args = GRPOConfig(
            output_dir = str(tmp_path),
            per_device_train_batch_size = 2,
            per_device_eval_batch_size = 2,
            num_generations = 2,
            max_completion_length = 4,
            max_steps = 2,
            eval_strategy = "steps",
            eval_steps = 1,
            logging_steps = 1,
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
            bf16 = False,
            fp16 = False,
            gradient_checkpointing = False,
        ),
    )
    trainer.train()
    history = trainer.state.log_history
    assert sum("loss" in row for row in history) == 2
    assert sum("eval_loss" in row for row in history) == 2
    assert any(seen)  # the trained forward reads the pictures too
