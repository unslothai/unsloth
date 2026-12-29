# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Trains with GRPO or RLOO, evaluates once more, then generates for a batch of prompts."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()

QWEN = "trl-internal-testing/tiny-Qwen3ForCausalLM"
GEMMA = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"  # its tokenizer is inside of a processor


@pytest.mark.parametrize("name, repo", [("GRPO", QWEN), ("RLOO", QWEN), ("GRPO", GEMMA)])
def test_evaluate_keeps_the_padding_side(tmp_path, name, repo):
    from datasets import Dataset
    import trl
    from unsloth import FastModel

    model, processor = FastModel.from_pretrained(
        repo,
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 256,
        device_map = {"": "cpu"},
    )
    model = FastModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"])
    tokenizer = getattr(processor, "tokenizer", processor)
    rows = Dataset.from_list(
        [{"prompt": [{"role": "user", "content": "Say sun. " * i}]} for i in range(1, 5)]
    )
    trainer = getattr(trl, f"{name}Trainer")(
        model = model,
        processing_class = tokenizer,
        reward_funcs = lambda completions, **kwargs: [float(i) for i in range(len(completions))],
        train_dataset = rows,
        eval_dataset = rows,
        args = getattr(trl, f"{name}Config")(
            output_dir = str(tmp_path),
            per_device_train_batch_size = 2,
            per_device_eval_batch_size = 2,
            num_generations = 2,
            max_completion_length = 4,
            max_steps = 2,
            eval_strategy = "steps",
            eval_steps = 1,
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
            bf16 = False,
            fp16 = False,
        ),
    )
    trained_with = []
    step = trainer.training_step

    def training_step(model, *args, **kwargs):
        modes = {bool(getattr(m, "gradient_checkpointing", False)) for m in model.modules()}
        trained_with.append((tokenizer.padding_side, True in modes))
        return step(model, *args, **kwargs)

    trainer.training_step = training_step
    trainer.train()
    # The evaluation after step 1 changes nothing for step 2.
    assert len(set(trained_with)) == 1 and trained_with[0][1], trained_with

    def answers():
        texts = [f"{'long ' * n}prompt" for n in (1, 4, 9)]
        batch = tokenizer(texts, padding = True, return_tensors = "pt")
        assert batch["attention_mask"][:, -1].tolist() == [1, 1, 1]
        together = model.generate(**batch, max_new_tokens = 2, do_sample = False)[:, -2:]
        for text, tokens in zip(texts, together.tolist()):
            alone = tokenizer([text], return_tensors = "pt")
            alone = model.generate(**alone, max_new_tokens = 2, do_sample = False)
            assert alone[0, -2:].tolist() == tokens

    answers()
    trainer.evaluate()
    assert not model.training
    answers()
    FastModel.for_training(model)
    assert tokenizer.padding_side == trained_with[0][0]
