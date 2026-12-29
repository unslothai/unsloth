# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Trains a tiny Gemma 3 with SFTTrainer, then looks where the processor puts the padding."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()


@pytest.mark.parametrize("trained_with, checkpointing", [("processor", True), ("tokenizer", False)])
def test_batches_after_training(tmp_path, trained_with, checkpointing):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastModel

    options = dict(use_gradient_checkpointing = checkpointing)
    model, processor = FastModel.from_pretrained(
        "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 256,
        device_map = {"": "cpu"},
        **options,
    )
    model = FastModel.get_peft_model(model, r = 4, finetune_vision_layers = False, **options)
    tokenizer = processor.tokenizer
    trainer = SFTTrainer(
        model = model,
        processing_class = processor if trained_with == "processor" else tokenizer,
        train_dataset = Dataset.from_list([{"text": "The sky is blue."}] * 4),
        args = SFTConfig(
            output_dir = str(tmp_path),
            dataset_text_field = "text",
            per_device_train_batch_size = 2,
            max_steps = 1,
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
            bf16 = False,
            fp16 = False,
        ),
    )
    trainer.train()
    prompts = ["Hi", "What is the capital of France, and why?"]

    def first_row():
        rows = [tokenizer(prompts, padding = True)["attention_mask"][0]]
        rows.append(processor(text = prompts, padding = True)["attention_mask"][0])
        return [(row[0], row[-1]) for row in rows]

    FastModel.for_inference(model)
    assert first_row() == [(0, 1), (0, 1)]
    FastModel.for_training(model)
    assert first_row() == [(1, 0), (1, 0)]
    # generate() inside of training puts the sides back.
    model.eval()
    model.generate(input_ids = torch.tensor([[2, 5, 6]]), max_new_tokens = 1)
    assert first_row() == [(1, 0), (1, 0)]
