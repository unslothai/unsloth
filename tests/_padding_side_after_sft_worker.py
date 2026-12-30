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


@pytest.mark.parametrize(
    "loader, trained_with, checkpointing",
    [
        ("FastModel", "processor", True),
        ("FastModel", "tokenizer", False),
        ("FastLanguageModel", "processor", False),
    ],
)
def test_batches_after_training(tmp_path, loader, trained_with, checkpointing):
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    import unsloth

    loader = getattr(unsloth, loader)
    options = dict(use_gradient_checkpointing = checkpointing)
    model, processor = loader.from_pretrained(
        "trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 256,
        device_map = {"": "cpu"},
        **options,
    )
    model = loader.get_peft_model(model, r = 4, **options)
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

    left, right = [(0, 1)] * 2, [(1, 0)] * 2
    loader.for_inference(model)
    assert first_row() == left
    model.generate(input_ids = torch.tensor([[2, 5, 6]]), max_new_tokens = 1)
    assert first_row() == left
    loader.for_training(model)
    assert first_row() == right

    # generate() inside of training keeps the side of the batches, whatever it is and also when it fails.
    for side, expected in (("right", right), ("left", left)):
        for mode in (True, False):
            for wrong in ({}, {"num_beams": -3}):
                loader.for_training(model)
                model.train(mode)
                tokenizer.padding_side = side
                try:
                    model.generate(input_ids = torch.tensor([[2, 5, 6]]), max_new_tokens = 1, **wrong)
                except (ValueError, RuntimeError, IndexError):
                    assert wrong
                else:
                    assert not wrong
                assert first_row() == expected, (side, mode, wrong)
