# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""SFT on chats that with_transform tokenizes on read, with the prompt masked in the labels."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch, _require_stack  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("collator", ["DataCollatorForSeq2Seq", "DataCollatorForLanguageModeling"])
def test_labels_of_a_transform_are_trained(tmp_path, collator, batch_size):
    from datasets import Dataset
    import transformers
    import trl
    from unsloth import FastModel

    model, tokenizer = FastModel.from_pretrained(
        "trl-internal-testing/tiny-Qwen3ForCausalLM",
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 256,
        device_map = {"": "cpu"},
    )
    model = FastModel.get_peft_model(model, r = 4, target_modules = ["q_proj", "v_proj"])
    wanted = {}

    def encode(batch):
        rows = {"input_ids": [], "attention_mask": [], "labels": []}
        for question, answer in zip(batch["question"], batch["answer"]):
            prompt = tokenizer(question)["input_ids"]
            ids = prompt + tokenizer(answer)["input_ids"]
            rows["input_ids"].append(ids)
            rows["attention_mask"].append([1] * len(ids))
            rows["labels"].append([-100] * len(prompt) + ids[len(prompt) :])
            wanted[tuple(ids)] = rows["labels"][-1]
        return rows

    rows = Dataset.from_list(
        [
            {
                "question": "What comes next? " * i,
                "answer": f" It is number {i}, {'yes ' * (7 - i)}",
            }
            for i in range(1, 7)
        ]
    ).with_transform(encode)
    kwargs = {"mlm": False} if collator.endswith("Modeling") else {}
    trainer = trl.SFTTrainer(
        model = model,
        processing_class = tokenizer,
        train_dataset = rows,
        eval_dataset = rows,
        data_collator = getattr(transformers, collator)(tokenizer, **kwargs),
        args = trl.SFTConfig(
            output_dir = str(tmp_path),
            per_device_train_batch_size = batch_size,
            per_device_eval_batch_size = batch_size,
            gradient_accumulation_steps = 1,
            max_steps = 2,
            max_length = 256,
            packing = False,
            remove_unused_columns = False,
            dataset_kwargs = {"skip_prepare_dataset": True},
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
            bf16 = False,
            fp16 = False,
        ),
    )
    for loader in (trainer.get_train_dataloader(), trainer.get_eval_dataloader()):
        count = 0
        for batch in loader:
            if "attention_mask" not in batch:
                pytest.fail(f"unexpected layout: {sorted(batch)}")
            for ids, mask, labels in zip(
                batch["input_ids"], batch["attention_mask"], batch["labels"]
            ):
                assert labels[mask == 1].tolist() == wanted[tuple(ids[mask == 1].tolist())]
                assert (labels[mask == 0] == -100).all()
                count += 1
        assert count == len(rows)
    trainer.train()
    assert trainer.state.global_step == 2
