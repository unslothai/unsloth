# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
from pathlib import Path

import pytest
import torch
from transformers import DataCollatorForLanguageModeling, DataCollatorForSeq2Seq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _own_collator_worker import _cpu_only_torch, _require_stack, _tiny_lora  # noqa: E402, F401

pytest.importorskip("unsloth_zoo.padded_rows")

TEXTS = ["Name a bird: Hawk", "Name a big sea animal: A blue whale", "Say yes: yes yes yes yes yes"]
OWN_PAD = "<|endoftext|>"


class Stacks:
    def __init__(self, pad):
        self.pad = pad

    def __call__(self, rows):
        ids = torch.tensor([row["input_ids"] for row in rows])
        return {"input_ids": ids, "labels": ids.masked_fill(ids == self.pad, -100)}


def _rows(tokenizer, width, labels):
    from datasets import Dataset

    made = tokenizer(
        [text + tokenizer.eos_token for text in TEXTS],
        **({"padding": "max_length", "max_length": width} if width else {}),
    )
    made = {name: made[name] for name in ("input_ids", "attention_mask")}
    if labels:
        made["labels"] = made["input_ids"]
    return Dataset.from_dict(made)


def _targets(loader):
    labels = [batch["labels"] for batch in loader]
    return sorted(token for batch in labels for token in batch[batch != -100].tolist())


@pytest.fixture(scope = "module")
def tiny():
    from unsloth.models import llama
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(llama, "get_current_device", lambda: "cpu")
        yield _tiny_lora()


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("pad", ["own", "eos"])
@pytest.mark.parametrize(
    "case, config",
    [
        ("plain", {}),
        ("plain", {"packing": True}),
        ("plain", {"padding_free": True}),
        ("plain", {"max_length": 16}),
        ("plain", {"dataset_kwargs": {"skip_prepare_dataset": True}}),
        ("labels", {}),
        ("seq2seq", {}),
        ("lm", {}),
        ("stacks", {}),
    ],
)
def test_padding_is_no_target(tiny, tmp_path, case, config, side, pad):
    import trl

    model, tokenizer = tiny
    tokenizer.padding_side = side
    tokenizer.pad_token = tokenizer.eos_token if pad == "eos" else OWN_PAD
    collator = {
        "seq2seq": DataCollatorForSeq2Seq(tokenizer),
        "lm": DataCollatorForLanguageModeling(tokenizer, mlm = False),
        "stacks": Stacks(tokenizer.pad_token_id),
    }.get(case)

    def trainer(width):
        rows = _rows(tokenizer, width, case in ("labels", "seq2seq"))
        args = trl.SFTConfig(
            output_dir = str(tmp_path),
            per_device_train_batch_size = 1 if case == "stacks" and not width else 2,
            per_device_eval_batch_size = 1 if case == "stacks" and not width else 2,
            max_steps = 1,
            report_to = "none",
            save_strategy = "no",
            use_cpu = True,
            bf16 = False,
            fp16 = False,
            **{"max_length": 64, **config},
        )
        return trl.SFTTrainer(
            model = model,
            processing_class = tokenizer,
            train_dataset = rows,
            eval_dataset = {"some": rows, "same": rows},
            data_collator = collator,
            args = args,
        )

    padded, bare = trainer(30), trainer(None)
    wanted = _targets(bare.get_train_dataloader())
    assert wanted and _targets(padded.get_train_dataloader()) == wanted
    for name in ("some", "same"):
        found = _targets(padded.get_eval_dataloader(padded.eval_dataset[name]))
        assert found == _targets(bare.get_eval_dataloader(bare.eval_dataset[name]))
    if case == "stacks":
        assert {len(row) for row in padded.train_dataset["input_ids"]} == {30}
    padded.train()
    assert padded.state.global_step == 1
