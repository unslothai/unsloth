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


def _trainer(
    tiny,
    tmp_path,
    rows,
    collator,
    evals = None,
    **config,
):
    import trl

    model, tokenizer = tiny
    args = trl.SFTConfig(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 3,
        per_device_eval_batch_size = 3,
        max_steps = 1,
        max_length = 64,
        report_to = "none",
        use_cpu = True,
        bf16 = False,
        fp16 = False,
        **config,
    )
    return trl.SFTTrainer(
        model = model,
        processing_class = tokenizer,
        train_dataset = rows,
        eval_dataset = evals,
        data_collator = collator,
        args = args,
    )


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("labels", [False, True])
@pytest.mark.parametrize("used", ["seq2seq", "lm"])
def test_a_mask_that_is_not_used_does_not_stop_the_run(tiny, tmp_path, used, labels, skip):
    _, tokenizer = tiny
    tokenizer.padding_side, tokenizer.pad_token = "right", OWN_PAD
    collator = (
        DataCollatorForSeq2Seq(tokenizer)
        if used == "seq2seq"
        else DataCollatorForLanguageModeling(tokenizer, mlm = False)
    )
    rows = _rows(tokenizer, 30, labels)
    if labels:
        masked = [
            [token if bit else -100 for token, bit in zip(row["input_ids"], row["attention_mask"])]
            for row in rows
        ]
        rows = rows.remove_columns("labels").add_column("labels", masked)
    wanted = sorted(
        token for row in rows for token, bit in zip(row["input_ids"], row["attention_mask"]) if bit
    )
    rows = rows.add_column("completion_mask", rows["attention_mask"][:])
    config = {"dataset_kwargs": {"skip_prepare_dataset": True}} if skip else {}
    trainer = _trainer(
        tiny, tmp_path, rows, collator, {"some": rows}, completion_only_loss = False, **config
    )
    evals = [trainer.eval_dataset["some"]]
    if not skip:
        evals.append(trainer._prepare_dataset(rows, tokenizer, trainer.args, False, None, "eval"))
    for loader in (trainer.get_train_dataloader(), *map(trainer.get_eval_dataloader, evals)):
        assert _targets(loader) == wanted


@pytest.mark.parametrize("extra", ["padding", "weights"])
def test_rows_that_the_collator_cannot_pad_keep_their_width(tiny, tmp_path, extra):
    _, tokenizer = tiny
    tokenizer.padding_side, tokenizer.pad_token = "right", OWN_PAD
    rows = _rows(tokenizer, 30, True)
    config = {}
    if extra == "weights":
        rows = rows.add_column("weights", [[0.5] * 30] * len(rows))
        config = {"remove_unused_columns": False}
    collator = DataCollatorForSeq2Seq(tokenizer, padding = extra != "padding")
    (batch,) = _trainer(tiny, tmp_path, rows, collator, **config).get_train_dataloader()
    assert batch["input_ids"].shape == (3, 30)
    assert extra == "padding" or batch["weights"].shape == (3, 30)


@pytest.mark.parametrize("trains", ["plain", "labels"])
@pytest.mark.parametrize("mask", ["completion_mask", "assistant_masks"])
@pytest.mark.parametrize("own, skip", [(False, True), (True, True), (False, False)])
def test_the_mask_of_tokenized_evaluation_rows_is_used(tiny, tmp_path, trains, mask, own, skip):
    class Own(DataCollatorForSeq2Seq):
        def __call__(
            self,
            features,
            return_tensors = None,
        ):
            names = ("input_ids", "attention_mask", "labels")
            rows = [{name: row[name] for name in names if name in row} for row in features]
            return super().__call__(rows, return_tensors)

    _, tokenizer = tiny
    tokenizer.padding_side, tokenizer.pad_token = "right", OWN_PAD
    rows = _rows(tokenizer, None, trains == "labels")
    evals = _rows(tokenizer, None if skip else 30, False)
    answers = [[0, 0, *bits[2:]] for bits in evals["attention_mask"]]
    trainer = _trainer(
        tiny,
        tmp_path,
        rows,
        (Own if own else DataCollatorForSeq2Seq)(tokenizer),
        {"some": evals.add_column(mask, answers)},
        completion_only_loss = True,
        dataset_kwargs = {"skip_prepare_dataset": skip},
    )
    assert _targets(trainer.get_train_dataloader()) == sorted(sum(rows["input_ids"][:], []))
    found = _targets(trainer.get_eval_dataloader(trainer.eval_dataset["some"]))
    # Newer TRL drops the mask before an own collator sees it.
    whole = own and trains == "plain" and hasattr(trainer, "_reject_skip_prepare_without_labels")
    wanted = [token for row in rows["input_ids"] for token in row[0 if whole else 2 :]]
    assert found == sorted(wanted)


@pytest.mark.parametrize("base", [DataCollatorForSeq2Seq, DataCollatorForLanguageModeling])
def test_an_own_collator_that_pads_no_labels_still_evaluates(tiny, tmp_path, base):
    from trl import SFTTrainer

    if not hasattr(SFTTrainer, "_reject_skip_prepare_without_labels"):
        pytest.skip("this TRL gives the masks to the collator")

    def pads(
        self,
        rows,
        return_tensors = None,
    ):
        batch = self.tokenizer.pad(rows, return_tensors = "pt")
        batch["labels"] = batch["input_ids"].masked_fill(batch["attention_mask"] == 0, -100)
        return batch

    _, tokenizer = tiny
    tokenizer.padding_side, tokenizer.pad_token = "right", OWN_PAD
    rows = _rows(tokenizer, None, False)
    collator = type("Own", (base,), {"__call__": pads})(
        tokenizer, **({} if base is DataCollatorForSeq2Seq else {"mlm": False})
    )
    evals = rows.add_column("completion_mask", rows["attention_mask"][:])
    config = {"completion_only_loss": True, "dataset_kwargs": {"skip_prepare_dataset": True}}
    trainer = _trainer(tiny, tmp_path, rows, collator, evals, **config)
    assert _targets(trainer.get_eval_dataloader()) == sorted(sum(rows["input_ids"][:], []))


def test_a_drop_padding_without_settings_still_works(tiny, tmp_path, monkeypatch):
    from unsloth_zoo import padded_rows

    new = padded_rows.drop_padding
    monkeypatch.setattr(padded_rows, "drop_padding", lambda rows, tokenizer: new(rows, tokenizer))
    _, tokenizer = tiny
    tokenizer.padding_side, tokenizer.pad_token = "right", OWN_PAD
    rows = _rows(tokenizer, 30, False)
    trainer = _trainer(tiny, tmp_path, rows, None, rows)
    assert {len(row) for row in trainer.train_dataset["input_ids"]} != {30}
