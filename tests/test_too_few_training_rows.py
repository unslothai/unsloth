# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A dataset that filtering left empty, or smaller than one full batch, stops with a message, not after 0 steps."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import unsloth  # noqa: F401, E402
from datasets import Dataset  # noqa: E402
from transformers import Trainer, TrainingArguments  # noqa: E402
from unsloth.import_fixes import refuse_empty_train_dataset  # noqa: E402


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(
        self,
        x,
        labels = None,
    ):
        return {"loss": (self.weight * x.float()).mean()}


def _rows(count):
    return Dataset.from_dict({"x": [1.0] * 8, "labels": [0] * 8}).select(range(count))


def _trainer(tmp_path, rows, **options):
    args = TrainingArguments(
        str(tmp_path),
        per_device_train_batch_size = 4,
        max_steps = 2,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
        **options,
    )
    return Trainer(_Model(), args, train_dataset = rows)


def test_an_empty_dataset_is_named_and_streams_are_left_alone():
    with pytest.raises(ValueError, match = "train_dataset has no rows"):
        refuse_empty_train_dataset(_rows(0))
    for dataset in (None, _rows(4).to_iterable_dataset(), _rows(1)):
        refuse_empty_train_dataset(dataset)


def test_dropped_last_batch_does_not_end_training_after_zero_steps(tmp_path):
    with pytest.raises(ValueError, match = "only 3 rows, but one full batch takes 4 rows"):
        _trainer(tmp_path, _rows(3), dataloader_drop_last = True).train()
    for rows, options in ((4, {"dataloader_drop_last": True}), (1, {})):
        trainer = _trainer(tmp_path, _rows(rows), **options)
        trainer.train()
        assert trainer.state.global_step == 2


@pytest.mark.parametrize("count, trains", [(1, False), (2, True), (3, True)])
def test_grpo_needs_one_full_batch_of_prompts(tmp_path, count, trains):
    grpo = pytest.importorskip("trl.trainer.grpo_trainer")

    class Rollouts(Trainer):
        num_generations = 2

        def _get_train_sampler(self, dataset = None):
            batch = self.args.generation_batch_size // self.num_generations
            return grpo.RepeatSampler(self.train_dataset, self.num_generations, batch)

    trainer = _trainer(tmp_path, _rows(count))
    trainer.__class__ = Rollouts
    trainer.args.generation_batch_size = 4
    if trains:
        trainer.train()
        assert trainer.state.global_step == 2
        return
    with pytest.raises(ValueError, match = "only 1 row, but one full batch takes 2 prompts"):
        trainer.train()
