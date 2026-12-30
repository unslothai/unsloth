# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""`group_by_length`: a run resumed inside a later epoch goes on with the rows it had not seen."""

import dataclasses

import pytest
import torch
from accelerate.data_loader import prepare_data_loader, skip_first_batches
from datasets import Dataset
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_pt_utils import LengthGroupedSampler

from unsloth.utils.token_budget import patch_length_grouped_samplers

patch_length_grouped_samplers()
_LENGTHS = [3 + (row * 7) % 23 for row in range(32)]


def _loader(rank, processes):
    torch.manual_seed(321)
    sampler = LengthGroupedSampler(2, lengths = _LENGTHS)
    loader = torch.utils.data.DataLoader(list(range(32)), batch_size = 2, sampler = sampler)
    return prepare_data_loader(
        loader,
        num_processes = processes,
        process_index = rank,
        put_on_device = False,
        use_seedable_sampler = True,  # as the Trainer does
    )


def _batches(loader):
    return [batch.tolist() for batch in loader]


@pytest.mark.parametrize("processes", [1, 2])
@pytest.mark.parametrize("late_zero", [False, True], ids = ["", "accelerate_before_1.15"])
def test_a_resumed_loader_goes_on_in_its_epoch(processes, late_zero):
    second_epoch = []
    for rank in range(processes):
        loader = _loader(rank, processes)
        first = _batches(loader)
        torch.rand(5)  # training moves the global random state
        loader.set_epoch(1)
        second = _batches(loader)
        assert first != second
        second_epoch += second

        resumed = _loader(rank, processes)
        if late_zero:
            resumed.set_epoch(1)
        resumed = skip_first_batches(resumed, 3)
        resumed.set_epoch(0 if late_zero else 1)
        assert _batches(resumed) == second[3:]
    assert sorted(sum(second_epoch, [])) == list(range(32))


def test_the_first_epoch_and_a_given_generator_are_as_before():
    order = lambda sampler: (torch.manual_seed(3), list(sampler))[1]
    sampler = LengthGroupedSampler(4, lengths = _LENGTHS)
    from transformers.trainer_pt_utils import get_length_grouped_indices

    torch.manual_seed(3)
    want = get_length_grouped_indices(_LENGTHS, 4)
    assert order(sampler) == want
    own = LengthGroupedSampler(4, lengths = _LENGTHS, generator = torch.Generator().manual_seed(3))
    own.set_epoch(1)
    assert list(own) == want
    sampler.set_epoch(1)
    assert order(sampler) == list(sampler) != want and sampler.generator is None


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.dropout, self.seen = torch.nn.Dropout(0.5), []

    def forward(
        self,
        input_ids,
        labels = None,
    ):
        self.seen.append(input_ids[:, 0].tolist())
        return {"loss": self.dropout(self.weight * torch.ones(3)).sum() ** 2}


class _Stop(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        control.should_training_stop = state.global_step == 24


@pytest.mark.parametrize("accumulation", [1, 2])
def test_a_resumed_training_run_sees_every_row_once(tmp_path, accumulation):
    rows = Dataset.from_dict({"input_ids": [[row] * n for row, n in enumerate(_LENGTHS)]})
    collate = lambda batch: {"input_ids": torch.tensor([row["input_ids"][:1] for row in batch])}
    names = {field.name for field in dataclasses.fields(TrainingArguments)}
    new = "train_sampling_strategy" in names
    grouped = {"train_sampling_strategy": "group_by_length"} if new else {"group_by_length": True}

    def train(resume = None, callbacks = None):
        args = TrainingArguments(
            output_dir = str(tmp_path),
            num_train_epochs = 3,
            per_device_train_batch_size = 2 // accumulation,
            gradient_accumulation_steps = accumulation,
            save_steps = 24,
            report_to = "none",
            use_cpu = True,
            seed = 321,
            disable_tqdm = True,
            **grouped,
        )
        trainer = Trainer(
            _Model(), args, train_dataset = rows, data_collator = collate, callbacks = callbacks
        )
        trainer.train(resume_from_checkpoint = resume)
        return trainer.model.seen

    whole = train()
    # 16 steps are an epoch, so 24 is the middle of the second one.
    first_part = train(callbacks = [_Stop()])
    assert first_part + train(str(tmp_path / "checkpoint-24")) == whole
