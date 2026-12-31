# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import dataclasses

import pytest
import torch
from accelerate.data_loader import prepare_data_loader, skip_first_batches
from datasets import Dataset
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_pt_utils import LengthGroupedSampler, get_length_grouped_indices

from unsloth.utils.token_budget import patch_length_grouped_samplers

patch_length_grouped_samplers()
_LENGTHS = [3 + (row * 7) % 23 for row in range(32)]
_NEW = "train_sampling_strategy" in {field.name for field in dataclasses.fields(TrainingArguments)}
_GROUPED = {"train_sampling_strategy": "group_by_length"} if _NEW else {"group_by_length": True}


class _Rows(list):
    def set_epoch(self, epoch):
        self.epochs = getattr(self, "epochs", []) + [epoch]


def _loader(rank, processes, **kwargs):
    torch.manual_seed(321)
    sampler = LengthGroupedSampler(2, lengths = _LENGTHS, generator = kwargs.pop("generator", None))
    loader = torch.utils.data.DataLoader(_Rows(range(32)), batch_size = 2, sampler = sampler)
    return prepare_data_loader(
        loader,
        num_processes = processes,
        process_index = rank,
        use_seedable_sampler = True,
        **{"put_on_device": False, **kwargs},
    )


def _batches(loader):
    return [batch.tolist() for batch in loader]


@pytest.mark.parametrize("processes", [1, 2, "dispatch"])
@pytest.mark.parametrize("late_zero", [False, True], ids = ["", "accelerate_before_1.15"])
def test_a_resumed_loader_goes_on_in_its_epoch(processes, late_zero):
    second_epoch, kwargs = [], {}
    if processes == "dispatch":
        processes = 1
        kwargs = {"dispatch_batches": True, "put_on_device": True, "device": torch.device("cpu")}
    for rank in range(processes):
        loader = _loader(rank, processes, **kwargs)
        first = _batches(loader)
        torch.rand(5)
        loader.set_epoch(1)
        second = _batches(loader)
        assert first != second
        second_epoch += second

        resumed = _loader(rank, processes, **kwargs)
        if late_zero:
            resumed.set_epoch(1)
        resumed = skip_first_batches(resumed, 3)
        resumed.set_epoch(0 if late_zero else 1)
        assert _batches(resumed) == second[3:]
    assert sorted(sum(second_epoch, [])) == list(range(32))


class _ShuffledBatches(torch.utils.data.BatchSampler):
    seed = 0

    def __init__(self):
        super().__init__(range(32), 2, False)

    def set_epoch(self, epoch):
        self.seed = epoch

    def __iter__(self):
        order = torch.randperm(32, generator = torch.Generator().manual_seed(self.seed))
        return iter(order.view(-1, 2).tolist())


@pytest.mark.parametrize("processes", [1, 2])
@pytest.mark.parametrize("late_zero", [False, True], ids = ["", "accelerate_before_1.15"])
def test_a_batch_sampler_hears_the_epoch_through_the_wrappers(processes, late_zero):
    def prepared(rank):
        loader = torch.utils.data.DataLoader(range(32), batch_sampler = _ShuffledBatches())
        return prepare_data_loader(
            loader, num_processes = processes, process_index = rank, put_on_device = False
        )

    alone = _ShuffledBatches()
    alone.set_epoch(1)
    for rank in range(processes):
        loader = prepared(rank)
        loader.set_epoch(1)
        assert _batches(loader) == list(alone)[rank::processes]

        resumed = prepared(rank)
        if late_zero:
            resumed.set_epoch(1)
        resumed = skip_first_batches(resumed, 3)
        resumed.set_epoch(0 if late_zero else 1)
        assert _batches(resumed) == list(alone)[rank::processes][3:]


@pytest.mark.parametrize("processes", [1, 2, "dispatch"])
def test_a_batch_sampler_that_wraps_another_keeps_its_own_epochs(processes):
    class EveryOrderTwice(torch.utils.data.BatchSampler):
        def __init__(self):
            self.batch_sampler, self.batch_size, self.drop_last = _ShuffledBatches(), 2, False
            self.epochs = []

        def set_epoch(self, epoch):
            self.epochs.append(epoch)
            self.batch_sampler.set_epoch(epoch // 2)

        def __iter__(self):
            return iter(self.batch_sampler)

        def __len__(self):
            return len(self.batch_sampler)

    batches = EveryOrderTwice()
    loader = torch.utils.data.DataLoader(range(32), batch_sampler = batches)
    dispatch = processes == "dispatch"
    loader = prepare_data_loader(
        loader,
        num_processes = 1 if dispatch else processes,
        process_index = 0,
        dispatch_batches = dispatch,
        put_on_device = dispatch,
        device = torch.device("cpu"),
    )
    for epoch in (0, 1, 2, 3, 1, 0):
        loader.set_epoch(epoch)
        assert batches.batch_sampler.seed == epoch // 2
    assert batches.epochs == [0, 1, 2, 3, 1, 0]


@pytest.mark.parametrize("processes", [1, 2])
@pytest.mark.parametrize("late_zero", [False, True], ids = ["", "accelerate_before_1.15"])
def test_a_resumed_tensor_parallel_loader_goes_on_in_its_epoch(processes, late_zero):
    from types import SimpleNamespace

    from unsloth.models import tp_native

    args = SimpleNamespace(train_batch_size = 2, seed = 321, data_seed = None)
    for rank in range(processes):

        def prepared():
            sampler = LengthGroupedSampler(2, lengths = _LENGTHS)
            sampler = tp_native._tp_fix_train_sampler(sampler, args, processes, rank)
            loader = torch.utils.data.DataLoader(range(32), batch_size = 2, sampler = sampler)
            loader = prepare_data_loader(
                loader, num_processes = processes, process_index = rank, put_on_device = False
            )
            tp_native._tp_forward_set_epoch(loader)
            return loader

        loader = prepared()
        loader.set_epoch(1)
        second = _batches(loader)
        resumed = prepared()
        if late_zero:
            resumed.set_epoch(1)
        resumed = skip_first_batches(resumed, 3)
        resumed.set_epoch(0 if late_zero else 1)  # Transformers 5.0 to 5.16 tell only this loader
        assert _batches(resumed) == second[3:]


@pytest.mark.parametrize("processes", [1, 2])
def test_skipping_batches_keeps_the_epoch_with_an_older_accelerate(monkeypatch, processes):
    from transformers import trainer

    from unsloth.utils import token_budget

    def before_1_15(dataloader, num_batches = 0):
        shortened = skip_first_batches(dataloader, num_batches)
        shortened.iteration = 0
        return shortened

    monkeypatch.setattr(trainer, "skip_first_batches", before_1_15)
    token_budget._keep_the_epoch_when_batches_are_skipped()

    def prepared():
        torch.manual_seed(321)
        loader = torch.utils.data.DataLoader(range(32), batch_size = 2, shuffle = True)
        return prepare_data_loader(
            loader,
            num_processes = processes,
            process_index = 0,
            put_on_device = False,
            use_seedable_sampler = True,
        )

    loader = prepared()
    loader.set_epoch(1)
    second = _batches(loader)
    resumed = prepared()
    resumed.set_epoch(1)
    torch.rand(5)
    assert _batches(trainer.skip_first_batches(resumed, 3)) == second[3:]
    assert _batches(before_1_15(prepared(), 3)) != second[3:]


def test_the_second_epoch_runs_after_a_negative_torch_seed():
    with torch.random.fork_rng(devices = []):
        torch.manual_seed(-1)
        loader = torch.utils.data.DataLoader(
            _Rows(range(32)), batch_size = 2, sampler = LengthGroupedSampler(2, lengths = _LENGTHS)
        )
        loader = prepare_data_loader(loader, num_processes = 1, process_index = 0, put_on_device = False)
        first = sum(_batches(loader), [])
        loader.set_epoch(1)
        second = sum(_batches(loader), [])
    assert sorted(first) == sorted(second) == list(range(32)) and first != second


def test_the_first_epoch_and_a_given_generator_are_as_before():
    torch.manual_seed(321)
    want = get_length_grouped_indices(_LENGTHS, 2)
    torch.manual_seed(321)
    assert list(LengthGroupedSampler(2, lengths = _LENGTHS)) == want
    own = _loader(0, 1, generator = torch.Generator().manual_seed(321))
    own.set_epoch(1)
    assert sum(_batches(own), []) == want


@pytest.mark.parametrize("processes", [1, 2])
def test_the_dataset_still_hears_the_epoch(processes):
    loader = _loader(0, processes)
    loader.set_epoch(1)
    _batches(loader)
    assert set(loader.dataset.epochs) == {1}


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


def test_an_evaluation_sampler_is_left_alone(tmp_path):
    args = TrainingArguments(output_dir = str(tmp_path), use_cpu = True, report_to = "none", **_GROUPED)
    rows = Dataset.from_dict({"input_ids": [[row] * n for row, n in enumerate(_LENGTHS)]})
    trainer = Trainer(_Model(), args, train_dataset = rows, eval_dataset = rows)
    sampler = trainer._get_eval_sampler(rows)
    assert type(sampler) is LengthGroupedSampler
    sampler.generator, sampler._unsloth_epoch = None, 1
    torch.manual_seed(5)
    got = list(sampler)
    torch.manual_seed(5)
    assert got == get_length_grouped_indices(_LENGTHS, sampler.batch_size)


@pytest.mark.parametrize("dispatch", [False, True])
@pytest.mark.parametrize("accumulation", [1, 2])
def test_a_resumed_training_run_sees_every_row_once(tmp_path, accumulation, dispatch):
    rows = Dataset.from_dict({"input_ids": [[row] * n for row, n in enumerate(_LENGTHS)]})
    collate = lambda batch: {"input_ids": torch.tensor([row["input_ids"][:1] for row in batch])}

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
            accelerator_config = {"dispatch_batches": dispatch},
            **_GROUPED,
        )
        trainer = Trainer(
            _Model(), args, train_dataset = rows, data_collator = collate, callbacks = callbacks
        )
        trainer.train(resume_from_checkpoint = resume)
        return trainer.model.seen

    whole = train()
    first_part = train(callbacks = [_Stop()])
    assert first_part + train(str(tmp_path / "checkpoint-24")) == whole
