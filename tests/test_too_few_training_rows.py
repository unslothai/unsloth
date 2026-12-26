# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A dataset that filtering left empty, or smaller than one full batch, stops with a message, not after 0 steps."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("unsloth_zoo")

import unsloth  # noqa: F401, E402
from datasets import Dataset  # noqa: E402
from torch.utils.data import DataLoader, Sampler  # noqa: E402
from transformers import Trainer, TrainingArguments  # noqa: E402
from unsloth.import_fixes import name_empty_train_dataset, refuse_empty_train_dataset  # noqa: E402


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


def _trainer(
    tmp_path,
    rows,
    cls = Trainer,
    **options,
):
    defaults = dict(
        per_device_train_batch_size = 4,
        max_steps = 2,
        report_to = "none",
        save_strategy = "no",
        use_cpu = True,
    )
    args = TrainingArguments(str(tmp_path), **{**defaults, **options})
    return cls(_Model(), args, train_dataset = rows)


def test_an_empty_dataset_is_named_and_streams_are_left_alone():
    with pytest.raises(ValueError, match = "train_dataset has no rows"):
        refuse_empty_train_dataset(_rows(0))
    for dataset in (None, _rows(4).to_iterable_dataset(), _rows(1)):
        refuse_empty_train_dataset(dataset)


def test_an_empty_dataset_is_named_only_when_creating_the_trainer_fails():
    class ReadsTheFirstRow:
        def __init__(
            self,
            model,
            args = None,
            train_dataset = None,
        ):
            next(iter(train_dataset))

    class Forwards(ReadsTheFirstRow):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

    class BringsItsOwnRows:
        def __init__(
            self,
            model,
            args = None,
            train_dataset = None,
        ):
            pass

    name_empty_train_dataset(Forwards)
    with pytest.raises(ValueError, match = "train_dataset has no rows"):
        Forwards(None, train_dataset = _rows(0))
    for cls in (ReadsTheFirstRow, BringsItsOwnRows):
        name_empty_train_dataset(cls)
    with pytest.raises(ValueError, match = "train_dataset has no rows"):
        ReadsTheFirstRow(None, None, _rows(0))
    with pytest.raises(TypeError):
        ReadsTheFirstRow(None, unknown = 1, train_dataset = _rows(1))
    BringsItsOwnRows(None, train_dataset = _rows(0))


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


class _Replay(Sampler):
    def __iter__(self):
        return iter([0, 1, 2] * 4)

    def __len__(self):
        return 12


class _Curriculum(Sampler):
    """Has no length."""

    def __iter__(self):
        return iter([0] * 16)


@pytest.mark.parametrize("sampler", [_Replay, _Curriculum])
@pytest.mark.parametrize("grpo", [False, True])
def test_a_custom_sampler_still_trains(tmp_path, sampler, grpo):
    class Custom(Trainer):
        num_generations = 2

        def _get_train_sampler(self, dataset = None):
            return sampler()

    trainer = _trainer(tmp_path, _rows(3), Custom, dataloader_drop_last = not grpo)
    if grpo:
        trainer.args.generation_batch_size = 8
    trainer.train()
    assert trainer.state.global_step == 2
    assert "get_train_dataloader" not in vars(trainer)


@pytest.mark.parametrize("count", [0, 3])
def test_a_trainer_with_its_own_dataloader_still_trains(tmp_path, count):
    class Own(Trainer):
        def get_train_dataloader(self):
            return DataLoader(_rows(8), batch_size = 4, collate_fn = self.data_collator)

    trainer = _trainer(tmp_path, _rows(count), Own, dataloader_drop_last = True)
    trainer.train()
    assert trainer.state.global_step == 2


def test_resume_keeps_the_smaller_batch_it_found(tmp_path):
    options = dict(dataloader_drop_last = True, auto_find_batch_size = True)
    first = dict(
        per_device_train_batch_size = 2,
        max_steps = 1,
        save_strategy = "steps",
        save_steps = 1,
        save_only_model = True,
    )
    _trainer(tmp_path, _rows(3), **options, **first).train()
    trainer = _trainer(tmp_path, _rows(3), max_steps = 3, **options)
    trainer.train(resume_from_checkpoint = True)
    assert trainer.state.global_step == 3


@pytest.mark.parametrize(
    "split, count, trains", [(True, 4, True), (True, 3, False), (False, 5, False), (False, 8, True)]
)
def test_the_batch_is_counted_over_every_process(split, count, trains):
    from types import SimpleNamespace

    from accelerate.data_loader import prepare_data_loader
    from unsloth.import_fixes import _refuse_zero_batches

    loader = prepare_data_loader(
        DataLoader(_rows(count), batch_size = 4, shuffle = True, drop_last = True),
        num_processes = 2,
        process_index = 0,
        split_batches = split,
        put_on_device = False,
    )
    assert (len(loader) > 0) == trains
    trainer = SimpleNamespace(accelerator = SimpleNamespace(num_processes = 2))
    if trains:
        _refuse_zero_batches(trainer, loader)
        return
    with pytest.raises(ValueError, match = f"one full batch takes {4 if split else 8} rows"):
        _refuse_zero_batches(trainer, loader)
