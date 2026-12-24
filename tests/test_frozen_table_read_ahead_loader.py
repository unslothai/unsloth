# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The training dataloader tells the frozen tables which rows the next batch looks up. CPU only."""

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.models import _utils

fts = pytest.importorskip("unsloth_zoo.frozen_table_store")
needs_zoo = pytest.mark.skipif(
    not hasattr(fts, "frozen_table_read_ahead"), reason = "unsloth_zoo reads no rows ahead"
)


def _loader(**kwargs):
    rows = [torch.full((4,), i) for i in range(5)]
    return torch.utils.data.DataLoader(
        rows, batch_size = 1, collate_fn = lambda r: {"input_ids": torch.stack(r)}, **kwargs
    )


@needs_zoo
def test_a_batch_is_hinted_while_the_one_before_it_trains(monkeypatch):
    from accelerate.data_loader import DataLoaderShard

    seen = []
    monkeypatch.setattr(fts, "frozen_table_read_ahead", lambda model: seen.append)
    base = _loader()
    loader = DataLoaderShard(base.dataset, batch_size = 1, collate_fn = base.collate_fn)
    assert _utils._read_tables_ahead(loader, torch.nn.Linear(1, 1))
    got = []
    for step, batch in enumerate(loader):
        got.append(int(batch["input_ids"][0, 0]))
        assert len(seen) == min(step + 2, 5)
    assert got == [0, 1, 2, 3, 4]


@needs_zoo
def test_models_without_a_host_table_keep_their_collator(monkeypatch):
    loader = _loader()
    collate = loader.collate_fn
    assert not _utils._read_tables_ahead(loader, torch.nn.Linear(1, 1))
    monkeypatch.setattr(fts, "frozen_table_read_ahead", lambda model: print)
    assert not _utils._read_tables_ahead(_loader(num_workers = 2), torch.nn.Linear(1, 1))
    assert loader.collate_fn is collate


@needs_zoo
def test_a_streaming_dataset_without_a_length_is_read_ahead(monkeypatch):
    from accelerate.data_loader import DataLoaderShard

    class Stream(torch.utils.data.IterableDataset):
        def __iter__(self):
            return iter(torch.arange(3))

    model, seen = torch.nn.Linear(1, 1), []
    assert not _utils._read_tables_ahead(DataLoaderShard(Stream()), model)
    monkeypatch.setattr(fts, "frozen_table_read_ahead", lambda model: seen.append)
    loader = DataLoaderShard(Stream())
    assert _utils._read_tables_ahead(loader, model)
    assert len(list(loader)) == len(seen) == 3


def test_the_trainer_asks_once():
    class Trainer:
        def get_train_dataloader(self):
            return "loader"

        def get_eval_dataloader(self, eval_dataset = None):
            return eval_dataset

    _utils._patch_dataloaders_table_read_ahead(Trainer)
    patched = Trainer.get_train_dataloader, Trainer.get_eval_dataloader
    _utils._patch_dataloaders_table_read_ahead(Trainer)
    assert (Trainer.get_train_dataloader, Trainer.get_eval_dataloader) == patched
    assert Trainer().get_train_dataloader() == "loader"
    assert Trainer().get_eval_dataloader("evals") == "evals"
