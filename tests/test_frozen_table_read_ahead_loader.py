# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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


def _hinted_run(monkeypatch, prefetched):
    """Batches, hints and the order of both, for a table model whose batches go through the length buckets."""
    import threading

    from accelerate.data_loader import DataLoaderShard

    from unsloth.models import _batch_prefetch as prefetch
    from unsloth.models import _block_compile as block_compile

    events, padded_on, state = [], [], {"extra": 0}

    def pad(
        model, batch, **kwargs
    ):  # the padding follows the trainer's state, as the CUDA graph verdict does
        padded_on.append(threading.current_thread() is threading.main_thread())
        return {k: torch.nn.functional.pad(v, (0, state["extra"])) for k, v in batch.items()}

    def hint(batch):
        assert threading.current_thread() is threading.main_thread()
        events.append(("hint", int(batch["input_ids"][0, 0]), batch["input_ids"].shape[1]))

    monkeypatch.setattr(block_compile, "bucket_training_inputs", pad)
    monkeypatch.setattr(fts, "frozen_table_read_ahead", lambda model: hint)

    class Trainer:
        model, args = torch.nn.Linear(1, 1), None

    trainer = Trainer()
    rows = [torch.full((4,), i) for i in range(24)]
    collated_on = set()

    def collate(features):
        collated_on.add(threading.current_thread() is threading.main_thread())
        return {"input_ids": torch.stack(features)}

    loader = DataLoaderShard(
        rows, batch_size = 2, collate_fn = block_compile._BucketCollator(collate, trainer)
    )
    assert _utils._read_tables_ahead(loader, trainer.model)
    run = prefetch._Run("on", 3)
    if prefetched:
        assert prefetch.attach(loader, run)
    batches, window = [], iter(loader)
    for step in range(4):  # 3 accumulation steps
        for batch in [next(window) for _ in range(3)]:
            events.append(("train", int(batch["input_ids"][0, 0]), batch["input_ids"].shape[1]))
            batches.append(batch["input_ids"])
        if run.iterator is not None:
            run.iterator.wait_idle()
        state["extra"] += 1
    window.close()
    run.close()
    assert set(padded_on) == {True}
    assert collated_on == ({True, False} if prefetched else {True})
    return batches, events


@needs_zoo
def test_the_batch_thread_keeps_the_hints_and_the_padding(monkeypatch):
    with monkeypatch.context() as patch:
        batches, events = _hinted_run(patch, prefetched = False)
    with monkeypatch.context() as patch:
        ahead, ahead_events = _hinted_run(patch, prefetched = True)
    assert len(batches) == len(ahead) == 12
    assert all(torch.equal(a, b) for a, b in zip(batches, ahead))
    assert (
        ahead_events == events
    )  # the same hints at the same points: no more rows in flight than without the thread
    for i in range(12):
        hints = [n for n, e in enumerate(events) if e[:2] == ("hint", 2 * i)]
        assert len(hints) == 1
        trained = next(n for n, e in enumerate(events) if e[:2] == ("train", 2 * i))
        assert sum(e[0] == "train" for e in events[hints[0] : trained]) >= (1 if i else 0)
