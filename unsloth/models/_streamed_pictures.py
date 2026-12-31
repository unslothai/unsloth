# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Streamed batches with pictures reach the model whole.

For a streamed dataset Accelerate makes the batches in one process and cuts every tensor to that process's number of
rows, even with a single process. Pixels have no row per text: a Qwen3-VL picture is hundreds of patches.
"""

import functools
import logging

import torch

__all__ = ["keep_streamed_pictures_whole"]

logger = logging.getLogger("unsloth")


def _reads_pictures(collator):
    """Vision collators of Unsloth and TRL and their subclasses, also inside Unsloth's own wrappers."""
    for wrapped in ("inner", "media"):
        collator = getattr(collator, wrapped, None) or collator
    names = [cls.__name__ for cls in collator.__class__.__mro__]
    return any("Vision" in name and "Collator" in name for name in names)


class _OneStream(torch.utils.data.IterableDataset):
    """Hides the files of a stream: Accelerate would give each process its own, so some end early and others hang."""

    def __init__(self, rows):
        self.rows = rows

    def set_epoch(self, epoch):
        self.rows.set_epoch(epoch)

    def __iter__(self):
        count = 0
        for row in self.rows:
            count += 1
            yield row
        if torch.utils.data.get_worker_info() is None:
            self._leave_filler_out_of_metrics(count)

    def _leave_filler_out_of_metrics(self, count):
        from accelerate.state import GradientState

        loader = GradientState().active_dataloader
        shard = getattr(loader, "dataset", None)
        if getattr(shard, "dataset", None) is self and not shard.drop_last:
            processes = 1 if shard.split_batches else shard.num_processes
            loader.remainder = count % (shard.batch_size * processes)


def _shuffles(stream):
    """The state of every random generator in the stream."""
    states, todo = [], [stream]
    while todo:
        part = todo.pop()
        generator = getattr(part, "generator", None)
        if hasattr(generator, "bit_generator"):
            states.append(generator.bit_generator.state)
        for name in ("_ex_iterable", "ex_iterable", "_shuffling"):
            todo.append(getattr(part, name, None))
        todo.extend(getattr(part, "ex_iterables", None) or ())
        todo = [part for part in todo if part is not None]
    return states


def _same_in_every_process(stream):
    from accelerate.utils import gather_object
    every = gather_object([repr(_shuffles(stream))])
    return all(states == every[0] for states in every)


def _share_one_stream(accelerator, dispatch):
    prepare = accelerator.prepare_data_loader

    @functools.wraps(prepare)
    def prepare_data_loader(loader, *args, **kwargs):
        from datasets import IterableDataset
        if accelerator.num_processes > 1 and isinstance(loader.dataset, IterableDataset):
            if _same_in_every_process(loader.dataset):
                # DataLoader refuses a plain assignment; Accelerate builds a new one from this attribute.
                loader.__dict__["dataset"] = _OneStream(loader.dataset)
            else:
                logger.warning(
                    "Unsloth: this streamed dataset is shuffled without a seed, so each process reads it in another "
                    "order and its pictures cannot be shared out by row. Use shuffle(seed = 3407)."
                )
                accelerator.dataloader_config.dispatch_batches = dispatch
        return prepare(loader, *args, **kwargs)

    return prepare_data_loader


def keep_streamed_pictures_whole(Trainer):
    """Each process makes its own batches if they hold pictures, as it does for datasets that are not streamed."""

    def whole(original, training):
        @functools.wraps(original)
        def get_dataloader(self, *args, **kwargs):
            accelerator = getattr(self, "accelerator", None)
            config = getattr(accelerator, "dataloader_config", None)
            dispatch = getattr(config, "dispatch_batches", False)
            # Newer TRL sets False for a streamed training set: each process trains on its own files, but evaluation
            # stops when one process has more batches than another.
            if (
                config is None
                or (training and dispatch is False)
                or not _reads_pictures(getattr(self, "data_collator", None))
            ):
                return original(self, *args, **kwargs)
            if dispatch:
                logger.warning(
                    "Unsloth: dispatch_batches = True cuts pictures by the number of rows, so it is off for this vision "
                    "dataset: each process makes its own batches."
                )
            before = vars(accelerator).get("prepare_data_loader")
            config.dispatch_batches = False
            accelerator.prepare_data_loader = _share_one_stream(accelerator, dispatch)
            try:
                return original(self, *args, **kwargs)
            finally:
                del accelerator.prepare_data_loader
                if before is not None:
                    accelerator.prepare_data_loader = before
                config.dispatch_batches = dispatch

        get_dataloader._unsloth_pictures_whole = True
        return get_dataloader

    for name in ("get_train_dataloader", "get_eval_dataloader", "get_test_dataloader"):
        original = getattr(Trainer, name, None)
        if original is not None and not getattr(original, "_unsloth_pictures_whole", False):
            setattr(Trainer, name, whole(original, training = name == "get_train_dataloader"))
