# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Resumable epochs for TRL's RepeatSampler (no set_epoch): a resume replayed an earlier epoch's prompt order."""

import functools

import torch

__all__ = [
    "repeat_sampler_set_epoch",
    "make_repeat_sampler_resumable",
    "forward_repeat_sampler_set_epoch",
]


def repeat_sampler_set_epoch(sampler, epoch):
    """Advance from the last recorded epoch and never rewind: Accelerate < 1.15 sends set_epoch(0) late."""
    previous, state = sampler._unsloth_epoch_state
    epoch = max(int(epoch), previous)
    sampler.generator.set_state(state)
    for _ in range(epoch - previous):
        torch.randperm(sampler.num_samples, generator = sampler.generator)
    sampler._unsloth_epoch_state = (epoch, sampler.generator.get_state())


def _is_trl_repeat_sampler(sampler):
    # The exact class: No-Positive-Resampling swaps in a subclass that draws extra permutations per epoch.
    cls = type(sampler)
    return cls.__name__ == "RepeatSampler" and cls.__module__.startswith("trl.")


def make_repeat_sampler_resumable(sampler):
    # A private hook, not a public set_epoch: accelerate would then skip the dataset's own set_epoch.
    if (
        _is_trl_repeat_sampler(sampler)
        and not hasattr(sampler, "set_epoch")
        and not hasattr(sampler, "_unsloth_set_epoch")
        and getattr(sampler, "shuffle", False)
        and getattr(sampler, "seed", None) is not None
        and isinstance(getattr(sampler, "generator", None), torch.Generator)
        and isinstance(getattr(sampler, "num_samples", None), int)
    ):
        sampler._unsloth_epoch_state = (0, torch.Generator().manual_seed(sampler.seed).get_state())
        sampler._unsloth_set_epoch = functools.partial(repeat_sampler_set_epoch, sampler)
    return sampler


def forward_repeat_sampler_set_epoch(dataloader):
    """Deliver the hook through the batch sampler (BatchSamplerShard or plain BatchSampler), which survives
    skip_first_batches; a batch sampler that already has set_epoch (the tensor parallel path) is left alone."""
    batch_sampler = getattr(dataloader, "batch_sampler", None)
    if batch_sampler is None or hasattr(batch_sampler, "set_epoch"):
        return dataloader
    inner = getattr(batch_sampler, "batch_sampler", None)
    sampler = getattr(batch_sampler if inner is None else inner, "sampler", None)
    hook = getattr(sampler, "_unsloth_set_epoch", None)
    if not _is_trl_repeat_sampler(sampler) or not callable(hook):
        return dataloader
    batch_sampler.set_epoch = hook
    batch_sampler._unsloth_set_epoch_forward = True
    # The tensor parallel bridge forwards on its own marker; set it too so either installed bridge delivers.
    batch_sampler._unsloth_tp_set_epoch_forward = True
    _install_skip_batch_sampler_set_epoch()
    return dataloader


def _install_skip_batch_sampler_set_epoch():
    try:
        from accelerate.data_loader import SkipBatchSampler
    except Exception:
        return
    if hasattr(SkipBatchSampler, "set_epoch"):
        return

    # Transformers 5.0-5.16 call set_epoch only on the skipped loader, and accelerate < 1.7 never looks inside the
    # SkipBatchSampler: forward to the marked batch samplers only.
    def _unsloth_skip_set_epoch(self, epoch):
        inner = getattr(self, "batch_sampler", None)
        if getattr(inner, "_unsloth_set_epoch_forward", False) or getattr(
            inner, "_unsloth_tp_set_epoch_forward", False
        ):
            inner.set_epoch(epoch)

    SkipBatchSampler.set_epoch = _unsloth_skip_set_epoch
