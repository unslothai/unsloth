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
    """set_epoch for TRL's RepeatSampler: consecutive epochs continue its stream, a jump redraws skipped permutations."""
    previous, state = getattr(sampler, "_unsloth_epoch_state", (0, None))
    epoch = int(epoch)
    if state is not None and epoch == previous:
        sampler.generator.set_state(state)
        return
    if state is None and epoch == 0:
        sampler._unsloth_epoch_state = (0, sampler.generator.get_state())
        return
    if state is None or epoch != previous + 1:
        sampler.generator.manual_seed(sampler.seed)
        for _ in range(epoch):
            torch.randperm(sampler.num_samples, generator = sampler.generator)
    sampler._unsloth_epoch_state = (epoch, sampler.generator.get_state())


def _is_trl_repeat_sampler(sampler):
    return any(
        c.__name__ == "RepeatSampler" and c.__module__.startswith("trl.")
        for c in type(sampler).__mro__
    )


def make_repeat_sampler_resumable(sampler):
    if (
        _is_trl_repeat_sampler(sampler)
        and not hasattr(sampler, "set_epoch")
        and getattr(sampler, "shuffle", False)
        and getattr(sampler, "seed", None) is not None
        and isinstance(getattr(sampler, "generator", None), torch.Generator)
        and isinstance(getattr(sampler, "num_samples", None), int)
    ):
        sampler.set_epoch = functools.partial(repeat_sampler_set_epoch, sampler)
    return sampler


def forward_repeat_sampler_set_epoch(dataloader):
    """Multi process: give BatchSamplerShard the sampler's set_epoch; a resumed Trainer calls it on the shard only."""
    shard = getattr(dataloader, "batch_sampler", None)
    sampler = getattr(getattr(shard, "batch_sampler", None), "sampler", None)
    if (
        shard is not None
        and not hasattr(shard, "set_epoch")
        and _is_trl_repeat_sampler(sampler)
        and hasattr(sampler, "set_epoch")
    ):
        shard.set_epoch = sampler.set_epoch
    return dataloader
