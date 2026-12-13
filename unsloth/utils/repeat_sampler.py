# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Resumable epochs for TRL's RepeatSampler (GRPO / RLOO train sampler).

RepeatSampler draws one randperm per epoch from a private seeded generator and has no set_epoch. On resume the
Trainer jumps straight to the saved epoch and restores only the global RNG, so the private generator restarted at
the first permutation: a resumed epoch replayed an earlier epoch's prompt order (prompts trained twice, others
skipped)."""

import functools

import torch

__all__ = [
    "repeat_sampler_set_epoch",
    "make_repeat_sampler_resumable",
    "forward_repeat_sampler_set_epoch",
]


def repeat_sampler_set_epoch(sampler, epoch):
    """set_epoch for TRL's RepeatSampler. Consecutive epochs keep TRL's own continuous stream (uninterrupted runs
    are unchanged); a jump reseeds and discards the skipped permutations; repeated calls for one epoch are
    idempotent (the Trainer and Accelerate both call it)."""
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
    """Give a stock shuffled, seeded TRL RepeatSampler a set_epoch; anything else is returned untouched."""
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
    """Multi process: Accelerate wraps the batch sampler in a BatchSamplerShard, which has no set_epoch. On resume
    skip_first_batches wraps that shard again, so DataLoaderShard.set_epoch no longer reaches the sampler; the
    Trainer then forwards set_epoch to the shard only (transformers 5.x). Give the shard the sampler's set_epoch."""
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
