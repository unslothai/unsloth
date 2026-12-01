# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_GLOBAL_BATCH_SIZE=<N> (opt-in): keep the global batch when the number of data parallel GPUs changes.

The global batch is per_device_train_batch_size x gradient_accumulation_steps x data parallel ranks, so the same
script on 1, 2 or 8 GPUs trains with a different effective batch (and a different learning-rate / step count
trade-off). With this set, Trainer.__init__ derives gradient_accumulation_steps = N / (per_device x dp ranks),
overriding the configured value. Tensor / pipeline parallel peers share a batch and context parallel peers split
one sequence, so only the data parallel dimension counts. GRPO-style configs (steps_per_generation) are left alone. When N is not a multiple of per_device x dp, the
nearest gradient_accumulation_steps (at least 1) is used and the global batch that results is printed.
"""

import os

__all__ = ["global_batch_gradient_accumulation", "apply_global_batch_size"]

ENV = "UNSLOTH_GLOBAL_BATCH_SIZE"


def global_batch_gradient_accumulation(global_batch, per_device, dp):
    """-> (gradient_accumulation_steps, resulting global batch). Rounds to the nearest step count, ties up."""
    global_batch, per_device, dp = int(global_batch), int(per_device), int(dp)
    if global_batch < 1 or per_device < 1 or dp < 1:
        raise ValueError(
            f"global batch {global_batch}, per-device batch {per_device} and dp {dp} must be >= 1"
        )
    per_step = per_device * dp
    ga = max(1, (2 * global_batch + per_step) // (2 * per_step))
    return ga, ga * per_step


def _requested(environ):
    raw = str(environ.get(ENV, "")).strip()
    if raw in ("", "0"):
        return None
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(
            f"Unsloth: {ENV}={raw!r} must be a positive integer (unset or 0 turns it off)."
        )
    return value


def _data_parallel_ranks(training_args, tp_env, environ):
    if tp_env is not None and getattr(tp_env, "dp", None):
        return max(1, int(tp_env.dp))
    try:
        world = int(environ.get("WORLD_SIZE", "1") or 1)
    except ValueError:
        world = 1
    cp = getattr(training_args, "context_parallel_size", 1) or 1
    try:
        cp = int(cp)
    except (TypeError, ValueError):
        cp = 1
    return max(1, world // max(1, cp))


def apply_global_batch_size(
    training_args,
    tp_env = None,
    environ = None,
):
    """Before Trainer.__init__: set training_args.gradient_accumulation_steps for UNSLOTH_GLOBAL_BATCH_SIZE.
    Returns (gradient_accumulation_steps, global batch) when it applied, else None."""
    environ = os.environ if environ is None else environ
    target = _requested(environ)
    if target is None or training_args is None:
        return None
    rank0 = str(environ.get("RANK", "0")).strip() in ("", "0")
    if getattr(training_args, "steps_per_generation", None) is not None:
        # GRPO-style configs sized their generation batch from gradient_accumulation_steps at construction.
        if rank0:
            print(
                f"Unsloth: {ENV} is not applied to {type(training_args).__name__} (its generation batch is fixed)."
            )
        return None
    per_device = int(getattr(training_args, "per_device_train_batch_size", 1) or 1)
    dp = _data_parallel_ranks(training_args, tp_env, environ)
    ga, actual = global_batch_gradient_accumulation(target, per_device, dp)
    before = getattr(training_args, "gradient_accumulation_steps", None)
    training_args.gradient_accumulation_steps = ga
    if rank0:
        note = (
            ""
            if actual == target
            else f" ({target} is not a multiple of {per_device * dp}: global batch {actual})"
        )
        print(
            f"Unsloth: {ENV}={target}: gradient_accumulation_steps {before} -> {ga} for per_device_train_batch_size "
            f"{per_device} x {dp} data parallel rank{'s' if dp != 1 else ''}{note}."
        )
    return ga, actual
