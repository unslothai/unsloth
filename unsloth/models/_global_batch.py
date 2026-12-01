# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_GLOBAL_BATCH_SIZE=<N> (opt-in): Trainer.__init__ sets gradient_accumulation_steps to
N / (per_device_train_batch_size x data parallel ranks), nearest step count, so the global batch survives a GPU
count change. Tensor / pipeline / context parallel peers share a batch: only data parallel ranks count."""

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


def _refresh_deepspeed_config(training_args):
    # TrainingArguments.__post_init__ filled the DeepSpeed config from the old value; rebuild it as
    # transformers' hyperparameter search does (a numeric ds value now mismatches and is refused there).
    from accelerate.utils import DeepSpeedPlugin
    from transformers.integrations.deepspeed import HfTrainerDeepSpeedConfig

    training_args.hf_deepspeed_config = HfTrainerDeepSpeedConfig(training_args.deepspeed)
    training_args.hf_deepspeed_config.trainer_config_process(training_args)
    training_args.deepspeed_plugin = DeepSpeedPlugin(hf_ds_config = training_args.hf_deepspeed_config)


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
    if getattr(training_args, "hf_deepspeed_config", None) is not None and training_args.deepspeed:
        _refresh_deepspeed_config(training_args)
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
