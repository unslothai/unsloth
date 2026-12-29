# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One trainer config used for several trainers: what one trainer fills in for its model stays with that trainer.

The first trainer keeps the caller's own object, so `trainer.args is args` holds. A later trainer that is given a
config with values from an earlier one gets a shallow copy with the caller's values back, unless its model would lead
to the same values again. Packing, padding_free, the batch shape and ddp_find_unused_parameters have their own reset
where they are set. UNSLOTH_KEEP_TRAINER_CONFIG_VALUES=1 keeps the values of the first trainer.
"""

import contextlib
import copy
import os

__all__ = ["config_for_trainer", "config_values", "noting_config_changes"]

# What the generated trainers set from the model (or the device), and from the dataset or the trainer's own class.
_FROM_MODEL = frozenset(
    (
        "max_length",
        "max_seq_length",
        "max_prompt_length",
        "fp16",
        "bf16",
        "fp16_full_eval",
        "bf16_full_eval",
        "mixed_precision",
        "per_device_eval_batch_size",
        "eval_accumulation_steps",
        "gradient_checkpointing",
        "activation_checkpointing",
        "use_vllm",
        "vllm_mode",
        "vllm_enable_sleep_mode",
        "top_k",
    )
)
_FIELDS = (
    *sorted(_FROM_MODEL),
    "remove_unused_columns",
    "dataset_text_field",
    "dataset_kwargs",
    "generation_kwargs",
)
# Read from the train rows of the trainer that set them.
_FROM_ROWS = ("_unsloth_completion_only_loss", "_unsloth_resolved_completion_only")
_RECORD = "_unsloth_config_given"


def _same(a, b):
    try:
        return a is b or (type(a) is type(b) and bool(a == b))
    except Exception:
        return False


def _what_the_model_decides(model):
    config = getattr(model, "config", None)
    dtype = getattr(config, "dtype", None) or getattr(config, "torch_dtype", None)
    names = (
        "max_seq_length",
        "_unsloth_forced_float32",
        "_unsloth_full_finetuning",
        "_unsloth_user_float32",
        "_unsloth_gradient_checkpointing",
    )
    return (
        model if isinstance(model, str) else None,
        str(dtype),
        getattr(model, "vllm_engine", None) is not None,
        *(getattr(model, name, None) for name in names),
    )


def config_for_trainer(args, model = None):
    """`args`, or a copy with the caller's values where an earlier trainer replaced them.

    A model with the limit and precision of the last one would get the same values again, so it keeps `args`."""
    noted = getattr(args, "__dict__", {}).get(_RECORD)
    if not noted or os.environ.get("UNSLOTH_KEEP_TRAINER_CONFIG_VALUES", "0") == "1":
        return args
    record, decided_by = noted
    if _FROM_MODEL.issuperset(record) and decided_by == _what_the_model_decides(model):
        return args
    args = copy.copy(args)
    values = args.__dict__
    del values[_RECORD]
    for name in _FROM_ROWS:
        values.pop(name, None)
    for name, (given, filled) in record.items():
        # A value the caller changed in between is the caller's.
        if name in values and _same(values[name], filled):
            values[name] = given
    return args


def config_values(args):
    """The fields a trainer may fill in, before it does."""
    values = getattr(args, "__dict__", {})
    return {name: values[name] for name in _FIELDS if name in values}


@contextlib.contextmanager
def noting_config_changes(
    args,
    given,
    model = None,
):
    # After the trainer is built, also when that fails: trainers that build on another one pass the config on.
    try:
        yield
    finally:
        _note_config_changes(args, given, model)


def _note_config_changes(args, given, model):
    """Keep on the config what this trainer replaced, for the next trainer built from it."""
    values = getattr(args, "__dict__", None)
    if values is None:
        return
    record = dict((values.get(_RECORD) or ({},))[0])
    for name, before in given.items():
        now = values.get(name)
        if name in record and _same(record[name][1], before):
            before = record[name][0]
        if _same(before, now):
            record.pop(name, None)
        else:
            record[name] = (before, now)
    if record:
        values[_RECORD] = (record, _what_the_model_decides(model))
    else:
        values.pop(_RECORD, None)
