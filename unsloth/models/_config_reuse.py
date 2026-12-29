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
import weakref

__all__ = ["config_for_trainer", "config_values", "noting_config_changes", "set_by_caller"]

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
# id(config) -> (weak reference, {field: (caller's value, filled value)}, what the model decides).
# Kept off the config, which is saved in training_args.bin and sent to worker processes.
_FILLED = {}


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


def set_by_caller(config, name, value):
    """`__setattr__` of the patched configs: a value set after a trainer is the caller's, also when it is equal."""
    object.__setattr__(config, name, value)
    if id(config) in _FILLED:
        _FILLED[id(config)][1].pop(name, None)


def _callers_values(args, record):
    values = getattr(args, "__dict__", {})
    return {
        name: given
        for name, (given, filled) in record.items()
        if name in values and _same(values[name], filled)
    }


def config_for_trainer(args, model = None):
    """`args`, or a copy with the caller's values where an earlier trainer replaced them.

    A model with the limit and precision of the last one would get the same values again, so it keeps `args`."""
    _, record, decided_by = _FILLED.get(id(args), (None, None, None))
    if not record or os.environ.get("UNSLOTH_KEEP_TRAINER_CONFIG_VALUES", "0") == "1":
        return args
    if _FROM_MODEL.issuperset(record) and decided_by == _what_the_model_decides(model):
        return args
    given = _callers_values(args, record)
    args = copy.copy(args)
    args.__dict__.update(given)
    for name in _FROM_ROWS:
        args.__dict__.pop(name, None)
    return args


def config_values(args):
    """The caller's values of the fields a trainer may fill in, before it does."""
    values = getattr(args, "__dict__", {})
    _, record, _ = _FILLED.pop(id(args), (None, {}, None))
    return {name: values[name] for name in _FIELDS if name in values} | _callers_values(
        args, record
    )


@contextlib.contextmanager
def noting_config_changes(
    args,
    given,
    model = None,
):
    """Remember what this trainer replaced, also when it fails: a retry or the next trainer needs the caller's values."""
    try:
        yield
    finally:
        values = getattr(args, "__dict__", {})
        key = id(args)
        record = {
            name: (before, values.get(name))
            for name, before in given.items()
            if not _same(before, values.get(name))
        }
        if record:
            gone = weakref.ref(args, lambda _: _FILLED.pop(key, None))
            _FILLED[key] = (gone, record, _what_the_model_decides(model))
        else:
            _FILLED.pop(key, None)
