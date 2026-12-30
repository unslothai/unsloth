# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# One config for several trainers: what a trainer fills in for its model stays with that trainer.

import contextlib
import copy
import os
import weakref

__all__ = ["config_for_trainer", "config_values", "noting_config_changes", "set_by_caller"]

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
        "_unsloth_gradient_checkpointing_explicit",
        "pad_to_multiple_of",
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
# Resolved from each trainer's train rows, so a copied config drops them.
_FROM_ROWS = ("_unsloth_completion_only_loss", "_unsloth_resolved_completion_only")
# Two names of one setting since Transformers 5.23.
_CHECKPOINTING = ("gradient_checkpointing", "activation_checkpointing")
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
        getattr(config, "_attn_implementation", None),
        getattr(getattr(config, "text_config", None), "_attn_implementation", None),
        *(getattr(model, name, None) for name in names),
    )


def set_by_caller(config, name, value):
    object.__setattr__(config, name, value)
    if id(config) not in _FILLED:
        return
    record = _FILLED[id(config)][1]
    record.pop(name, None)
    if name in _CHECKPOINTING:
        record.pop("_unsloth_gradient_checkpointing_explicit", None)
        for other in _CHECKPOINTING:
            if record.pop(other, None) is not None:
                object.__setattr__(config, other, value)


def _callers_values(args, record):
    values = getattr(args, "__dict__", {})
    return {
        name: given
        for name, (given, filled) in record.items()
        if name in values and _same(values[name], filled)
    }


def config_for_trainer(args, model = None):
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
    try:
        yield
    finally:
        values = getattr(args, "__dict__", {})
        key = id(args)
        record = {
            name: (
                before,
                copy.copy(values.get(name)),
            )
            for name, before in given.items()
            if not _same(before, values.get(name))
        }
        if record:
            gone = weakref.ref(args, lambda _: _FILLED.pop(key, None))
            _FILLED[key] = (gone, record, _what_the_model_decides(model))
        else:
            _FILLED.pop(key, None)
