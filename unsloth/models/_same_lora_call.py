# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Recognizes a FastModel.get_peft_model call that repeats the one which made the model's LoRA."""

import dataclasses
import enum
import functools
import weakref

import torch
from peft import PeftModel
from peft.tuners.tuners_utils import BaseTunerLayer

__all__ = [
    "lora_call_signature",
    "remember_lora_call",
    "remember_renamed_lora",
    "same_lora_call",
]

_PLAIN = (type(None), bool, int, float, complex, str, bytes, range, torch.dtype, torch.device)
_MAX_DEPTH = 8

# Beside the model, not on it: an attribute would go into pickles and be read through an outer PeftModel.
_CALLS = weakref.WeakKeyDictionary()


def lora_call_signature(value, depth = 0):
    """Comparable copy of plain settings; anything else (tensor, array, model) equals nothing, so it is refused."""
    kind = type(value)
    if kind in _PLAIN or isinstance(value, enum.Enum):
        return kind, value
    if depth < _MAX_DEPTH:
        if kind in (list, tuple):
            return kind, tuple(lora_call_signature(v, depth + 1) for v in value)
        if kind in (set, frozenset):
            return kind, frozenset(lora_call_signature(v, depth + 1) for v in value)
        if kind is dict:
            # Ordered: PEFT takes the first rank_pattern entry that matches.
            return kind, tuple(
                (lora_call_signature(k, depth + 1), lora_call_signature(v, depth + 1))
                for k, v in value.items()
            )
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return kind, tuple(
                (f.name, lora_call_signature(getattr(value, f.name, None), depth + 1))
                for f in dataclasses.fields(value)
            )
    return object()


def _lora_state(model):
    """Active adapters, their config objects and what trains; None when there is no LoRA or it is merged."""
    names = tuple(model.active_adapters)
    configs = [model.peft_config.get(name) for name in names]
    if not names or None in configs:
        return None
    if any(isinstance(m, BaseTunerLayer) and m.merged_adapters for m in model.modules()):
        return None
    trainable = frozenset(name for name, p in model.named_parameters() if p.requires_grad)
    return names, [id(config) for config in configs], hash(trainable), configs


def remember_lora_call(model, signature):
    if isinstance(model, PeftModel) and (state := _lora_state(model)) is not None:
        _CALLS[model] = signature, state


def remember_renamed_lora(get_peft_model):
    """Grouping split experts, after get_peft_model, puts their LoRA into stacks with other names."""

    @functools.wraps(get_peft_model)
    def wrapper(*args, **kwargs):
        model = get_peft_model(*args, **kwargs)
        if isinstance(model, PeftModel) and model in _CALLS:
            remember_lora_call(model, _CALLS[model][0])
        return model

    return wrapper


def same_lora_call(model, signature):
    if not isinstance(model, PeftModel) or model not in _CALLS:
        return False
    made_by, state = _CALLS[model]
    now = _lora_state(model)
    return made_by == signature and now is not None and now[:3] == state[:3]
