# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""UNSLOTH_FORCE_CUSTOM_DTYPE code fields run only if this process set the value."""

__all__ = [
    "register_custom_dtype",
    "trusted_custom_dtype",
    "neutralize_inherited_custom_dtype",
    "resolve_dtype",
    "DTYPE_ALIASES",
    "cast_mixed_linear_inputs",
]

import os

import torch

# A table, not eval: the field must only name a dtype.
DTYPE_ALIASES = {
    "None": None,
    "none": None,
    "": None,
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "torch.float32": torch.float32,
    "torch.float64": torch.float64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}

# unsloth_zoo==2026.8.15 still evals dtype fields, and eval("fp16") is a NameError.
_CANONICAL_DTYPE_NAMES = {
    None: "None",
    torch.float16: "torch.float16",
    torch.bfloat16: "torch.bfloat16",
    torch.float32: "torch.float32",
    torch.float64: "torch.float64",
}

_ENV_KEY = "UNSLOTH_FORCE_CUSTOM_DTYPE"

# Not cleared, since a model can be loaded more than once.
_REGISTERED = set()


def resolve_dtype(text):
    key = str(text).strip()
    if key not in DTYPE_ALIASES:
        raise ValueError(
            f"Unsloth: `{_ENV_KEY}` names an unsupported dtype `{key}`.\n"
            f"Supported: {sorted(x for x in DTYPE_ALIASES if x)}"
        )
    return DTYPE_ALIASES[key]


def register_custom_dtype(value):
    _REGISTERED.add(value)
    os.environ[_ENV_KEY] = value
    return value


def neutralize_inherited_custom_dtype():
    """Rewrites an inherited value so no reader can eval it; all five fields must stay."""
    value = os.environ.get(_ENV_KEY, "")
    if value == "" or value in _REGISTERED:
        return value
    if value.count(";") < 4:
        os.environ.pop(_ENV_KEY, None)
        return ""
    checker, dtype, bnb_compute_dtype, _custom_datatype, _execute_code = value.split(";", 4)

    def named(field):
        key = field.strip()
        if key == "":
            return ""
        if key not in DTYPE_ALIASES:
            return "None"
        return _CANONICAL_DTYPE_NAMES.get(DTYPE_ALIASES[key], "None")

    sanitized = ";".join([checker, named(dtype), named(bnb_compute_dtype), "", ""])
    os.environ[_ENV_KEY] = sanitized
    return sanitized


def trusted_custom_dtype():
    """If code_is_trusted is False, drop the two code fields."""
    value = os.environ.get(_ENV_KEY, "")
    if value == "":
        return "", False
    return value, value in _REGISTERED


def _autocast_enabled(device_type):
    try:
        return torch.is_autocast_enabled(device_type)
    except TypeError:
        # torch < 2.4 takes no device argument and answers for CUDA only.
        return torch.is_autocast_enabled()


def _cast_input_to_weight_dtype(module, args):
    if not args:
        return None
    x = args[0]
    weight = module.weight
    if (
        not isinstance(x, torch.Tensor)
        or not x.is_floating_point()
        or x.dtype == weight.dtype
        or _autocast_enabled(x.device.type)
    ):
        return None
    return (x.to(weight.dtype),) + tuple(args[1:])


_INPUT_CAST_DTYPES = frozenset((torch.float16, torch.bfloat16, torch.float32))


def cast_mixed_linear_inputs(model, load_dtype):
    hooked = 0
    for module in model.modules():
        if not isinstance(module, torch.nn.Linear) or getattr(
            module, "_unsloth_casts_input_dtype", False
        ):
            continue
        weight = getattr(module, "weight", None)
        # FP8 linears keep float8 weights and quantize their own input.
        if (
            not isinstance(weight, torch.Tensor)
            or weight.dtype not in _INPUT_CAST_DTYPES
            or weight.dtype == load_dtype
        ):
            continue
        module.register_forward_pre_hook(_cast_input_to_weight_dtype)
        module._unsloth_casts_input_dtype = True
        hooked += 1
    return hooked


# On import, before either package reads the variable.
neutralize_inherited_custom_dtype()
