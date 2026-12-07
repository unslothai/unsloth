# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
from collections import Counter
from typing import Any

LORA_BASE_PRECISION_LOAD_KWARGS: dict[str, dict[str, Any]] = {
    "fp8": {"load_in_4bit": False, "load_in_fp8": True},
    "fp8_block": {"load_in_4bit": False, "load_in_fp8": "block"},
    "fp8_lora": {"load_in_4bit": False, "float8_training": "fp8_lora"},
    "nvfp4": {"load_in_4bit": "nvfp4"},
    "mxfp4": {"load_in_4bit": "mxfp4"},
}

# Full Finetuning: the float8_training recipe Core trains the Linear layers with.
FULL_FINETUNING_PRECISION_RECIPES: dict[str, str] = {"int8": "int8"}


def full_finetuning_precision_load_kwargs(precision: str) -> dict[str, Any]:
    """from_pretrained kwargs for a Full Finetuning precision; raises when the installed Core lacks it."""
    recipe = FULL_FINETUNING_PRECISION_RECIPES[precision]
    try:
        from unsloth.models.float8_training import resolve_float8_training
        resolved = resolve_float8_training(recipe)
    except (ImportError, ValueError):
        resolved = None
    if resolved is None:
        raise RuntimeError(
            f"full_finetuning_precision '{precision}' needs a newer Unsloth with float8_training = "
            f"'{recipe}'. Update with `unsloth studio update`, or pick 'default'."
        )
    return {"float8_training": recipe}


def core_has_int8_full_finetuning() -> bool:
    """Whether the installed Core ships the int8 full finetuning kernels. Torch-free: a file check, since
    importing unsloth would load torch on a polled status route."""
    import importlib.util

    try:
        spec = importlib.util.find_spec("unsloth")
    except (ImportError, ValueError):
        return False
    for root in (spec.submodule_search_locations or []) if spec else []:
        if os.path.isfile(os.path.join(root, "kernels", "int8_training.py")):
            return True
    return False


# Matched by class name so torchao need not be imported.
_MODULE_MARKERS = (
    "FakeQuantized",
    "Float8",
    "NVFP4",
    "Mxfp4",
    "MXFP4",
    "Fp8",
    "FP8",
    "Int8Training",
)


def low_precision_module_counts(model: Any) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for module in model.modules():
        name = type(module).__name__
        if "_unsloth_fp8_lora" in getattr(module, "__dict__", {}):
            # fp8_lora keeps the base class; get_peft_model sets this attribute.
            counts[f"{name}[fp8_lora]"] += 1
            continue
        if any(marker in name for marker in _MODULE_MARKERS):
            counts[name] += 1
            continue
        weight = getattr(module, "weight", None)
        weight_type = type(weight).__name__ if weight is not None else ""
        dtype = str(getattr(weight, "dtype", ""))
        if any(marker in weight_type for marker in _MODULE_MARKERS):
            counts[f"{name}[{weight_type}]"] += 1
        elif "float8" in dtype:
            counts[f"{name}[{dtype.replace('torch.', '')}]"] += 1
    return dict(counts)
