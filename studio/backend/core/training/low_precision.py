# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from collections import Counter
from typing import Any

# from_pretrained kwargs per precision; core handles each in unsloth/models/{loader_utils,float8_training,onthefly_quant}.py
LORA_BASE_PRECISION_LOAD_KWARGS: dict[str, dict[str, Any]] = {
    "fp8": {"load_in_4bit": False, "load_in_fp8": True},
    "fp8_block": {"load_in_4bit": False, "load_in_fp8": "block"},
    "fp8_lora": {"load_in_4bit": False, "float8_training": "fp8_lora"},
    "nvfp4": {"load_in_4bit": "nvfp4"},
    "mxfp4": {"load_in_4bit": "mxfp4"},
}

# Quantized layer and weight class names, matched by name so torchao need not be imported.
_MODULE_MARKERS = ("FakeQuantized", "Float8", "NVFP4", "Mxfp4", "MXFP4", "Fp8", "FP8")


def low_precision_module_counts(model: Any) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for module in model.modules():
        name = type(module).__name__
        if "_unsloth_fp8_lora" in getattr(module, "__dict__", {}):
            # fp8_lora keeps the base's class; get_peft_model attaches its state as this attribute.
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
