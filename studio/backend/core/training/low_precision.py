# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unsloth's low-bit LoRA bases and QAT schemes as Studio passes them to from_pretrained / get_peft_model."""

from __future__ import annotations

from collections import Counter
from typing import Any

# TrainingStartRequest.lora_base_precision -> FastLanguageModel / FastVisionModel.from_pretrained arguments.
# fp8 / fp8_block: unsloth/models/loader_utils.py _get_fp8_mode_and_check_settings (compute capability 9.0+).
# fp8_lora: unsloth/models/float8_training.py resolve_fp8_lora (compute capability 8.9+).
# nvfp4 / mxfp4: unsloth/models/onthefly_quant.py normalize_lowbit_flags (W4A16 quantized while loading).
LORA_BASE_PRECISION_LOAD_KWARGS: dict[str, dict[str, Any]] = {
    "fp8": {"load_in_4bit": False, "load_in_fp8": True},
    "fp8_block": {"load_in_4bit": False, "load_in_fp8": "block"},
    "fp8_lora": {"load_in_4bit": False, "float8_training": "fp8_lora"},
    "nvfp4": {"load_in_4bit": "nvfp4"},
    "mxfp4": {"load_in_4bit": "mxfp4"},
}

# Layer classes and weight tensor subclasses these options put in a model, by name (no torchao import needed).
_MODULE_MARKERS = ("FakeQuantized", "Float8", "NVFP4", "Mxfp4", "MXFP4", "Fp8", "FP8")


def low_precision_module_counts(model: Any) -> dict[str, int]:
    """Counts of the low-precision layer classes and weight types in `model`: the proof an option engaged."""
    counts: Counter[str] = Counter()
    for module in model.modules():
        name = type(module).__name__
        if "_unsloth_fp8_lora" in getattr(module, "__dict__", {}):
            # float8_training = "fp8_lora": the frozen base keeps its class, get_peft_model attaches the fp8 state.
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
