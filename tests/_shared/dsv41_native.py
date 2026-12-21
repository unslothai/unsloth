# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Unsloth's own DSV4.1 experts forward, for tests that measure it after zoo may have replaced it."""


def native_experts_forward(modeling):
    """zoo's patch_deepseek_v41_moe swaps _DeepseekV41Experts.forward process-wide and keeps the
    original on the class under another name, so look it up by qualified name."""
    for value in vars(modeling._DeepseekV41Experts).values():
        if getattr(value, "__qualname__", "") == "_DeepseekV41Experts.forward":
            return value
    raise AssertionError(
        "unsloth/models/deepseek_v41/modeling.py no longer defines _DeepseekV41Experts.forward"
    )
