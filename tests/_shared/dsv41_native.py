# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.


def native_experts_forward(modeling):
    """zoo may patch it"""
    for value in vars(modeling._DeepseekV41Experts).values():
        if getattr(value, "__qualname__", "") == "_DeepseekV41Experts.forward":
            return value
    raise AssertionError(
        "unsloth/models/deepseek_v41/modeling.py no longer defines _DeepseekV41Experts.forward"
    )
