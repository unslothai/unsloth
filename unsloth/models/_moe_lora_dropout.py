# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# PEFT's ParamWrapper (target_parameters, fused MoE experts) raises for any lora_dropout != 0.

__all__ = ["lora_config_dropout"]


def lora_config_dropout(
    lora_dropout,
    target_parameters,
    notice = True,
):
    if not target_parameters or not lora_dropout:
        return lora_dropout
    if notice:
        print(
            f"Unsloth: lora_dropout = {lora_dropout} is not supported with MoE expert LoRA "
            "(target_parameters); training with lora_dropout = 0."
        )
    return 0.0
