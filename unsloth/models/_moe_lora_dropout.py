# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""lora_dropout with PEFT `target_parameters` (fused MoE expert LoRA).

PEFT's ParamWrapper raises ``ValueError`` for any nonzero ``lora_dropout``: dropout cannot be factored out of a
weight delta. get_peft_model auto-adds expert LoRA through target_parameters on MoE models, so a common
``lora_dropout = 0.05`` crashed there. Such adapters now train with ``lora_dropout = 0``.
"""

__all__ = ["lora_config_dropout"]


def lora_config_dropout(
    lora_dropout,
    target_parameters,
    notice = True,
):
    """The lora_dropout to give LoraConfig: 0 when expert parameters are targeted, else unchanged."""
    if not target_parameters or not lora_dropout:
        return lora_dropout
    if notice:
        print(
            f"Unsloth: lora_dropout = {lora_dropout} is not supported with MoE expert LoRA "
            "(target_parameters); training with lora_dropout = 0."
        )
    return 0.0
