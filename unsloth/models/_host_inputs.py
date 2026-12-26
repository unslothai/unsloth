# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import torch

__all__ = ["_inputs_to_model_card"]


def _inputs_to_model_card(model, *inputs):
    """Inputs in host RAM, as the tokenizer returns them, go to the card the model runs on, as in transformers'
    prepare_inputs_for_generation. Anything else stays where it is."""
    if not any(isinstance(x, torch.Tensor) and x.device.type == "cpu" for x in inputs):
        return inputs
    device = getattr(model, "device", None)
    if not isinstance(device, torch.device) or device.type in ("cpu", "meta"):
        return inputs
    return tuple(
        x.to(device) if isinstance(x, torch.Tensor) and x.device.type == "cpu" else x
        for x in inputs
    )
