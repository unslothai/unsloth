# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""bitsandbytes 4-bit image pipelines on a GPU with float16 tensor cores and no bfloat16 (Volta, Turing).

The published 4-bit files store ``bnb_4bit_compute_dtype: bfloat16`` and the loaders keep it whatever dtype the pipeline
runs in, so every 4-bit layer casts to a format these cards only emulate. Those layers compute in float16 instead: as
they are in a float16 pipeline, and scaled (``diffusion_fp16_cores``) in a float32 pipeline or a bfloat16 text encoder.
``UNSLOTH_DIFFUSION_BNB_FP16_COMPUTE=0`` keeps the stored dtype."""

from __future__ import annotations

import os
import sys
import types
from typing import Any, Optional
from .diffusion_fp16_cores import card_has_only_fp16_tensor_cores, scaled_matmul

BNB_FP16_COMPUTE_ENV = "UNSLOTH_DIFFUSION_BNB_FP16_COMPUTE"


def disabled() -> bool:
    return (os.environ.get(BNB_FP16_COMPUTE_ENV) or "").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


def _forward(self: Any, x: Any) -> Any:
    import torch

    stock = type(self).forward
    if x.dtype == torch.float16 or self.compute_dtype != torch.float16 or x.numel() == 0:
        return stock(self, x)

    # a weight that lost its quant state in a move takes the layer's, as the stock forward does
    state = getattr(self.weight, "quant_state", None) or self.quant_state

    def dense() -> Any:
        return sys.modules["bitsandbytes"].functional.dequantize_4bit(self.weight.data, state)

    # A move keeps the quant state object; requantizing (a LoRA merged or unmerged) makes a new one.
    return scaled_matmul(self, x, lambda half: stock(self, half), dense, version = state)


def install_bnb_fp16_compute(
    pipe: Any,
    device: Any,
    logger: Optional[Any] = None,
    explicit_off: bool = False,
) -> int:
    """Number of 4-bit layers moved from bfloat16 to float16 compute. Before offload hooks: they capture ``forward``."""
    linear_cls = getattr(getattr(sys.modules.get("bitsandbytes"), "nn", None), "Linear4bit", None)
    if (
        linear_cls is None
        or explicit_off
        or disabled()
        or not card_has_only_fp16_tensor_cores(device)
    ):
        return 0
    import torch

    moved: dict[str, int] = {}
    for name, component in dict(getattr(pipe, "components", None) or {}).items():
        if not callable(getattr(component, "modules", None)):
            continue
        for module in component.modules():
            if isinstance(module, linear_cls) and module.compute_dtype == torch.bfloat16:
                module.compute_dtype = torch.float16
                module.forward = types.MethodType(_forward, module)
                moved[name] = moved.get(name, 0) + 1
    if moved and logger is not None:
        logger.info(
            "diffusion.bnb_fp16_compute: 4-bit layers stored for bfloat16 compute in float16, which this card has "
            "tensor cores for (%s)",
            ", ".join(f"{name} {count}" for name, count in moved.items()),
        )
    return sum(moved.values())
