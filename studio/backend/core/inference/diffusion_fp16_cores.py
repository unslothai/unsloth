# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GPUs whose tensor cores take float16 but not bfloat16 or float32 (Volta, Turing: V100, T4, RTX 20)."""

from __future__ import annotations

from typing import Any

# Half of float16's range: the other half is room for rounding.
LIMIT = 32768.0
# TU11x reports the Turing capability without tensor cores, and its float16 is unreliable.
_NO_TENSOR_CORES = (
    "1660",
    "1650",
    "1630",
    "T400",
    "T500",
    "T550",
    "T600",
    "MX450",
    "MX550",
    "30HX",
    "T1000",
    "T1200",
    "T2000",
)


def card_has_only_fp16_tensor_cores(device: Any) -> bool:
    from .diffusion_flux3_half_attn import fp16_only_tensor_core_gpu

    if not fp16_only_tensor_core_gpu(device):
        return False
    import torch

    name = torch.cuda.get_device_name(torch.device(device))
    return not any(part in name for part in _NO_TENSOR_CORES)
