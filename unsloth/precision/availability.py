# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Runs the loader's own checks, so a yes here is not refused later."""

from __future__ import annotations

from typing import Optional, Tuple

__all__ = ["fp8_lora_available", "int8_lora_available"]


def _cuda_device(device):
    import torch
    try:
        if not torch.cuda.is_available():
            return None, "no CUDA or ROCm GPU is visible"
        if device is None:
            return torch.device("cuda", torch.cuda.current_device()), None
        if isinstance(device, int):
            device = torch.device("cuda", device)
        device = torch.device(device)
        if device.type != "cuda":
            return None, f"{device} is not a CUDA or ROCm GPU"
        index = device.index if device.index is not None else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            return None, f"there is no GPU {index}"
        return torch.device("cuda", index), None
    except Exception as exc:
        return None, f"the GPU could not be read ({type(exc).__name__}: {exc})"


def _gpu_class_of(device) -> Optional[str]:
    from .hardware import current_gpu_class
    return current_gpu_class(device)


def int8_lora_available(device = None) -> Tuple[bool, str]:
    """(True, '') or (False, why not) for the rotated int8 frozen base."""
    dev, why = _cuda_device(device)
    if dev is None:
        return False, why
    try:
        from ..models.float8_training import int8_lora_unavailable
        why = int8_lora_unavailable(_gpu_class_of(dev), device = dev)
    except Exception as exc:
        return False, f"the int8 LoRA check failed ({type(exc).__name__}: {exc})"
    return (why is None), (why or "")


def fp8_lora_available(device = None) -> Tuple[bool, str]:
    """(True, '') or (False, why not) for an explicitly requested fp8 frozen base."""
    dev, why = _cuda_device(device)
    if dev is None:
        return False, why
    try:
        from ..models.float8_training import resolve_fp8_lora

        # A question, not a load: no "running it as requested" note.
        resolve_fp8_lora("fp8_lora", gpu = _gpu_class_of(dev), quiet = True)
    except ValueError as exc:  # PrecisionRefused is a ValueError
        return False, str(exc)
    except Exception as exc:
        return False, f"the fp8 LoRA check failed ({type(exc).__name__}: {exc})"
    return True, ""
