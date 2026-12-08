# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Can this GPU run a LoRA frozen-base precision? (ok, reason) answers for callers that offer the choice
(Studio, notebooks) before a model loads. The same checks the loader runs, so a yes here is not refused later."""

from __future__ import annotations

from typing import Optional, Tuple

__all__ = ["fp8_lora_available", "int8_lora_available"]


def _cuda_device(device):
    """(torch.device('cuda', i), None) for device / None (the current GPU), else (None, why not)."""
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
    """Whether LoRA on this GPU can run the rotated int8 frozen base (UNSLOTH_LORA_BASE_INT8=1 /
    float8_training = 'int8_lora'): (True, '') or (False, why not)."""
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
    """Whether LoRA on this GPU can run the fp8 frozen base when asked for explicitly
    (float8_training = 'fp8_lora'): (True, '') or (False, why not)."""
    dev, why = _cuda_device(device)
    if dev is None:
        return False, why
    try:
        import contextlib
        import io
        from ..models.float8_training import resolve_fp8_lora

        # A question, not a load: drop the resolver's "running it as requested" note.
        with contextlib.redirect_stdout(io.StringIO()):
            resolve_fp8_lora("fp8_lora", gpu = _gpu_class_of(dev))
    except ValueError as exc:  # PrecisionRefused is a ValueError
        return False, str(exc)
    except Exception as exc:
        return False, f"the fp8 LoRA check failed ({type(exc).__name__}: {exc})"
    return True, ""
