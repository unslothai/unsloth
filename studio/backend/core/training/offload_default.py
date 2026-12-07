# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The offload_layers a run gets when nobody chose one.

Auto sizes the swap to the run and swaps nothing when the model fits, so it costs nothing on a card
with room. Left off, a run that does not fit is not refused: Windows spills it into system RAM and a
step takes minutes instead of seconds. So an unset offload_layers means Auto wherever Auto can run
and 0 everywhere else; an explicit 0 (or a count) is always kept.
"""

from typing import Any, Optional, Union

OffloadLayers = Union[int, str]


def checkpointing_is_off(value: Any) -> bool:
    """Block Swap refuses a swapped layer without gradient checkpointing."""
    if isinstance(value, str):
        return value.strip().lower() in ("false", "0", "no", "none", "off")
    return value is False


def nvidia_single_gpu_supports_offload(gpu_count: Optional[int] = None) -> bool:
    """One NVIDIA CUDA card that is not an integrated (shared-memory) part. ROCm, XPU, MLX, CPU,
    several cards and unified-memory parts keep the old default: their swap rules differ and are
    only reached by asking for offload."""
    try:
        import torch

        if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
            return False
        count = torch.cuda.device_count() if gpu_count is None else gpu_count
        if count != 1:
            return False
        props = torch.cuda.get_device_properties(0)
        return not getattr(props, "is_integrated", False)
    except Exception:
        return False


def default_offload_layers(
    *,
    full_finetuning: bool,
    use_gradient_checkpointing: Any,
    is_dataset_audio: bool = False,
    gpu_ids: Optional[list] = None,
    hardware_supported: Optional[bool] = None,
) -> OffloadLayers:
    """ "auto" when this load can swap layers, else 0."""
    if full_finetuning or is_dataset_audio or checkpointing_is_off(use_gradient_checkpointing):
        return 0
    if gpu_ids is not None and len(gpu_ids) > 1:
        return 0
    if hardware_supported is None:
        hardware_supported = nvidia_single_gpu_supports_offload(len(gpu_ids) if gpu_ids else None)
    return "auto" if hardware_supported else 0
