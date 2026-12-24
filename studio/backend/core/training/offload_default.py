# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unset is Auto where possible: an Off run that does not fit is not refused; on Windows it spills to RAM and crawls."""

from typing import Any, Optional, Union

OffloadLayers = Union[int, str]


def checkpointing_is_off(value: Any) -> bool:
    """Block Swap refuses a swapped layer without gradient checkpointing."""
    if isinstance(value, str):
        return value.strip().lower() in ("false", "0", "no", "none", "off")
    return value is False


def _torch_is_rocm(torch) -> bool:
    # AMD SDK / Radeon wheels leave torch.version.hip unset; the tag is in __version__.
    return (
        bool(getattr(torch.version, "hip", None))
        or "rocm" in str(getattr(torch, "__version__", "") or "").lower()
    )


def _rocm_device_is_unified(props: Any) -> bool:
    """An APU (or a part the classifier fails on) shares host RAM, so swapping to host frees nothing.
    Same classifier as the device list's unified_memory flag, which the training page reads."""
    try:
        from utils.hardware.hardware import _rocm_props_unified_status
        return _rocm_props_unified_status(props) is not False
    except Exception:
        return True


def single_gpu_supports_offload(gpu_count: Optional[int] = None) -> bool:
    """One discrete CUDA or ROCm card, as install_block_swap accepts; unified memory has nothing to swap to."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        count = torch.cuda.device_count() if gpu_count is None else gpu_count
        if count != 1:
            return False
        props = torch.cuda.get_device_properties(0)
        if getattr(props, "is_integrated", False):
            return False
        if _torch_is_rocm(torch):
            return not _rocm_device_is_unified(props)
        return True
    except Exception:
        return False


# The name this check shipped with, when only NVIDIA counted.
nvidia_single_gpu_supports_offload = single_gpu_supports_offload


def default_offload_layers(
    *,
    full_finetuning: bool,
    use_gradient_checkpointing: Any,
    is_dataset_audio: bool = False,
    gpu_ids: Optional[list] = None,
    hardware_supported: Optional[bool] = None,
) -> OffloadLayers:
    if full_finetuning or is_dataset_audio or checkpointing_is_off(use_gradient_checkpointing):
        return 0
    if gpu_ids is not None and len(gpu_ids) > 1:
        return 0
    if hardware_supported is None:
        hardware_supported = single_gpu_supports_offload(len(gpu_ids) if gpu_ids else None)
    return "auto" if hardware_supported else 0
