# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.


import functools
import threading

import torch

__all__ = ["patch_peft_weight_metadata_reads", "weight_metadata"]

_READING = threading.local()


def weight_metadata(
    packed,
    shape,
    dtype,
    device = None,
):
    """Values are not real: for PEFT metadata reads only."""
    # Dynamo guards on _READING, unset in autograd's thread: a checkpoint recompute would run another graph.
    if torch.compiler.is_compiling():
        return None
    if not getattr(_READING, "depth", 0) or hasattr(packed, "device_mesh"):
        return None
    return torch.zeros((), dtype = dtype, device = device or packed.device).expand(tuple(shape))


def _metadata_only(original):
    if original is None or getattr(original, "_unsloth_weight_metadata", False):
        return original

    @functools.wraps(original)
    def reads_metadata(*args, **kwargs):
        _READING.depth = getattr(_READING, "depth", 0) + 1
        try:
            return original(*args, **kwargs)
        finally:
            _READING.depth -= 1

    reads_metadata._unsloth_weight_metadata = True
    return reads_metadata


def patch_peft_weight_metadata_reads():
    """Only readers that never use a value: DoRA and inits that factor the base weight run outside them."""
    try:
        from peft.tuners.lora import layer, model
        from peft.tuners.tuners_utils import BaseTunerLayer
    except Exception:
        return False
    for owner, name in (
        (model, "dispatch_torchao"),
        (model.LoraModel, "_replace_module"),
        (layer, "_get_in_out_features"),
        (BaseTunerLayer, "_move_adapter_to_device_of_base_layer"),
    ):
        original = getattr(owner, name, None)
        if original is not None:
            setattr(owner, name, _metadata_only(original))
    return True


patch_peft_weight_metadata_reads()
