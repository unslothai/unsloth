# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


import functools
import threading

import torch

__all__ = ["patch_peft_weight_metadata_reads", "unread_weights", "weight_metadata"]

_READING = threading.local()


def weight_metadata(
    packed,
    shape,
    dtype,
    device = None,
):
    """One-element stand-in (values are not real) while PEFT only reads metadata, else None: a real read decodes the
    matrix. `device`: layer's card when blocks sit in host RAM. Sharded weights decode: PEFT needs their DTensor type."""
    # A compiled layer must not read _READING: Dynamo guards on it, and a checkpoint recompute runs in autograd's thread,
    # where it is unset. The recompute then compiled and ran another graph than its forward (CheckpointError).
    if torch.compiler.is_compiling():
        return None
    unread = getattr(_READING, "unread", ())
    if not (getattr(_READING, "depth", 0) or any(packed is other for other in unread)):
        return None
    if hasattr(packed, "device_mesh"):
        return None
    return torch.zeros((), dtype = dtype, device = device or packed.device).expand(tuple(shape))


def unread_weights(packed = ()):
    """Until the next call, `.weight` of the layers that own these `weight_packed` tensors is a stand-in: for a caller
    that hands the matrix to something that will not look at it."""
    _READING.unread = tuple(packed)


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
    """Only readers that never use a value: DoRA and the inits that factor the base weight run outside them."""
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
