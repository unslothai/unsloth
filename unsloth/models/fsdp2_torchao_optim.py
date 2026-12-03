# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchao's low-bit Adam / AdamW (8-bit, 4-bit, fp8) on DTensor weights (native FSDP2).

Two torchao / torch issues break the first step of a sharded run:
- The state classes' `aten.view.default` handler (DTensor.from_local calls it) builds the view with the
  default float32 appearance dtype. For bfloat16 / float16 weights the DTensor state's local tensor is then a
  view of another dtype, and torch.compile's fake tensor conversion calls `aten.view.dtype`, which torchao
  does not implement (NotImplementedError at step 1). The view now keeps its source's dtype.
- torch's AOTAutograd cache keys a DTensor input without the class of its local tensor, so a compiled step
  for one state class (say 8-bit) is loaded for another (4-bit / fp8), in the same process or a later one
  sharing the cache directory, and fails (`wrong number of dimensions`, `no attribute 'qmap'`). The key now
  names the local class.
Nothing here imports torchao: it acts only on classes an existing optimizer already loaded.
"""

import hashlib
import sys

import torch

__all__ = ["prepare_torchao_dtensor_optimizer"]

_MARK = "_unsloth_torchao_dtensor_patch"
_STATE_CLASSES = (
    ("torchao.optim.subclass_8bit", "OptimState8bit"),
    ("torchao.optim.subclass_4bit", "OptimState4bit"),
    ("torchao.optim.subclass_fp8", "OptimStateFp8"),
)


def _torchao_low_bit(optimizer):
    return type(optimizer).__module__.startswith("torchao.") and hasattr(optimizer, "_new_buffer")


def _has_dtensor_params(optimizer):
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        return False
    return any(isinstance(p, DTensor) for group in optimizer.param_groups for p in group["params"])


def _keep_dtype(old, cls):
    def view(func, types, args, kwargs):
        out = old(func, types, args, kwargs)
        source = args[0]
        if type(out) is cls and out.dtype != source.dtype:
            names, attributes = out.__tensor_flatten__()
            # Every state class ends its flatten attributes with the appearance dtype.
            if attributes and isinstance(attributes[-1], torch.dtype):
                attributes = list(attributes)
                attributes[-1] = source.dtype
                out = cls.__tensor_unflatten__(
                    {name: getattr(out, name) for name in names},
                    attributes,
                    out.shape,
                    out.stride(),
                )
        return out

    setattr(view, _MARK, True)
    return view


def _patch_state_views():
    patched = 0
    view_op = torch.ops.aten.view.default
    for module_name, class_name in _STATE_CLASSES:
        cls = getattr(sys.modules.get(module_name), class_name, None)
        table = getattr(cls, "_ATEN_OP_TABLE", None)
        table = table.get(cls) if isinstance(table, dict) else None
        old = table.get(view_op) if isinstance(table, dict) else None
        if old is None:
            continue
        if not getattr(old, _MARK, False):
            table[view_op] = _keep_dtype(old, cls)
        patched += 1
    return patched


def _key_dtensor_by_local_class():
    """torch's AOTAutograd cache keys a DTensor by its spec, requires_grad and device only. Two DTensors whose
    local tensors are different subclasses (torchao's 8-bit and 4-bit states) then share a key, so the step
    compiled for one is loaded for the other. The key now also names the local tensor's class and its flatten
    attributes; a DTensor over a plain tensor keeps its key."""
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        return False
    original = getattr(DTensor, "_stable_hash_for_caching", None)
    if original is None:
        return False
    if getattr(original, _MARK, False):
        return True

    def _stable_hash_for_caching(self):
        key = original(self)
        local = getattr(self, "_local_tensor", None)
        flatten = getattr(local, "__tensor_flatten__", None)
        if local is None or type(local) is torch.Tensor or flatten is None:
            return key
        names, attributes = flatten()
        local_class = type(local)
        extra = f"{local_class.__module__}.{local_class.__qualname__}|{names}|{attributes}"
        return hashlib.blake2b((key + extra).encode(), digest_size = 16).hexdigest()

    setattr(_stable_hash_for_caching, _MARK, True)
    DTensor._stable_hash_for_caching = _stable_hash_for_caching
    return True


def prepare_torchao_dtensor_optimizer(optimizer):
    """For a torchao low-bit Adam over DTensor weights: keep the state's dtype through views and key cached
    compiled steps by the state's class. Returns True if the optimizer is one. Idempotent."""
    while isinstance(getattr(optimizer, "optimizer", None), torch.optim.Optimizer):
        optimizer = optimizer.optimizer
    if optimizer is None or not _torchao_low_bit(optimizer) or not _has_dtensor_params(optimizer):
        return False
    _patch_state_views()
    _key_dtensor_by_local_class()
    return True
