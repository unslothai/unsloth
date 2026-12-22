# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A GPU made of host memory: tensors created on or moved to "cuda" are host tensors with a tag. They
report device cuda:0, and an op that mixes tagged and untagged tensors raises, as a real GPU does.

Activate the CUDA spoof (tests/_zoo_aggressive_cuda_spoof.py) first, then enter FakeGPU()."""

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_leaves

_CUDA = torch.device("cuda", 0)
_CPU = torch.device("cpu")
_PROPERTIES = {torch.Tensor.device: _CUDA, torch.Tensor.is_cuda: True, torch.Tensor.is_cpu: False}
# Calls that may mix devices, or that only read or build tensors.
_MIXES = {
    "to",
    "cuda",
    "cpu",
    "copy_",
    "tensor",
    "as_tensor",
    "new_tensor",
    "__getitem__",
    "__setitem__",
    "__get__",
    "__set__",
    "_make_subclass",
}


def _tagged(tensor):
    return "_fake_gpu" in tensor.__dict__


def _device(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return _CUDA
    if isinstance(value, (str, torch.device)):
        device = torch.device(value)
        return _CUDA if device.type == "cuda" else device
    return None


class FakeGPU(TorchFunctionMode):
    def __torch_function__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        kwargs, args = dict(kwargs or {}), list(args)
        name = getattr(func, "__name__", "")
        this = args[0] if args and isinstance(args[0], torch.Tensor) else None
        if name == "__get__" and this is not None and _tagged(this):
            for attribute, value in _PROPERTIES.items():
                if getattr(func, "__self__", None) is attribute:
                    return value
        if name == "get_device" and this is not None:
            return 0 if _tagged(this) else -1

        # The device asked for: a device keyword, or .to(device / tensor), .cuda(), .cpu().
        target = _device(kwargs.get("device"))
        if target is not None:
            kwargs["device"] = _CPU if target == _CUDA else target
        if name == "cuda":
            func, args, kwargs, target = torch.Tensor.to, [this, _CPU], {}, _CUDA
        elif name == "cpu":
            target = _CPU
        elif name == "to":
            for i, value in enumerate(args[1:], 1):
                if isinstance(value, torch.Tensor):
                    target = _CUDA if _tagged(value) else _CPU
                elif _device(value) is not None:
                    target = _device(value)
                    args[i] = _CPU if target == _CUDA else target

        tensors = [t for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)]
        if name not in _MIXES and any(_tagged(t) for t in tensors):
            if any(not _tagged(t) and t.dim() > 0 for t in tensors):
                raise RuntimeError(
                    "Expected all tensors to be on the same device, but found at least two devices, "
                    f"cuda:0 and cpu! ({name})"
                )
        was_on_gpu = _tagged(this) if this is not None else any(_tagged(t) for t in tensors)
        on_gpu = was_on_gpu if target is None else target == _CUDA
        out = func(*args, **kwargs)
        if isinstance(out, torch.Tensor) and target is not None and _tagged(out) != on_gpu:
            # A move of a host tensor to the host returns the tensor itself: the "copy" is a new one.
            out = out.detach().clone() if any(out is t for t in tensors) or _tagged(out) else out
            out.__dict__.pop("_fake_gpu", None)
        if on_gpu:
            for tensor in tree_leaves(out):
                if isinstance(tensor, torch.Tensor):
                    tensor._fake_gpu = True
        return out
