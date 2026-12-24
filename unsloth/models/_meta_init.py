# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Build a model on meta without allocating its large tables. Copy of unsloth_zoo.meta_init, for older unsloth_zoo."""

import contextlib

import torch
from torch.overrides import TorchFunctionMode

__all__ = ["init_empty_weights_no_alloc"]

_META_EMPTY_MIN_BYTES = 256 << 20


class _LargeEmptyOnMeta(TorchFunctionMode):
    """`torch.empty` without a device builds large tensors on meta (this thread only)."""

    def __torch_function__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        kwargs = dict(kwargs or {})
        if func is torch.empty and kwargs.get("device") is None and kwargs.get("out") is None:
            meta = func(*args, **{**kwargs, "device": "meta", "pin_memory": False})
            if meta.numel() * meta.element_size() >= _META_EMPTY_MIN_BYTES:
                return meta
        return func(*args, **kwargs)


@contextlib.contextmanager
def init_empty_weights_no_alloc():
    """accelerate's `init_empty_weights(include_buffers = False)`, which allocates each parameter in RAM first, except
    that large parameters skip the RAM. Buffers and small tensors stay real."""
    from accelerate import init_empty_weights
    with init_empty_weights(include_buffers = False), _LargeEmptyOnMeta():
        yield
