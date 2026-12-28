# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import inspect

import torch


def non_reentrant_checkpoint(original, offload_hooks = None):
    """Dynamo splits kwargs by checkpoint's signature: keep it."""

    try:
        takes_respect_hooks = (
            "respect_saved_tensors_hooks" in inspect.signature(original).parameters
        )
    except (TypeError, ValueError):
        takes_respect_hooks = False

    def _nonre_checkpoint(function, *args, **kwargs):
        kwargs["use_reentrant"] = False
        if offload_hooks is None or torch.compiler.is_compiling():
            return original(function, *args, **kwargs)
        if takes_respect_hooks and kwargs.get("context_fn") is not None:
            # torch 2.16 needs this set for SAC in offload hooks.
            kwargs.setdefault("respect_saved_tensors_hooks", False)
        with offload_hooks(function):
            return original(function, *args, **kwargs)

    try:
        _nonre_checkpoint.__signature__ = inspect.signature(original)
    except (TypeError, ValueError):
        pass
    _nonre_checkpoint._unsloth_original = original
    # This already offloads, so transformers' offload = True would nest it.
    _nonre_checkpoint._unsloth_offloads = offload_hooks is not None
    return _nonre_checkpoint
