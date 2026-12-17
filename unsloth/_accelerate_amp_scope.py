# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Keep accelerate's mixed-precision forward wrapper inside the Trainer.

With bf16 / fp16 training, `Accelerator.prepare_model` replaces `model.forward` with an autocast +
`convert_outputs_to_fp32` wrapper and never removes it, so after `trainer.train()` every plain `model(...)`
still runs under autocast. A model saved and loaded again has no such wrapper. For checkpoints that keep
modules in float32 on purpose (Inkling 2's loop gates and router, float32 norms, a 4-bit base's float32
parts) autocast computes those in 16 bits, so the trained model's logits differed from its own reloaded
checkpoint by 6 to 12% (relative max) with identical weights.

Trainer.train / evaluate / predict still run under the wrapper exactly as before: it is put back on entry
and taken off again when the outermost call returns. Outside the Trainer the live model computes like the
checkpoint it saves. UNSLOTH_KEEP_ACCELERATE_AUTOCAST=1 restores the old behaviour.
"""

import functools
import os
import types

__all__ = [
    "install_accelerate_amp_scope",
    "strip_accelerate_amp_forward",
    "restore_accelerate_amp_forward",
]

_STASH = "_unsloth_accelerate_amp_forward"
_DEPTH = "_unsloth_accelerate_amp_depth"


def _disabled():
    return os.environ.get("UNSLOTH_KEEP_ACCELERATE_AUTOCAST", "0") == "1"


def _is_amp_wrapper(fn):
    fn = getattr(fn, "__func__", fn)
    return "convert_outputs_to_fp32" in (getattr(fn, "__qualname__", "") or "")


def _amp_inner(fn):
    """The forward one accelerate wrapper wraps, bound like `_original_forward`; None if unrecognised."""
    f = getattr(fn, "__func__", fn)
    inner = getattr(
        getattr(getattr(f, "__wrapped__", None), "model_forward", None), "__wrapped__", None
    )
    if inner is None or not hasattr(fn, "__func__"):
        return inner
    return types.MethodType(inner, fn.__self__)


def strip_accelerate_amp_forward(model):
    """Take accelerate's autocast forward off `model`, remembering it. Returns True if one was removed."""
    d = getattr(model, "__dict__", None)
    if d is None or "_original_forward" not in d or not _is_amp_wrapper(d.get("forward")):
        return False
    wrapped, original = d["forward"], d.pop("_original_forward")
    # accelerate < 1.16 re-wraps an already prepared model on a second train(), so `_original_forward` can
    # itself be a wrapper: peel down to the forward the model had before any of them.
    while _is_amp_wrapper(original):
        inner = _amp_inner(original)
        if inner is None:
            break
        original = inner
    # A bound class forward goes back to plain attribute lookup; anything else (an Unsloth or user forward
    # set on the instance before training) is put back as it was.
    if getattr(original, "__self__", None) is model and getattr(
        original, "__func__", None
    ) is getattr(type(model), "forward", None):
        d.pop("forward")
    else:
        d["forward"] = original
    d[_STASH] = (wrapped, original, d.get("forward"))
    return True


def restore_accelerate_amp_forward(model):
    """Put a stripped wrapper back, unless the forward was replaced since. Returns True if restored."""
    d = getattr(model, "__dict__", None)
    if d is None or _STASH not in d:
        return False
    wrapped, original, expected = d.pop(_STASH)
    if d.get("forward") is not expected:
        return False  # someone installed another forward meanwhile: keep theirs, drop the stale wrapper
    d["forward"] = wrapped
    d["_original_forward"] = original
    return True


def _scoped(method):
    if getattr(method, "_unsloth_amp_scope", False):
        return method

    @functools.wraps(method)
    def run(self, *args, **kwargs):
        if _disabled():
            return method(self, *args, **kwargs)
        depth = self.__dict__.get(_DEPTH, 0)
        if depth == 0:
            model = getattr(self, "model", None)
            if model is not None:
                restore_accelerate_amp_forward(model)
        self.__dict__[_DEPTH] = depth + 1
        try:
            return method(self, *args, **kwargs)
        finally:
            self.__dict__[_DEPTH] = depth
            if depth == 0:
                model = getattr(self, "model", None)
                if model is not None:
                    try:
                        strip_accelerate_amp_forward(model)
                    except Exception:
                        pass

    run._unsloth_amp_scope = True
    return run


def install_accelerate_amp_scope(trainer_class = None):
    if trainer_class is None:
        from transformers import Trainer as trainer_class
    for name in ("train", "evaluate", "predict"):
        method = getattr(trainer_class, name, None)
        if method is not None:
            setattr(trainer_class, name, _scoped(method))
    return trainer_class
