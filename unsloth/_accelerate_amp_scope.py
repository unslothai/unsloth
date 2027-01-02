# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Scope accelerate's autocast forward wrapper to Trainer.train/evaluate/predict, so the live model matches its checkpoint."""

import contextlib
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
_STATE = "_unsloth_state_when_built"


def _disabled():
    return os.environ.get("UNSLOTH_KEEP_ACCELERATE_AUTOCAST", "0") == "1"


def _is_amp_wrapper(fn):
    fn = getattr(fn, "__func__", fn)
    return "convert_outputs_to_fp32" in (getattr(fn, "__qualname__", "") or "")


def _amp_inner(fn):
    """Inner forward of an accelerate wrapper, bound like `fn`; None if unrecognised."""
    f = getattr(fn, "__func__", fn)
    inner = getattr(
        getattr(getattr(f, "__wrapped__", None), "model_forward", None), "__wrapped__", None
    )
    if inner is None or not hasattr(fn, "__func__"):
        return inner
    return types.MethodType(inner, fn.__self__)


def strip_accelerate_amp_forward(model):
    d = getattr(model, "__dict__", None)
    if d is None or "_original_forward" not in d or not _is_amp_wrapper(d.get("forward")):
        return False
    wrapped, original = d["forward"], d.pop("_original_forward")
    # accelerate < 1.16 re-wraps on a second train(): peel back to the model's own forward.
    while _is_amp_wrapper(original):
        inner = _amp_inner(original)
        if inner is None:
            break
        original = inner
    # Drop only a class-bound forward; one set on the instance before training is put back.
    if getattr(original, "__self__", None) is model and getattr(
        original, "__func__", None
    ) is getattr(type(model), "forward", None):
        d.pop("forward")
    else:
        d["forward"] = original
    d[_STASH] = (wrapped, original, d.get("forward"))
    return True


def restore_accelerate_amp_forward(model):
    d = getattr(model, "__dict__", None)
    if d is None or _STASH not in d:
        return False
    wrapped, original, expected = d.pop(_STASH)
    if d.get("forward") is not expected:
        return False  # forward replaced meanwhile: keep theirs, drop the stale wrapper
    d["forward"] = wrapped
    d["_original_forward"] = original
    return True


def _noting_state(method):
    if getattr(method, "_unsloth_amp_scope", False):
        return method

    @functools.wraps(method)
    def run(self, *args, **kwargs):
        out = method(self, *args, **kwargs)
        accelerator = getattr(self, "accelerator", None)
        if accelerator is not None:
            setattr(accelerator, _STATE, dict(accelerator.state.__dict__))
        return out

    run._unsloth_amp_scope = True
    return run


@contextlib.contextmanager
def _own_precision(trainer):
    """Accelerate keeps one precision per process: with a later trainer's, gradients are clipped before unscaling."""
    own = getattr(getattr(trainer, "accelerator", None), _STATE, None) or {}
    mine = own.get("_mixed_precision")
    if mine is None or own.get("distributed_type") == "DEEPSPEED":
        yield
        return
    from accelerate.state import AcceleratorState

    shared = AcceleratorState._shared_state
    theirs = shared.get("_mixed_precision")
    if theirs == mine:
        yield
        return
    if theirs is None:  # a config made after this trainer empties the state
        shared.update(own)
    shared["_mixed_precision"] = mine
    env = os.environ.get("ACCELERATE_MIXED_PRECISION")
    os.environ["ACCELERATE_MIXED_PRECISION"] = mine
    try:
        yield
    finally:
        if theirs is not None and shared.get("_mixed_precision") == mine:
            shared["_mixed_precision"] = theirs
        if env is None:
            os.environ.pop("ACCELERATE_MIXED_PRECISION", None)
        else:
            os.environ["ACCELERATE_MIXED_PRECISION"] = env


def _scoped(method):
    if getattr(method, "_unsloth_amp_scope", False):
        return method

    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with _own_precision(self):
            return forward_scoped(self, *args, **kwargs)

    def forward_scoped(self, *args, **kwargs):
        if _disabled():
            return method(self, *args, **kwargs)
        depth = self.__dict__.get(_DEPTH, 0)
        if depth == 0:
            # model_init may replace it in train(); do not hold the old model until the last step.
            restore_accelerate_amp_forward(getattr(self, "model", None))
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
    build = getattr(trainer_class, "create_accelerator_and_postprocess", None)
    if build is not None:
        trainer_class.create_accelerator_and_postprocess = _noting_state(build)
    return trainer_class
