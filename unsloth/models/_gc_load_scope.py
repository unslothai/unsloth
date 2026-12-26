# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Freeze the import heap during from_pretrained and get_peft_model: their gc.collect() calls would rescan it."""

import contextlib
import functools
import gc
import os
import sys
import threading

__all__ = [
    "unsloth_gc_load_scope",
    "gc_freeze_during_load",
    "gc_freeze_during_peft",
    "gc_thawed",
    "patch_heap_walkers",
]

_OFF = ("0", "false", "no", "off")
_lock = threading.Lock()
_depth = 0
_frozen_count = None
# Python 3.12 parks ~375 static immortal objects in the permanent generation on every collection.
_PERMANENT_FLOOR = 2048 if sys.version_info[:2] == (3, 12) else 0


def _heap_frozen():
    return gc.get_freeze_count() > _PERMANENT_FLOOR


def _enabled():
    for name in ("UNSLOTH_GC_FREEZE_LOAD", "UNSLOTH_GC_FREEZE"):
        if os.environ.get(name, "1").strip().lower() in _OFF:
            return False
    return True


def _accelerator_memory_in_use():
    # A deleted model's cyclic garbage would stay frozen with its device memory for the whole load.
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        for name in ("cuda", "xpu"):
            backend = getattr(torch, name, None)
            if (
                backend is not None
                and backend.is_available()
                and backend.is_initialized()
                and any(
                    backend.memory_allocated(index) > 0 for index in range(backend.device_count())
                )
            ):
                return True
        mps = getattr(torch, "mps", None)
        if mps is not None and torch.backends.mps.is_available():
            return mps.current_allocated_memory() > 0
    except Exception:
        return True
    return False


def _enter():
    global _depth, _frozen_count
    with _lock:
        _depth += 1
        if _depth != 1:
            return
        _frozen_count = None
        try:
            if not _enabled() or _heap_frozen():
                return
            if _accelerator_memory_in_use():
                gc.collect()
            gc.freeze()
            _frozen_count = gc.get_freeze_count()
        except BaseException:
            _depth -= 1
            raise


def _exit():
    global _depth, _frozen_count
    with _lock:
        _depth -= 1
        if _depth != 0:
            return
        frozen_count, _frozen_count = _frozen_count, None
        # Frozen objects can die during the load, so only a larger count means another freeze.
        if frozen_count is not None and gc.get_freeze_count() <= frozen_count:
            gc.unfreeze()


@contextlib.contextmanager
def gc_thawed():
    """gc.get_objects / gc.get_referrers skip frozen objects: thaw for a heap walk."""
    global _frozen_count
    before = gc.get_freeze_count()
    if not _heap_frozen():
        yield
        return
    gc.unfreeze()
    try:
        yield
    finally:
        gc.freeze()
        with _lock:
            # Still ours to undo only if nothing else froze more before the thaw.
            if _frozen_count is not None and before <= _frozen_count:
                _frozen_count = gc.get_freeze_count()


def _thawing(function):
    if getattr(function, "_unsloth_gc_thawed", False):
        return function

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with gc_thawed():
            return function(*args, **kwargs)

    wrapper._unsloth_gc_thawed = True
    return wrapper


def patch_heap_walkers():
    """unsloth_zoo walks gc.get_objects() for live LoRA layers inside a load."""
    try:
        from unsloth_zoo import compiler
    except Exception:
        return
    walker = getattr(compiler, "_install_lora_forward_variant", None)
    if callable(walker):
        compiler._install_lora_forward_variant = _thawing(walker)


class unsloth_gc_load_scope:
    __slots__ = ()

    def __enter__(self):
        _enter()
        return self

    def __exit__(self, exc_type, exc, tb):
        _exit()
        return False


def gc_freeze_during_load(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with unsloth_gc_load_scope():
            return function(*args, **kwargs)

    return wrapper


def gc_freeze_during_peft(function):
    @functools.wraps(function)
    def wrapper(model, *args, **kwargs):
        from peft import PeftModel
        from ._utils import _is_full_finetuning

        # These calls add no adapter and collect nothing: entering the scope could cost them a full collection.
        if isinstance(model, PeftModel) or _is_full_finetuning(model):
            return function(model, *args, **kwargs)
        with unsloth_gc_load_scope():
            return function(model, *args, **kwargs)

    return wrapper
