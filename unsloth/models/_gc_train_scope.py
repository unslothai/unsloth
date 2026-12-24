# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""gc.freeze setup heap in outermost train() (nested calls no-op) and after its first step;
unfreeze on exit unless caller already froze; UNSLOTH_GC_FREEZE=0 / UNSLOTH_GC_FREEZE_AFTER_STEP=0."""

import functools
import gc
import os
import sys
import threading
import weakref

__all__ = [
    "unsloth_gc_train_scope",
    "patch_trainer_train_gc_scope",
    "freeze_after_first_step",
]

_lock = threading.Lock()
_depth = 0
_owns_freeze = False
# Python 3.12 parks its ~375 static immortal objects in the permanent generation on every collection.
_PERMANENT_FLOOR = 2048 if sys.version_info[:2] == (3, 12) else 0
# The innermost Trainer.train in progress (weak), for code that sizes work to the steps left.
_ACTIVE_TRAINERS = []


def active_trainer():
    """The innermost Trainer.train in progress, else None."""
    for ref in reversed(_ACTIVE_TRAINERS):
        trainer = ref()
        if trainer is not None:
            return trainer
    return None


def active_trainer_state():
    """TrainerState of the innermost Trainer.train in progress, else None."""
    return getattr(active_trainer(), "state", None)


def _gc_freeze_enabled():
    value = os.environ.get("UNSLOTH_GC_FREEZE", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _enter():
    global _depth, _owns_freeze
    with _lock:
        _depth += 1
        if _depth != 1:
            return
        _owns_freeze = False
        try:
            if not _gc_freeze_enabled() or gc.get_freeze_count() > _PERMANENT_FLOOR:
                return
            gc.collect()
            gc.freeze()
            _owns_freeze = True
        except BaseException:
            # KeyboardInterrupt inside gc.collect(): leave the counter as we found it.
            _depth -= 1
            raise


def _exit():
    global _depth, _owns_freeze
    with _lock:
        _depth -= 1
        if _depth != 0:
            return
        if _owns_freeze:
            _owns_freeze = False
            gc.unfreeze()


def _after_step_enabled():
    value = os.environ.get("UNSLOTH_GC_FREEZE_AFTER_STEP", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def freeze_after_first_step():
    """Freeze compile state from step 1 so full collections stop rescanning it."""
    with _lock:
        if _depth < 1 or not _owns_freeze or not _after_step_enabled():
            return False
        gc.collect()
        gc.freeze()
        return True


def _first_step_callback():
    try:
        from transformers import TrainerCallback
    except Exception:
        return None

    class _FreezeAfterFirstStep(TrainerCallback):
        def __init__(self):
            self.done = False

        def on_step_end(self, args, state, control, **kwargs):
            if not self.done:
                self.done = True
                freeze_after_first_step()

    return _FreezeAfterFirstStep()


class unsloth_gc_train_scope:
    """Context manager: `gc.collect(); gc.freeze()` on the outermost entry, `gc.unfreeze()` on exit."""

    __slots__ = ()

    def __enter__(self):
        _enter()
        return self

    def __exit__(self, exc_type, exc, tb):
        _exit()
        return False


def patch_trainer_train_gc_scope(trainer_class):
    """Wrap `trainer_class.train` once so every call runs inside `unsloth_gc_train_scope`."""
    original_train = trainer_class.__dict__.get("train")
    if original_train is None or getattr(original_train, "_unsloth_gc_train_scope", False):
        return False

    @functools.wraps(original_train)
    def train(self, *args, **kwargs):
        with unsloth_gc_train_scope():
            _ACTIVE_TRAINERS.append(weakref.ref(self))
            callback = None
            if _depth == 1 and _owns_freeze and hasattr(self, "add_callback"):
                callback = _first_step_callback()
                if callback is not None:
                    self.add_callback(callback)
            try:
                return original_train(self, *args, **kwargs)
            finally:
                if _ACTIVE_TRAINERS:
                    _ACTIVE_TRAINERS.pop()
                if callback is not None:
                    try:
                        self.remove_callback(callback)
                    except Exception:
                        pass

    train._unsloth_gc_train_scope = True
    trainer_class.train = train
    return True
