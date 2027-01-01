# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Freeze the setup heap during the outermost train(), unless the caller already froze it."""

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
    "drop_whole_weights",
]

_lock = threading.Lock()
_depth = 0
_owns_freeze = False
# Python 3.12 parks its ~375 static immortal objects in the permanent generation on every collection.
_PERMANENT_FLOOR = 2048 if sys.version_info[:2] == (3, 12) else 0
# Python 3.14 scans the old objects in parts, so no full collection tells when to look at them.
_INCREMENTAL = sys.version_info[:2] == (3, 14)
# Fewer old objects than this are scanned in about 20 ms.
_REFREEZE_OBJECTS = 100_000
# Each freeze can keep one reference cycle of a user's callback until train() ends, so their number is limited.
_MOST_REFREEZES = 8
# The innermost Trainer.train in progress (weak), for code that sizes work to the steps left.
_ACTIVE_TRAINERS = []


def active_trainer():
    for ref in reversed(_ACTIVE_TRAINERS):
        trainer = ref()
        if trainer is not None:
            return trainer
    return None


def active_trainer_state():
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


def _full_collections():
    """Full collections so far in this process."""
    return gc.get_stats()[2]["collections"]


def refreeze_grown_heap():
    """Compiles after step 1 (rows of a new length) leave objects that stay, and every full collection scans them again.
    Collects first: garbage that is frozen stays until train() ends, with its GPU memory."""
    with _lock:
        if _depth < 1 or not _owns_freeze or not _after_step_enabled():
            return False
        if len(gc.get_objects(generation = 2)) < _REFREEZE_OBJECTS:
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
            self.steps = self.refreezes = self.full = 0

        def on_step_end(self, args, state, control, **kwargs):
            self.steps += 1
            if self.steps == 1:
                freeze_after_first_step()
            elif self.refreezes >= _MOST_REFREEZES:
                return
            elif _INCREMENTAL:
                if self.steps & (self.steps - 1):  # Steps 2, 4, 8, ...
                    return
                self.refreezes += refreeze_grown_heap()
            elif _full_collections() != self.full:
                self.refreezes += refreeze_grown_heap()
            self.full = _full_collections()

    return _FreezeAfterFirstStep()


class unsloth_gc_train_scope:
    __slots__ = ()

    def __enter__(self):
        _enter()
        return self

    def __exit__(self, exc_type, exc, tb):
        _exit()
        return False


def drop_whole_weights(trainer):
    replica, model = sys.modules.get("unsloth.models.tp_replica"), getattr(trainer, "model", None)
    if replica is not None and model is not None:
        replica.drop_kept(model)
    rollout = sys.modules.get("unsloth.models.ep_rollout")
    if rollout is not None and model is not None and rollout.epn.is_expert_parallel(model):
        rollout.drop_kept(model, forget = True)


def patch_trainer_train_gc_scope(trainer_class):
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
                drop_whole_weights(self)
                if callback is not None:
                    try:
                        self.remove_callback(callback)
                    except Exception:
                        pass

    train._unsloth_gc_train_scope = True
    trainer_class.train = train
    return True
