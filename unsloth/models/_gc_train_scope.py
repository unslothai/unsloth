# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Freeze the setup heap during the outermost train(), unless the caller already froze it."""

import contextlib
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


def _freeze_setup():
    global _owns_freeze
    if not _gc_freeze_enabled() or gc.get_freeze_count() > _PERMANENT_FLOOR:
        return
    gc.collect()
    gc.freeze()
    _owns_freeze = True


def _enter(defer = False):
    global _depth, _owns_freeze
    with _lock:
        _depth += 1
        if _depth != 1:
            return
        _owns_freeze = False
        try:
            if not defer:
                _freeze_setup()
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


def _first_step_callback(defer = False):
    try:
        from transformers import TrainerCallback
    except Exception:
        return None

    class _FreezeAfterFirstStep(TrainerCallback):
        def __init__(self):
            self.done = False

        def on_train_begin(self, args, state, control, **kwargs):
            # Trainer replaces its model, optimizer and callback references before this event.
            if defer:
                with _lock:
                    if _depth == 1 and not _owns_freeze:
                        _freeze_setup()

        def on_step_end(self, args, state, control, **kwargs):
            if not self.done:
                self.done = True
                freeze_after_first_step()

    return _FreezeAfterFirstStep()


class unsloth_gc_train_scope:
    __slots__ = ("defer",)

    def __init__(self, defer = False):
        self.defer = defer

    def __enter__(self):
        _enter(self.defer)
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


def _forget_a_stopped_run(trainer):
    """Before the freeze, which would keep the stopped step for the whole run."""
    utils = sys.modules.get("unsloth.models._utils")
    if utils is not None:
        try:
            utils._forget_a_stopped_run(getattr(trainer, "model", None))
        except Exception:
            pass


def _short_openmp_wait(outermost):
    if not outermost or sys.platform != "win32":
        return contextlib.nullcontext()
    from .._windows_openmp_wait import short_openmp_wait
    return short_openmp_wait()


def _clean_up_after_a_stop(error):
    utils = sys.modules.get("unsloth.models._utils")
    if utils is not None:
        utils._clean_up_after_a_stop(error)


def patch_trainer_train_gc_scope(trainer_class):
    original_train = trainer_class.__dict__.get("train")
    if original_train is None or getattr(original_train, "_unsloth_gc_train_scope", False):
        return False

    @functools.wraps(original_train)
    def train(self, *args, **kwargs):
        outermost = _depth == 0
        if outermost:
            _forget_a_stopped_run(self)
        # model_init() replaces a model with reference cycles. Freezing it here pins it for the whole trial.
        defer = outermost and getattr(self, "model_init", None) is not None
        if defer:
            self.__dict__.pop("_unsloth_running_stat_norms", None)
            self.__dict__.pop("_unsloth_flops_params", None)
        try:
            with unsloth_gc_train_scope(defer), _short_openmp_wait(outermost):
                _ACTIVE_TRAINERS.append(weakref.ref(self))
                callback = None
                if _depth == 1 and (_owns_freeze or defer) and hasattr(self, "add_callback"):
                    callback = _first_step_callback(defer)
                    if callback is not None:
                        self.add_callback(callback)
                try:
                    return original_train(self, *args, **kwargs)
                finally:
                    if _ACTIVE_TRAINERS:
                        _ACTIVE_TRAINERS.pop()
                    drop_whole_weights(self)
                    # A stopped step is over: the next run may start at the same step number.
                    for name in ("_unsloth_earlier_micro_batches", "_unsloth_last_micro_step"):
                        self.__dict__.pop(name, None)
                    if callback is not None:
                        try:
                            self.remove_callback(callback)
                        except Exception:
                            pass
        except BaseException as error:
            if outermost:
                _clean_up_after_a_stop(error)
            raise

    train._unsloth_gc_train_scope = True
    trainer_class.train = train
    return True
