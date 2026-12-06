# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""gc.freeze the import heap (~1.1M objects) while from_pretrained runs: loading calls gc.collect()
3 times (26 with fast_inference) and each full pass rescans that heap (0.3-0.6 s each).
Outermost call only, skipped if the heap is already frozen. On exit unfreeze, unless something
froze more meanwhile (the vLLM engine freezes after start-up; that freeze already covers ours).
UNSLOTH_GC_FREEZE_LOAD=0 or UNSLOTH_GC_FREEZE=0 turns it off."""

import functools
import gc
import os
import threading

__all__ = ["unsloth_gc_load_scope", "gc_freeze_during_load"]

_OFF = ("0", "false", "no", "off")
_lock = threading.Lock()
_depth = 0
_frozen_count = None  # freeze count right after our gc.freeze(); None if we did not freeze


def _enabled():
    for name in ("UNSLOTH_GC_FREEZE_LOAD", "UNSLOTH_GC_FREEZE"):
        if os.environ.get(name, "1").strip().lower() in _OFF:
            return False
    return True


def _enter():
    global _depth, _frozen_count
    with _lock:
        _depth += 1
        if _depth != 1:
            return
        _frozen_count = None
        if not _enabled() or gc.get_freeze_count() > 0:
            return
        gc.freeze()
        _frozen_count = gc.get_freeze_count()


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


class unsloth_gc_load_scope:
    """Context manager: `gc.freeze()` on the outermost entry, `gc.unfreeze()` on exit."""

    __slots__ = ()

    def __enter__(self):
        _enter()
        return self

    def __exit__(self, exc_type, exc, tb):
        _exit()
        return False


def gc_freeze_during_load(function):
    """Decorator: run `function` inside `unsloth_gc_load_scope`."""

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with unsloth_gc_load_scope():
            return function(*args, **kwargs)

    return wrapper
