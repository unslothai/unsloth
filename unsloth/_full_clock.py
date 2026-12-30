# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Many Linux systems pick a core's clock from how busy its thread was. In training the main thread and the thread of the
backward pass take turns, so each looks half idle and could run at two thirds of the clock for a whole step. The kernel
lets a thread ask to be treated as fully busy (utilization clamping, Linux 5.3); other governors ignore it."""

import contextlib
import ctypes
import functools
import os
import platform
import struct
import sys

__all__ = ["full_clock", "install_full_clock"]

_CALLS = {"x86_64": (314, 315), "aarch64": (274, 275)}  # sched_setattr, sched_getattr
_ATTR = struct.Struct("=IIQiIQQQII")  # struct sched_attr with util_min and util_max
_KEEP_ALL_CLAMP_MIN = 0x8 | 0x10 | 0x20  # keep policy, keep parameters, set util_min
_FULL = 1024
_DEFAULT = "1"  # "0": only with UNSLOTH_FULL_CLOCK=1


def _wanted():
    return (
        sys.platform == "linux"
        and platform.machine() in _CALLS
        and sys.maxsize > 2**32
        and os.environ.get("UNSLOTH_FULL_CLOCK", _DEFAULT) != "0"
    )


def _clamp(tid):
    """The thread's lowest assumed load, or None when the kernel has no such setting."""
    buffer = ctypes.create_string_buffer(_ATTR.size)
    get = _CALLS[platform.machine()][1]
    if ctypes.CDLL(None).syscall(get, tid, buffer, _ATTR.size, 0) != 0:
        return None
    values = _ATTR.unpack(buffer.raw)
    return values[8] if values[0] >= _ATTR.size else None


def _set_clamp(tid, value):
    data = _ATTR.pack(_ATTR.size, 0, _KEEP_ALL_CLAMP_MIN, 0, 0, 0, 0, 0, value, _FULL)
    set_ = _CALLS[platform.machine()][0]
    return ctypes.CDLL(None).syscall(set_, tid, data, 0) == 0


def _training_threads():
    """This thread and the backward threads there are; one that starts later takes the setting of this thread."""
    own = ctypes.CDLL(None).syscall({"x86_64": 186, "aarch64": 178}[platform.machine()])  # gettid
    yield own
    for name in os.listdir("/proc/self/task"):
        with contextlib.suppress(OSError):
            with open(f"/proc/self/task/{name}/comm") as f:
                if f.read().startswith("pt_autograd") and int(name) != own:
                    yield int(name)


@contextlib.contextmanager
def full_clock():
    before = {}
    try:
        for tid in _training_threads() if _wanted() else ():
            value = _clamp(tid)
            if value is not None and value < _FULL and _set_clamp(tid, _FULL):
                before[tid] = value
    except Exception:
        pass
    try:
        yield before
    finally:
        with contextlib.suppress(Exception):
            if before:
                lowest = next(iter(before.values()))
                for tid in _training_threads():
                    _set_clamp(tid, before.get(tid, lowest))


def install_full_clock(trainer_class = None):
    if trainer_class is None:
        from transformers import Trainer as trainer_class
    train = trainer_class.train
    if not _wanted() or getattr(train, "_unsloth_full_clock", False):
        return

    @functools.wraps(train)
    def run(*args, **kwargs):
        with full_clock():
            return train(*args, **kwargs)

    run._unsloth_full_clock = True
    trainer_class.train = run
