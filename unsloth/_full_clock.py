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


def _wanted():
    return (
        os.environ.get("UNSLOTH_FULL_CLOCK", "0") == "1"
        and sys.platform == "linux"
        and platform.machine() in _CALLS
        and sys.maxsize > 2**32
        and not _amd_gpu()
    )


def _amd_gpu():
    import torch
    return bool(getattr(torch.version, "hip", None))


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


def _threads():
    return [int(name) for name in os.listdir("/proc/self/task")]


def _training_threads():
    """This thread and the backward threads there are; one that starts later takes the setting of this thread."""
    own = ctypes.CDLL(None).syscall({"x86_64": 186, "aarch64": 178}[platform.machine()])  # gettid
    yield own
    for tid in _threads():
        with contextlib.suppress(OSError):
            with open(f"/proc/self/task/{tid}/comm", "rb") as f:
                if f.read().startswith(b"pt_autograd") and tid != own:
                    yield tid


@contextlib.contextmanager
def full_clock():
    before, running, own = {}, (), None
    try:
        if _wanted():
            running = set(_threads())
            for tid in _training_threads():
                own = own or tid
                value = _clamp(tid)
                if value is not None and value < _FULL and _set_clamp(tid, _FULL):
                    before[tid] = value
    except Exception:
        pass
    try:
        yield before
    finally:
        with contextlib.suppress(Exception):
            for tid, value in before.items():
                _set_clamp(tid, value)
            # Every thread started meanwhile (backward, OpenMP, data loader) took the setting of this one.
            for tid in _threads() if own in before else ():
                if tid not in running and _clamp(tid) == _FULL:
                    _set_clamp(tid, before[own])


def install_full_clock(trainer_class = None):
    if not _wanted():
        return
    if trainer_class is None:
        from transformers import Trainer as trainer_class
    train = trainer_class.train
    if getattr(train, "_unsloth_full_clock", False):
        return

    @functools.wraps(train)
    def run(*args, **kwargs):
        with full_clock():
            return train(*args, **kwargs)

    run._unsloth_full_clock = True
    trainer_class.train = run
