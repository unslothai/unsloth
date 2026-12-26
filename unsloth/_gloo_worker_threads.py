# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""gloo's worker threads. One per group: two corrupt the heap on PyTorch 2.8-2.15 (UNSLOTH_GLOO_ONE_WORKER_THREAD=0
opts out). And a short wait at exit, or a finished run can end with "terminate called without an active exception"
(UNSLOTH_GLOO_EXIT_WAIT=0 opts out)."""

import atexit
import functools
import os
import time

__all__ = ["limit_gloo_worker_threads"]

_FIRST, _FIXED = (2, 8), (2, 16)
_LIMITED = "_unsloth_one_worker_thread"
_EXIT_WAIT = 0.05
_waits_at_exit = False


def _wait_at_exit():
    """The worker thread takes the GIL to free its last all-reduce. Python before 3.14 ends a thread that asks for it
    during shutdown, which aborts the process inside a C++ destructor. Asleep, this thread lets it have the GIL before."""
    global _waits_at_exit
    if not _waits_at_exit and os.environ.get("UNSLOTH_GLOO_EXIT_WAIT", "1") != "0":
        _waits_at_exit = True
        atexit.register(time.sleep, _EXIT_WAIT)


def _affected(version):
    try:
        major, minor = (int(part) for part in str(version).split(".")[:2])
    except ValueError:
        return False
    return _FIRST <= (major, minor) < _FIXED


def _options(cls, timeout, extra):
    options = cls._Options()
    if timeout is not None:
        options._timeout = timeout
    interfaces = [name for name in os.environ.get("GLOO_SOCKET_IFNAME", "").split(",") if name]
    options._devices = [cls.create_device(interface = name) for name in interfaces] or [
        cls.create_default_device()
    ]
    for name, value in extra.items():
        setattr(options, name, value)
    return options


def limit_gloo_worker_threads():
    try:
        import torch
        limit = (
            _affected(torch.__version__)
            and os.environ.get("UNSLOTH_GLOO_ONE_WORKER_THREAD", "1") != "0"
        )
        cls = getattr(getattr(torch._C, "_distributed_c10d", None), "ProcessGroupGloo", None)
    except Exception:  # MLX has no torch; a broken or leftover torch is reported later
        return False

    if cls is None:
        return False
    init = cls.__init__
    if hasattr(init, _LIMITED):
        return getattr(init, _LIMITED)

    @functools.wraps(init)
    def one_worker_thread(self, store, rank, size, *args, **kwargs):
        _wait_at_exit()
        if not limit:
            return init(self, store, rank, size, *args, **kwargs)
        options = args[0] if args else kwargs.pop("options", None)
        if not isinstance(options, cls._Options):
            timeout = options if args else kwargs.pop("timeout", None)
            options = _options(cls, timeout, kwargs)
            kwargs = {}
        options._threads = 1
        init(self, store, rank, size, options, **kwargs)

    setattr(one_worker_thread, _LIMITED, limit)
    cls.__init__ = one_worker_thread
    return limit
