# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A race in PyTorch 2.8 to 2.15: gloo's two worker threads write one std::string without a lock and corrupt the heap,
so each group gets one thread. A callback that waits on another collective of its group (torch's PowerSGD) then deadlocks:
UNSLOTH_GLOO_ONE_WORKER_THREAD=0 opts out."""

import functools
import os

__all__ = ["limit_gloo_worker_threads"]

_FIRST, _FIXED = (2, 8), (2, 16)
_LIMITED = "_unsloth_one_worker_thread"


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
    if os.environ.get("UNSLOTH_GLOO_ONE_WORKER_THREAD", "1") == "0":
        return False
    try:
        import torch
        if not _affected(torch.__version__):
            return False
        cls = getattr(getattr(torch._C, "_distributed_c10d", None), "ProcessGroupGloo", None)
    except Exception:  # MLX has no torch; a broken or leftover torch is reported later
        return False

    if cls is None:
        return False
    init = cls.__init__
    if getattr(init, _LIMITED, False):
        return True

    @functools.wraps(init)
    def one_worker_thread(self, store, rank, size, *args, **kwargs):
        options = args[0] if args else kwargs.pop("options", None)
        if not isinstance(options, cls._Options):
            timeout = options if args else kwargs.pop("timeout", None)
            options = _options(cls, timeout, kwargs)
            kwargs = {}
        options._threads = 1
        init(self, store, rank, size, options, **kwargs)

    setattr(one_worker_thread, _LIMITED, True)
    cls.__init__ = one_worker_thread
    return True
