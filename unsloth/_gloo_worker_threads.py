# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One worker thread per gloo process group on torch 2.8 to 2.15.

ProcessGroupGloo runs collectives on two worker threads, and on these versions both store the finished collective's
name in one std::string without a lock (pytorch/pytorch#179848, gone in torch 2.16). A name over 15 characters lives on
the heap, so two collectives finishing together can free it twice: "double free or corruption" or "malloc(): unaligned
tcache chunk detected", at once or at a later allocation. DTensor.full_tensor() on gloo is such a collective
(ALLGATHER_COALESCED). With one worker thread nothing shares the string; collectives of a group then run one at a time,
in the order they were issued. A future callback that waits for another collective of its own group (torch's PowerSGD DDP
hook) then never returns: UNSLOTH_GLOO_ONE_WORKER_THREAD=0 keeps torch's two threads for those."""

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
    """What torch builds when it is given a timeout instead of options, but for the thread count."""
    options = cls._Options()
    if timeout is not None:
        options._timeout = timeout
    interfaces = [name for name in os.environ.get("GLOO_SOCKET_IFNAME", "").split(",") if name]
    options._devices = [cls.create_device(interface = name) for name in interfaces] or [
        cls.create_default_device()
    ]
    for name, value in extra.items():  # torch 2.14 adds enable_reconfigure
        setattr(options, name, value)
    return options


def limit_gloo_worker_threads():
    """Give every gloo process group created from now on one worker thread. Returns whether they do."""
    if os.environ.get("UNSLOTH_GLOO_ONE_WORKER_THREAD", "1") == "0":
        return False
    try:
        import torch
    except (
        Exception
    ):  # MLX installs run without torch, and a broken one is reported later with a hint
        return False

    if not _affected(torch.__version__):
        return False
    cls = getattr(getattr(torch._C, "_distributed_c10d", None), "ProcessGroupGloo", None)
    if cls is None:  # a torch build without distributed or gloo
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
