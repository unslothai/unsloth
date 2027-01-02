# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""torch starts a thread per core of the machine; above a container's CPU limit they only wait for each other."""

import os
import sys

from ._cuda_build_threads import _cpu_quota

_ENV = "UNSLOTH_CPU_THREADS_WITHIN_LIMIT"  # 0: every thread count as before
_DONE = "_unsloth_threads_within_cpu_limit"  # on torch, so that a second import of Unsloth finds it
_USERS = ("MKL_NUM_THREADS", "UNSLOTH_CPU_THREADS")
# OpenMP pins the main thread to one place, and its affinity then hides the other CPUs.
_BINDING = ("OMP_PROC_BIND", "OMP_PLACES", "GOMP_CPU_AFFINITY", "KMP_AFFINITY")


def _set(name):
    return os.environ.get(name, "").strip()


def _chosen_by_the_user():
    if any(map(_set, _USERS)) or getattr(sys.modules.get("torch"), _DONE, None) == "user":
        return True
    # torchrun and accelerate launch set OMP_NUM_THREADS=1 for every process themselves.
    return bool(_set("OMP_NUM_THREADS")) and not (
        _set("OMP_NUM_THREADS") == "1" and _set("LOCAL_RANK")
    )


def _visible_cpus():
    try:
        return None if any(map(_set, _BINDING)) else len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def cpu_limit():
    """CPUs a cgroup quota or the affinity leaves this process; None without a limit, or if the user set a thread count."""
    if _set(_ENV).lower() in ("0", "false", "no", "off") or _chosen_by_the_user():
        return None
    quota, visible, cores = _cpu_quota(), _visible_cpus(), os.cpu_count() or 1
    limit = min(cores if quota is None else max(1, int(quota)), visible or cores)
    return limit if limit < cores else None


def _torch_defaults():
    """The counts torch takes by itself: one thread per core or per logical CPU, of the machine or of the affinity."""
    logical = {os.cpu_count(), _visible_cpus()} - {None}
    try:
        import psutil
        cores = {psutil.cpu_count(logical = False)} - {None}
    except Exception:
        cores = set()
    return logical | cores | {n // 2 for n in logical}


def keep_torch_within_the_cpu_limit():
    """Lowers torch's own thread count to the limit, once per process; returns the new count, else None."""
    import torch

    if getattr(torch, _DONE, None) is not None:
        return None
    limit, threads = cpu_limit(), torch.get_num_threads()
    setattr(torch, _DONE, "kept")
    if limit is None or threads <= limit:
        return None
    if threads not in _torch_defaults():
        setattr(torch, _DONE, "user")  # torch.set_num_threads before this import
        return None
    torch.set_num_threads(limit)
    setattr(torch, _DONE, "lowered")
    return limit
