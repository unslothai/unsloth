# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

if __name__.startswith("unsloth."):
    from unsloth._cgroup_path import cgroup_path_in_mount
else:

    def cgroup_path_in_mount(root, relative):
        return relative


_ENV = "CUDA_BINARY_LOADER_THREAD_COUNT"
_REBUILD_ENV = "CUDA_SELECTIVE_DEVICE_CODE_RECOMPILE"
_MAX_THREADS = 8


def _usable_cpus():
    count = getattr(os, "process_cpu_count", None)  # 3.13+
    try:
        return (count() if count is not None else len(os.sched_getaffinity(0))) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _cpu_quota(root = "/sys/fs/cgroup", proc_cgroup = "/proc/self/cgroup"):
    """Tightest container CPU limit (cgroup v2 cpu.max, v1 cfs) over this cgroup and its parents, None if unlimited."""
    own = {}
    try:
        with open(proc_cgroup, encoding = "utf-8") as f:
            for line in f:
                _, controllers, path = line.rstrip("\n").split(":", 2)
                own.update(dict.fromkeys(controllers.split(","), path))
    except (OSError, ValueError):
        pass
    limits = []
    v1 = ("cpu.cfs_quota_us", "cpu.cfs_period_us")
    for base, controller, names in (
        (root, "", ("cpu.max",)),
        *((os.path.join(root, name), "cpu", v1) for name in ("cpu", "cpu,cpuacct", "cpuacct,cpu")),
    ):
        folder = os.path.normpath(
            os.path.join(base, cgroup_path_in_mount(base, own.get(controller, "/")).lstrip("/"))
        )
        folders = [base]
        while folder.startswith(base + os.sep):
            folders.append(folder)
            folder = os.path.dirname(folder)
        for folder in folders:
            try:
                words = []
                for name in names:
                    with open(os.path.join(folder, name), encoding = "utf-8") as f:
                        words += f.read().split()
                quota, period = map(int, words)  # "max" is no int: unlimited
            except (OSError, ValueError):
                continue
            if quota > 0 and period > 0:
                limits.append(quota / period)
    return min(limits, default = None)


def build_gpu_code_on_several_threads(environ = None):
    """Lets NVIDIA's driver build GPU code on several CPU threads instead of 1; returns the count it set, else None.

    Driver 620 rebuilds PyTorch's GPU code on RTX 50 cards, and with one thread each process keeps only part of it, so
    the first three runs after an install were slow. Any value already set wins. Same rule as Studio's
    seed_cuda_build_threads; here the processes of one torchrun also share the CPUs."""
    environ = os.environ if environ is None else environ
    if sys.platform == "darwin" or environ.get(_ENV, "").strip():
        return None
    try:
        ranks = max(1, int(environ.get("LOCAL_WORLD_SIZE", "") or 1))
    except ValueError:
        ranks = 1
    cpus = _usable_cpus()
    quota = _cpu_quota()
    if quota is not None:
        cpus = min(cpus, max(1, int(quota)))
    cpus //= ranks
    if cpus >= 12:
        threads = min(_MAX_THREADS, cpus * 2 // 3)
    else:
        # fewer than the cores of a 4-core PC: the rest of the start needs them too
        threads = max(2, cpus * 3 // 8) if cpus >= 4 else 1
    configured = environ.get("UNSLOTH_CPU_THREADS", "").strip()
    if configured.isdecimal():
        threads = min(threads, int(configured))
    if threads < 2:
        return None
    environ[_ENV] = str(threads)
    return threads


def patch_gpu_code_instead_of_rebuilding(environ = None):
    """Lets NVIDIA's driver patch GPU code built by an older CUDA instead of building it again; True if it set that.

    From driver 615 on, RTX 50 cards rebuild PyTorch's GPU code for up to 15 s per process until the driver's cache
    holds all of it. Patching is the driver's own way for whatever is left after that time, and training steps took
    the same time either way. NVIDIA documents the variable for Blackwell cards only. Any value already set wins:
    CUDA_SELECTIVE_DEVICE_CODE_RECOMPILE=DEFAULT brings the rebuild back."""
    environ = os.environ if environ is None else environ
    if sys.platform == "darwin" or environ.get(_REBUILD_ENV, "").strip():
        return False
    environ[_REBUILD_ENV] = "DISABLED"
    return True
