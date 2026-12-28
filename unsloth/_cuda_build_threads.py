# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import importlib.machinery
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
    """Tightest cgroup v2 / v1 CPU limit over this cgroup and its parents, None if unlimited."""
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
    """Lets NVIDIA's driver build GPU code on several CPU threads, not 1; returns the count it set, else None."""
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


def _runs_bitsandbytes(environ):
    """The package, not Unsloth's stand-in (bnb_shim), without importing it."""
    stand_in = environ.get("UNSLOTH_BNB_SHIM", "").strip().lower()
    if stand_in in ("1", "true", "yes", "on", "force", "always"):
        return False
    if sys.platform == "win32" and stand_in not in ("0", "false", "no", "off", "never"):
        return False
    return importlib.machinery.PathFinder.find_spec("bitsandbytes") is not None


def patch_gpu_code_instead_of_rebuilding(environ = None):
    """Lets NVIDIA's driver patch GPU code from an older CUDA, not rebuild it; any value already set wins."""
    environ = os.environ if environ is None else environ
    if sys.platform == "darwin" or environ.get(_REBUILD_ENV, "").strip():
        return False
    if _runs_bitsandbytes(environ):
        # Patched, its 4-bit product takes longer on an RTX 50: 8 prompts at once were answered 15% slower.
        return False
    environ[_REBUILD_ENV] = "DISABLED"
    return True
