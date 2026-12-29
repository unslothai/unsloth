# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Keep in sync with unsloth_zoo.dataset_num_proc. https://github.com/unslothai/unsloth/issues/2693"""

from __future__ import annotations

import contextlib
import os
import sys
from typing import Iterator, Optional

__all__ = [
    "AUTO_NUM_PROC_CAP",
    "AutoWorkers",
    "MEMORY_BUDGET_FRACTION",
    "NUM_PROC_ENV_VAR",
    "WORKER_MEMORY_BUDGET_GB",
    "ZOO_MIN_ROWS_FOR_MULTIPROC",
    "environment_override",
    "get_dataset_num_proc",
    "map_failure_diagnostics",
    "multiprocessing_start_method",
    "reset_warning_state",
    "resolve_responses_only_num_proc",
    "workers_that_pay",
]

# A positive integer forces that count, with no cap or start-method veto; "0"/"none" forces in-process.
NUM_PROC_ENV_VAR = "UNSLOTH_DATASET_NUM_PROC"

# Caps the auto count only; each worker gets its own pickled tokenizer.
AUTO_NUM_PROC_CAP = 8

# Approximate peak RSS per worker, with headroom.
WORKER_MEMORY_BUDGET_GB = 1.0

MEMORY_BUDGET_FRACTION = 0.5

# Must match _MIN_ROWS_FOR_MULTIPROC, a local in dataset_utils.train_on_responses_only.
ZOO_MIN_ROWS_FOR_MULTIPROC = 5_000

_WARNED: set = set()


class AutoWorkers(int):
    """A worker count that nobody asked for: a map() may do without it."""

    automatic = True

    def __reduce__(self):
        return int, (int(self),)


def workers_that_pay(
    num_proc,
    dataset,
    min_rows: int = ZOO_MIN_ROWS_FOR_MULTIPROC,
):
    """An automatic count only from min_rows rows on: starting workers takes seconds and copies the tokenizer into each."""
    if not getattr(num_proc, "automatic", False):
        return num_proc
    try:
        return num_proc if len(dataset) >= min_rows else None
    except TypeError:
        return num_proc


def reset_warning_state() -> None:
    _WARNED.clear()


def _warn_once(key: str, message: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    print(f"Unsloth: {message}")


def _unpinned_default_start_method(module) -> Optional[str]:
    """multiprocess on macOS lists spawn first but defaults to fork, so read its _default_context."""
    try:
        methods = module.get_all_start_methods()
    except Exception:
        methods = []

    try:
        name = module.context._default_context._default_context._name
        # Windows can report 'fork' here without offering it (#3211 / #3397).
        if isinstance(name, str) and name and (not methods or name in methods):
            return name
    except Exception:
        pass
    return methods[0] if methods else None


def _module_start_method(module_name: str) -> Optional[str]:
    """Must not pin the start method: a later set_start_method() would raise."""
    module = __import__(module_name)
    method = module.get_start_method(allow_none = True)
    if method is None:
        method = _unpinned_default_start_method(module)
    return method


def multiprocessing_start_method() -> Optional[str]:
    """datasets uses multiprocess, not stdlib multiprocessing, so multiprocess is asked first."""
    for module_name in ("multiprocess", "multiprocessing"):
        try:
            return _module_start_method(module_name)
        except Exception:
            continue
    return None


def _workers_unusable_reason() -> Optional[str]:
    """Without fork, workers cannot re-import the generated trainer module; forking on macOS is unsafe."""
    start_method = multiprocessing_start_method()
    if start_method != "fork":
        return f"this process uses the {start_method!r} start method"
    if sys.platform == "darwin":
        return "'multiprocess' forks on macOS, which CPython documents as unsafe there (bpo-33725)"
    return _offload_reason()


def _offload_reason() -> Optional[str]:
    """Page-locked host RAM is copied into every forked worker at fork time, not copy-on-write."""
    module = sys.modules.get("unsloth_zoo.block_swap")
    probe = getattr(module, "offload_active", None)
    if probe is None:
        return None
    try:
        active = bool(probe())
    except Exception:
        return None
    if not active:
        return None
    return "offload_layers holds model layers page-locked in host RAM, which every forked worker would copy"


def _cgroup_cpu_quota() -> Optional[float]:
    try:
        from unsloth_zoo.hf_xet_tuning import cgroup_cpu_limit
        return cgroup_cpu_limit()
    except Exception:
        return None


CGROUP_ROOT = "/sys/fs/cgroup"


def _cgroup_first_line(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding = "utf-8") as f:
            return f.readline().strip()
    except OSError:
        return None


def _cgroup_int(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _cgroup_limit(raw: Optional[str]) -> Optional[int]:
    value = _cgroup_int(raw)
    if value is None:
        return None
    # cgroup v1 spells "unlimited" as a near-2^63 sentinel.
    return value if 0 < value < (1 << 62) else None


def _cgroup_dirs(root: str, rel: Optional[str]) -> list:
    """A parent slice's limit binds this process too."""
    dirs = []
    if rel and rel != "/":
        current = os.path.normpath(os.path.join(root, rel.lstrip("/")))
        while current.startswith(root + os.sep):
            dirs.append(current)
            current = os.path.dirname(current)
    dirs.append(root)
    return dirs


def _proc_self_cgroup() -> list:
    try:
        with open("/proc/self/cgroup", "r", encoding = "utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    except OSError:
        return []


def _cgroup_free_bytes_unaided() -> Optional[int]:
    """Fallback for an older unsloth_zoo without the private cgroup helpers."""
    lines = _proc_self_cgroup()
    free = []

    if os.path.isdir(CGROUP_ROOT):
        rel = None
        # The v2 line is "0::<path>"; in systemd hybrid mode v1 lines share the file, so scan.
        for line in lines:
            if line.startswith("0::"):
                rel = line[3:].strip()
                break
        for directory in _cgroup_dirs(CGROUP_ROOT, rel):
            used = _cgroup_int(_cgroup_first_line(os.path.join(directory, "memory.current")))
            for name in ("memory.max", "memory.high"):
                limit = _cgroup_limit(_cgroup_first_line(os.path.join(directory, name)))
                if limit is not None:
                    free.append(limit if used is None else limit - used)

    v1_root = os.path.join(CGROUP_ROOT, "memory")
    if os.path.isdir(v1_root):
        rel = None
        for line in lines:
            # "<id>:<controllers>:<path>"
            parts = line.split(":", 2)
            if len(parts) == 3 and "memory" in parts[1].split(","):
                rel = parts[2]
                break
        for directory in _cgroup_dirs(v1_root, rel):
            used = _cgroup_int(_cgroup_first_line(os.path.join(directory, "memory.usage_in_bytes")))
            limit = _cgroup_limit(
                _cgroup_first_line(os.path.join(directory, "memory.limit_in_bytes"))
            )
            if limit is not None:
                free.append(limit if used is None else limit - used)

    if free:
        return max(min(free), 0)

    try:
        from unsloth_zoo.hf_xet_tuning import cgroup_memory_limit
        return cgroup_memory_limit()
    except Exception:
        return None


def _cgroup_free_bytes() -> Optional[int]:
    """Pair each limit with its own directory's usage: an ancestor's usage includes sibling processes."""
    try:
        from unsloth_zoo.hf_xet_tuning import (
            _cgroup_v1_dirs,
            _cgroup_v2_dirs,
            _parse_limit,
            _read_first_line,
        )
    except Exception:
        # An older unsloth_zoo lacks these helpers.
        return _cgroup_free_bytes_unaided()

    def _used(path):
        raw = _read_first_line(path)
        if not raw:
            return None
        try:
            return int(raw.strip())
        except ValueError:
            return None

    free = []
    for directory in _cgroup_v2_dirs():
        used = _used(directory / "memory.current")
        for name in ("memory.max", "memory.high"):
            limit = _parse_limit(_read_first_line(directory / name))
            if limit is not None:
                free.append(limit if used is None else limit - used)
    for directory in _cgroup_v1_dirs("memory"):
        used = _used(directory / "memory.usage_in_bytes")
        limit = _parse_limit(_read_first_line(directory / "memory.limit_in_bytes"))
        if limit is not None:
            free.append(limit if used is None else limit - used)

    return max(min(free), 0) if free else None


def _available_memory_gb() -> Optional[float]:
    """psutil reports the host's RAM inside a container, so the cgroup limit is applied too."""
    try:
        import psutil
        available_gb = psutil.virtual_memory().available / (1024**3)
    except Exception:
        return None

    free = _cgroup_free_bytes()
    if free is not None:
        available_gb = min(available_gb, free / (1024**3))
    return available_gb


def _usable_cpus() -> Optional[int]:
    """cpu_count() is the host's and ignores taskset, Slurm pinning and Kubernetes quotas."""
    try:
        import psutil
        cpus = psutil.cpu_count()
    except Exception:
        cpus = os.cpu_count()
    if not cpus:
        return None

    try:
        cpus = min(cpus, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass

    quota = _cgroup_cpu_quota()
    if quota is not None and quota > 0:
        # A fractional quota still binds: Kubernetes "cpu: 500m" is 0.5 cores.
        cpus = min(cpus, max(1, int(quota)))
    return cpus


def _ranks_on_this_host() -> int:
    """Ranks share RAM and CPUs; WORLD_SIZE over-counts across nodes, which is the safe side."""
    for name in ("LOCAL_WORLD_SIZE", "WORLD_SIZE"):
        try:
            value = int(os.environ.get(name, ""))
        except ValueError:
            continue
        if value >= 1:
            return value
    return 1


def _affordable_workers() -> Optional[int]:
    available_gb = _available_memory_gb()
    if available_gb is None:
        return None
    budget_gb = available_gb * MEMORY_BUDGET_FRACTION / _ranks_on_this_host()
    return int(budget_gb / WORKER_MEMORY_BUDGET_GB)


def _clamp_by_memory(num_proc: int) -> Optional[int]:
    affordable = _affordable_workers()
    if affordable is None:
        return num_proc

    if affordable < 2:
        _warn_once(
            "memory_serial",
            "not enough free memory for dataset tokenization workers "
            f"(~{WORKER_MEMORY_BUDGET_GB:g}GB each); tokenizing in-process.",
        )
        return None

    if affordable < num_proc:
        _warn_once(
            "memory_clamp",
            f"reducing dataset_num_proc {num_proc} -> {affordable} to fit free "
            f"memory (~{WORKER_MEMORY_BUDGET_GB:g}GB per worker). Set "
            f"{NUM_PROC_ENV_VAR} to override.",
        )
        return affordable

    return num_proc


def _auto_num_proc() -> Optional[int]:
    try:
        import psutil  # noqa: F401  the memory clamp below needs it to mean anything
    except Exception:
        return None

    cpus = _usable_cpus()
    if cpus is None:
        return None
    cpus //= _ranks_on_this_host()
    if cpus <= 1:
        return None

    return _clamp_by_memory(min(max(cpus // 2, 2), AUTO_NUM_PROC_CAP))


def _serial(serial_as_none: bool) -> Optional[int]:
    """Serial is None at map() sites; in a config it is 1, as None means auto-size, unless workers are unusable."""
    if serial_as_none:
        return None
    return None if _workers_unusable_reason() is not None else 1


def _from_environment() -> "tuple[bool, Optional[int]]":
    raw = os.environ.get(NUM_PROC_ENV_VAR)
    if raw is None:
        return False, None

    text = raw.strip()
    if text.lower() in ("", "0", "none", "null", "false"):
        return True, None

    try:
        value = int(text)
    except ValueError:
        _warn_once(
            "env_invalid",
            f"{NUM_PROC_ENV_VAR}={raw!r} is not an integer, ignoring it.",
        )
        return False, None

    if value < 0:
        _warn_once(
            "env_negative",
            f"{NUM_PROC_ENV_VAR}={raw!r} is negative, ignoring it.",
        )
        return False, None
    if value <= 1:
        return True, None
    return True, value


def environment_override() -> "tuple[bool, Optional[int]]":
    """Returns (was_set_and_valid, value); callers must not cap the override."""
    return _from_environment()


def get_dataset_num_proc(
    desired: Optional[int] = None, *, serial_as_none: bool = True
) -> Optional[int]:
    """Safe num_proc for map(); None means in-process. Pass serial_as_none=False when writing to a config."""
    env_set, env_value = _from_environment()
    if env_set:
        return _serial(serial_as_none) if env_value is None else env_value

    unusable = _workers_unusable_reason()
    if unusable is not None:
        if isinstance(desired, int) and not isinstance(desired, bool) and desired > 1:
            _warn_once(
                "start_method",
                f"dataset_num_proc = {desired} cannot be used because "
                f"{unusable}. Falling back to single-process tokenization. "
                f"Set {NUM_PROC_ENV_VAR} to override.",
            )
        return _serial(serial_as_none)

    # 1 means serial to callers, but datasets >= 4.1 builds a Pool(1) for it.
    if isinstance(desired, int) and not isinstance(desired, bool) and desired <= 1:
        return _serial(serial_as_none)

    if (
        desired is None
        or not isinstance(desired, int)
        or isinstance(desired, bool)
        or getattr(desired, "automatic", False)
    ):
        num_proc = _auto_num_proc()
        if num_proc is not None:
            num_proc = AutoWorkers(num_proc)
    else:
        num_proc = _clamp_by_memory(desired)

    if num_proc is None:
        return _serial(serial_as_none)
    return num_proc


# datasets raises this for any worker death, without the exit status.
_WORKER_DIED = "subprocesses has abruptly died"


@contextlib.contextmanager
def map_failure_diagnostics(num_proc: Optional[int]) -> "Iterator[None]":
    try:
        yield
    except RuntimeError as exception:
        if _WORKER_DIED not in str(exception):
            raise

        workers = num_proc if isinstance(num_proc, int) else 1
        estimated_gb = workers * WORKER_MEMORY_BUDGET_GB
        raise RuntimeError(
            f"Unsloth: tokenization failed because a dataset worker died.\n"
            f"  dataset_num_proc = {num_proc!r} "
            f"({workers} worker{'' if workers == 1 else 's'}, "
            f"start method {multiprocessing_start_method()!r})\n"
            f"  Each worker holds its own copy of the tokenizer and its dataset "
            f"shard, so this run needed roughly {estimated_gb:g}GB on top of the "
            f"model. The most common cause is the out-of-memory killer.\n"
            f"  Retry with {NUM_PROC_ENV_VAR}=0 for the fewest workers this path "
            f"can use, or {NUM_PROC_ENV_VAR}=<n> to choose a count. That is "
            f"in-process everywhere, though on an unsloth_zoo older than the one "
            f"that reads 1 as in-process, train_on_responses_only still forks a "
            f"single worker on a split over {ZOO_MIN_ROWS_FOR_MULTIPROC:,} rows: "
            f"a bare None there reads as 'size it for me'.\n"
            f"  Original error: {exception}"
        ) from exception


def _largest_split_rows(trainer) -> Optional[int]:
    if trainer is None:
        return None

    largest = 0
    measured = False
    for attribute in ("train_dataset", "eval_dataset"):
        dataset = getattr(trainer, attribute, None)
        if dataset is None:
            continue
        splits = list(dataset.values()) if isinstance(dataset, dict) else [dataset]
        for split in splits:
            if split is None:
                continue
            try:
                rows = len(split)
            except Exception:
                continue
            measured = True
            largest = max(largest, rows)
    return largest if measured else None


def _zoo_auto_sizer_forks() -> bool:
    """train_on_responses_only checks stdlib multiprocessing, not multiprocess, when auto-sizing None."""
    try:
        return _module_start_method("multiprocessing") == "fork"
    except Exception:
        return False


def _serial_for_the_zoo(value: Optional[int]) -> Optional[int]:
    if value is not None or not _zoo_auto_sizer_forks():
        return value
    _warn_once(
        "start_method_split",
        "'multiprocess' and 'multiprocessing' disagree about the start method "
        f"({multiprocessing_start_method()!r} against 'fork'), so "
        "train_on_responses_only is being held to one worker rather than left to "
        f"size itself. Set {NUM_PROC_ENV_VAR} to override.",
    )
    return 1


def resolve_responses_only_num_proc(trainer, num_proc):
    """Bounds train_on_responses_only from outside, as its own auto-sizing is uncapped (#2693)."""
    # Mirrors that helper's check, which treats bools as auto.
    was_auto = num_proc is None or type(num_proc) is not int
    rows = _largest_split_rows(trainer)
    small = rows is None or rows < ZOO_MIN_ROWS_FOR_MULTIPROC

    if not was_auto:
        resolved = get_dataset_num_proc(num_proc, serial_as_none = False)
        if resolved == 1 and small:
            # None lets the helper's own guard run small splits in-process.
            return None
        return _serial_for_the_zoo(resolved)

    if small:
        env_set, env_value = _from_environment()
        if env_set and env_value is not None:
            return env_value
        return num_proc

    return _serial_for_the_zoo(get_dataset_num_proc(None, serial_as_none = False))
