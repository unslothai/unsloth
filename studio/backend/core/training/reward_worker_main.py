# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Runs inside the sandbox and scores batches for Python rewards. Standard library only.

The sandbox gives the process no stdin (MXC), so requests and replies are files in the workdir:
``req-<n>.json`` in, ``res-<n>.json`` out, each written to a temp name and renamed into place.
"""

import copy
import inspect
import json
import math
import os
import shutil
import signal
import stat
import sys
import threading
import time
import traceback
import types

POLL_SECONDS = 0.002
# Between batches (minutes of generation) the worker polls slower.
IDLE_POLL_SECONDS = 0.05
IDLE_AFTER_SECONDS = 1.0
# The host touches "alive" every few seconds; a host that died without saying stop goes quiet.
ALIVE_TIMEOUT_SECONDS = 60.0
SETUP_TIMEOUT_SECONDS = 60.0
WATCHDOG_GRACE_SECONDS = 5.0
# rewards.MAX_SCORE: this file runs on its own in the worker, so it keeps a copy.
MAX_SCORE = 1_000_000.0


def _retry(action, seconds = 10.0):
    # Windows: a virus scanner can hold a file it just saw appear for a few milliseconds.
    deadline = time.monotonic() + seconds
    while True:
        try:
            return action()
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.005)


# Reward code can write this directory, so the host never opens a name in it through a link
# the reward planted (that would write or read a host file outside the sandbox).
_NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)


def put(path, payload):
    data = json.dumps(payload).encode("utf-8")

    def write():
        # A fresh, unguessable name created exclusively; the rename then replaces a planted link
        # at ``path`` instead of following it.
        tmp = f"{path}.{os.urandom(8).hex()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NO_FOLLOW, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        return tmp

    tmp = _retry(write)
    _retry(lambda: os.replace(tmp, path))


def read_text(
    path,
    tail = None,
    limit = None,
):
    # Non-blocking, then regular files only: a FIFO the reward put there would hang the reader.
    fd = os.open(path, os.O_RDONLY | _NO_FOLLOW | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise OSError(f"{os.path.basename(path)} is not a regular file.")
        if tail is not None:
            f.seek(max(0, info.st_size - tail))
        # Read one past the limit, not st_size: the file can still grow after the fstat.
        data = f.read() if limit is None else f.read(limit + 1)
        if limit is not None and len(data) > limit:
            raise OSError(f"{os.path.basename(path)} is over {limit} bytes.")
        return data.decode("utf-8", errors = "replace")


def take(path, limit = None):
    data = _retry(lambda: json.loads(read_text(path, limit = limit)))
    _retry(lambda: os.remove(path))
    return data


def _error_line(exc):
    lines = traceback.format_exception_only(type(exc), exc)
    return (lines[-1] if lines else repr(exc)).strip()[:2000]


def _install_unsloth_helpers(path):
    """Notebook rewards do ``from unsloth import execute_with_time_limit`` and friends. Importing
    unsloth here would need a GPU the sandbox can't see, so load just those helpers from
    unsloth_zoo/rl_environments.py and serve them as ``unsloth``."""
    if not path or "unsloth" in sys.modules:
        return
    import importlib.util

    spec = importlib.util.spec_from_file_location("unsloth_rl_environments", path)
    helpers = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = helpers
    spec.loader.exec_module(helpers)
    shim = types.ModuleType("unsloth")
    for name in getattr(helpers, "__all__", ()):
        setattr(shim, name, getattr(helpers, name))
    sys.modules["unsloth"] = shim


def _load(specs, workdir):
    funcs, errors = {}, {}
    for spec in specs:
        name = spec["name"]
        # Registered, as an import would be: dataclasses and pickle look a class's module up by name.
        module = types.ModuleType("reward_" + name.replace("-", "_"))
        sys.modules[module.__name__] = module
        namespace = module.__dict__
        try:
            # A spawned process pool (the Windows and macOS default) imports it from this folder.
            path = os.path.join(workdir, module.__name__ + ".py")
            with open(path, "w", encoding = "utf-8") as f:
                f.write(spec["code"])
            module.__file__ = path
            code = compile(spec["code"], path, "exec")
            exec(code, namespace)
            fn = namespace.get(spec["entry"])
            if not callable(fn):
                raise NameError(spec["entry"] + " is not defined by the reward code")
            funcs[name] = fn
        except BaseException as exc:  # noqa: BLE001 - reported back, never kills the worker
            errors[name] = _error_line(exc)
    return funcs, errors


def _takes(fn, name):
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(p.kind is p.VAR_KEYWORD or p.name == name for p in params)


# How long a failed batch may spend re-running rows one at a time to find the one that raised.
ROW_SEARCH_SECONDS = 10.0
UNSCORED_HINT = "Return None for a row the reward cannot score."


class RewardRaised(Exception):
    pass


def _call(fn, request):
    kwargs = dict(request.get("kwargs") or {})
    # answer_raw is added by the host, not the dataset; a reward that doesn't name it never sees it.
    if "answer_raw" in kwargs and not _takes(fn, "answer_raw"):
        del kwargs["answer_raw"]
    return fn(
        prompts = request.get("prompts"),
        completions = request.get("completions"),
        **kwargs,
    )


def _row(request, i, n):
    def cut(value):
        return value[i : i + 1] if isinstance(value, list) and len(value) == n else value

    return {
        "prompts": cut(request.get("prompts")),
        "completions": cut(request.get("completions")),
        "kwargs": {k: cut(v) for k, v in (request.get("kwargs") or {}).items()},
    }


def _failing_row(fn, request, n):
    """The first row that raises on its own, or None (the batch only fails as a whole, or the
    search ran out of time)."""
    deadline = time.monotonic() + ROW_SEARCH_SECONDS
    for i in range(n if n > 1 else 0):
        if time.monotonic() > deadline:
            return None
        try:
            _call(fn, copy.deepcopy(_row(request, i, n)))
        except BaseException:  # noqa: BLE001
            return i
    return None


def _score(fn, request):
    n = len(request.get("completions") or [])
    try:
        out = _call(fn, copy.deepcopy(request))
    except BaseException as exc:  # noqa: BLE001 - reported with the row that raised
        row = _failing_row(fn, request, n)
        where = "" if row is None else "row index %d of %d: " % (row, n)
        raise RewardRaised("%s%s. %s" % (where, _error_line(exc).rstrip("."), UNSCORED_HINT))
    out = list(out) if out is not None else []
    if len(out) != n:
        raise ValueError("returned %d scores for %d completions" % (len(out), n))
    scores = []
    for i, value in enumerate(out):
        if value is None:
            scores.append(None)
            continue
        value = float(value)
        # NaN is "doesn't apply", like None; an infinity is out of range like any huge score.
        if math.isnan(value):
            scores.append(None)
            continue
        if abs(value) > MAX_SCORE:
            raise ValueError(
                "returned %g at row index %d, outside -1,000,000 to 1,000,000" % (value, i)
            )
        scores.append(value)
    return scores


LOG_LIMIT_CHARS = 1024 * 1024


class _BoundedLog:
    """worker.log up to a cap, then output is dropped: a reward printing in a loop must not fill
    the disk. Only the tail is ever read back."""

    def __init__(self, path: str, limit: int):
        self._file = open(path, "a", encoding = "utf-8", buffering = 1)
        self._left = limit

    def write(self, text: str) -> int:
        if self._left > 0:
            kept = text[: self._left]
            self._left -= len(kept)
            self._file.write(kept)
            if self._left <= 0:
                self._file.write("\n[worker.log is full; later output is dropped]\n")
        return len(text)

    def __getattr__(self, name):
        return getattr(self._file, name)


_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x100
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x200
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


def _limit_job(kernel32, handle, limit_bytes):
    """The Windows reward job ends its processes when its owner dies, and stands in for RLIMIT_AS:
    a commit cap on every process in it and on the job as a whole, so children can't add up past it."""
    if not handle:
        return False
    import ctypes
    from ctypes import wintypes

    class _Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _Io(ctypes.Structure):
        _fields_ = [
            (n, ctypes.c_uint64)
            for n in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )
        ]

    class _Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _Basic),
            ("IoInfo", _Io),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    info = _Extended()
    info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if limit_bytes:
        info.BasicLimitInformation.LimitFlags |= (
            _JOB_OBJECT_LIMIT_PROCESS_MEMORY | _JOB_OBJECT_LIMIT_JOB_MEMORY
        )
        info.ProcessMemoryLimit = int(limit_bytes)
        info.JobMemoryLimit = int(limit_bytes)
    return bool(
        kernel32.SetInformationJobObject(
            handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
    )


def _cap_own_memory(limit_bytes, kernel32 = None):
    """Puts this worker in a job of its own with the memory cap, before any reward code runs.

    The host also caps the job it puts the launched process in, but under MXC that process is the
    launcher, which may start this worker before the host's job exists, and job membership is
    fixed when a process is created."""
    if not limit_bytes or (kernel32 is None and os.name != "nt"):
        return False
    import ctypes
    from ctypes import wintypes

    if kernel32 is None:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    job = kernel32.CreateJobObjectW(None, None)
    if not job or not _limit_job(kernel32, job, limit_bytes):
        return False
    # The handle stays open for the worker's life; the job goes when the worker does.
    return bool(kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()))


_SANDBOX = None
# The owner's Seatbelt sandbox, and a managed account's confinement on macOS.
SEATBELT_BACKENDS = ("macos-seatbelt", "sandbox-exec")


def _kill_sandbox_members():
    # Seatbelt lets a sandboxed process signal only its own sandbox and kill(-1) skips the caller,
    # so this reaches exactly the processes a reward moved out of the worker's group.
    if _SANDBOX not in SEATBELT_BACKENDS or sys.platform != "darwin":
        return
    try:
        import ctypes

        check = ctypes.CDLL(None).sandbox_check
        check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        check.restype = ctypes.c_int
        if check(os.getpid(), None, 0) != 1:  # not actually sandboxed: never signal everything
            return
        os.kill(-1, signal.SIGKILL)
    except Exception:  # noqa: BLE001
        pass


def _kill_descendants():
    # Linux: the worker is a child subreaper, so a process a reward detached is still below it.
    if not sys.platform.startswith("linux"):
        return
    me = os.getpid()
    for _ in range(50):
        parent = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open("/proc/" + entry + "/stat", encoding = "utf-8", errors = "replace") as f:
                    state, ppid = f.read().rpartition(")")[2].split()[:2]
            except (OSError, ValueError):
                continue
            if state != "Z":
                parent[int(entry)] = int(ppid)
        below = {me}
        while True:
            more = {pid for pid, ppid in parent.items() if ppid in below} - below
            if not more:
                break
            below |= more
        below.discard(me)
        if not below:
            return
        for pid in below:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(0.02)


def _orphaned(workdir, log):
    try:
        log.close()
    except Exception:  # noqa: BLE001
        pass
    _kill_descendants()
    shutil.rmtree(workdir, ignore_errors = True)
    _kill_sandbox_members()
    if os.name != "nt" and os.getpgrp() == os.getpid():
        try:
            os.killpg(os.getpgrp(), signal.SIGKILL)
        except OSError:
            pass
    os._exit(0)


# POSIX reparents a worker whose host died, and no reward can fake that, unlike `alive`, which
# a reward can keep fresh. Windows doesn't reparent; there the host's job holds the worker.
_HOST_PID = None


def _host_quiet(alive_path):
    # lstat and a regular file only: a link the reward put there could point at a file it keeps
    # fresh itself.
    if _HOST_PID is not None and os.getppid() != _HOST_PID:
        return None
    try:
        st = os.lstat(alive_path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return time.time() - st.st_mtime


def _watch_host(workdir, log):
    alive_path = os.path.join(workdir, "alive")
    while True:
        time.sleep(1.0)
        quiet = _host_quiet(alive_path)
        if quiet is None or quiet > ALIVE_TIMEOUT_SECONDS + WATCHDOG_GRACE_SECONDS:
            _orphaned(workdir, log)


def main(watch_host = False):
    global _HOST_PID, _SANDBOX
    if os.name != "nt":
        _HOST_PID = os.getppid()
    workdir = os.getcwd()
    # Notebook rewards print a lot; a pipe nobody drains would block them.
    log = _BoundedLog(os.path.join(workdir, "worker.log"), LOG_LIMIT_CHARS)
    sys.stdout = sys.stderr = log
    if watch_host:
        # Before any reward code runs: a reward stuck at import would never reach the idle loop.
        threading.Thread(target = _watch_host, args = (workdir, log), daemon = True).start()
    setup_path = os.path.join(workdir, "rewards.json")
    # Written once the worker is in its Windows job, so no reward starts a child outside it.
    deadline = time.monotonic() + SETUP_TIMEOUT_SECONDS
    while not os.path.exists(setup_path):
        if os.path.exists(os.path.join(workdir, "stop")) or time.monotonic() > deadline:
            return 0
        time.sleep(POLL_SECONDS)
    with open(setup_path, encoding = "utf-8") as f:
        setup = json.load(f)
    specs = setup["specs"]
    _SANDBOX = setup.get("sandbox")
    limit = setup.get("memory_limit_bytes")
    try:
        capped = _cap_own_memory(limit)
    except Exception:  # noqa: BLE001 - refused below
        capped = False
    if os.name == "nt" and limit and not capped:
        # Under MXC the host's job may hold only the launcher, so nothing else caps this worker.
        refusal = "could not apply the Sandbox memory limit to the reward worker"
        specs, refused = [], {spec["name"]: refusal for spec in specs}
    else:
        refused = {}
    try:
        _install_unsloth_helpers(setup.get("unsloth_helpers"))
    except Exception as exc:  # noqa: BLE001 - only rewards that use them will fail, by name
        print("Could not load the unsloth notebook helpers:", _error_line(exc))
    funcs, errors = _load(specs, workdir)
    errors.update(refused)
    put(os.path.join(workdir, "ready.json"), {"loaded": sorted(funcs), "errors": errors})
    seq = 0
    alive_path = os.path.join(workdir, "alive")
    next_check = 0.0
    last_request = time.monotonic()
    while True:
        req_path = os.path.join(workdir, "req-%d.json" % seq)
        if not os.path.exists(req_path):
            if os.path.exists(os.path.join(workdir, "stop")):
                return 0
            now = time.monotonic()
            if now >= next_check:
                next_check = now + 1.0
                quiet = _host_quiet(alive_path)
                if quiet is None or quiet > ALIVE_TIMEOUT_SECONDS:
                    # The host died without cleaning up (OOM kill, SIGTERM): nobody else will.
                    log.close()
                    _kill_descendants()
                    shutil.rmtree(workdir, ignore_errors = True)
                    _kill_sandbox_members()
                    return 0
            idle = now - last_request > IDLE_AFTER_SECONDS
            time.sleep(IDLE_POLL_SECONDS if idle else POLL_SECONDS)
            continue
        last_request = time.monotonic()
        request = take(req_path)
        result = {"scores": {}, "errors": {}}
        for name in request.get("rewards") or []:
            fn = funcs.get(name)
            if fn is None:
                result["errors"][name] = errors.get(name, "reward is not loaded")
                continue
            try:
                result["scores"][name] = _score(fn, request)
            except RewardRaised as exc:
                result["errors"][name] = str(exc)[:2000]
            except BaseException as exc:  # noqa: BLE001 - one bad reward must not end the run's worker
                result["errors"][name] = _error_line(exc)
        put(os.path.join(workdir, "res-%d.json" % seq), result)
        seq += 1


if __name__ == "__main__":
    sys.exit(main(watch_host = True))
