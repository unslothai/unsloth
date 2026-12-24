# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Python rewards: user code scored in one long-lived worker inside the OS sandbox.

The worker is launched through the same ``os_sandbox`` path as the chat Python tool (MXC on
Windows, bubblewrap on Linux, Seatbelt on macOS). A training run asks for ``required`` unless the
user opted into ``auto`` (software safeguards), and records which one it got in its RL metrics.
"""

from __future__ import annotations

import atexit
import itertools
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional

from core.training import reward_worker_main as _worker_io
from core.training.rewards import MAX_SCORE, PREFILL_COLUMN, PROMPT_TURNS_COLUMN, TOOLS_COLUMN

try:
    import resource as _resource
except ImportError:  # Windows
    _resource = None

_libc = None
if sys.platform.startswith("linux"):
    import ctypes
    _libc = ctypes.CDLL(None)
_PR_SET_CHILD_SUBREAPER = 36

logger = logging.getLogger(__name__)

READY_TIMEOUT_SECONDS = 120.0
BATCH_TIMEOUT_SECONDS = 300.0
HEARTBEAT_SECONDS = 10.0
_POLL_SECONDS = 0.002
_WORKER_SOURCE = Path(__file__).with_name("reward_worker_main.py")
# TRL passes these next to the dataset columns; none of them mean anything outside the trainer.
_TRAINER_KWARGS = frozenset(
    {"trainer_state", "completion_ids", "log_extra", "log_metric", "environments"}
)
# The bundled exact-answer rule's reference_extract.
_HASH_ANSWER = re.compile(r"####[ \t]*([^\n]+?)\s*\Z")


class PythonRewardError(RuntimeError):
    pass


ISOLATION_FIELD = "grpo_python_reward_isolation"
# The sandbox's remediation is written for the chat tools; these say the same for a reward.
_TOOL_WORDING = (
    ("To isolate tool calls, ", "To isolate them, "),
    ("; Unsloth picks it up within a minute, no restart needed.", ", then try again."),
)


def sandbox_refusal(reason: str, remediation: str = "") -> str:
    """The one refusal Try it, Start and training show when Python rewards need an OS sandbox
    this host cannot start: the fix in plain words, no internal error codes."""
    from core.inference.os_sandbox import _FALLBACK_NOTE

    detail = (remediation or "").replace(_FALLBACK_NOTE, "").strip()
    for old, new in _TOOL_WORDING:
        detail = detail.replace(old, new)
    if not detail:
        # "OS_ISOLATION_UNAVAILABLE: ... SandboxUnavailableError: why" -> "why"
        detail = re.sub(r"^(?:[A-Z_]+:\s*)?(?:.*?\b\w+Error:\s*)?", "", str(reason)).strip()
        detail = detail[:1].upper() + detail[1:]
        if detail and not detail.endswith("."):
            detail += "."
    return (
        f"Python rewards need the OS sandbox, and this system has none. {detail} To run them "
        "with software safeguards only, which do not stop a reward from reading your files or "
        "writing outside its folder, set Python reward isolation to Auto "
        f'({ISOLATION_FIELD}: "auto"). Neither setting limits the network.'
    ).replace("  ", " ")


def _account_confinement():
    """The confinement the chat Python tool gives a managed account, which neither isolation
    setting replaces; None for the owner. Raises where the host cannot confine the account."""
    from utils.account_context import is_owner_context

    if is_owner_context():
        return None
    from core.inference.tool_confinement import account_confinement
    from core.inference.tools import _SANDBOX_SITE_DIR

    confinement = account_confinement(_SANDBOX_SITE_DIR)
    return confinement if confinement.confines else None


def python_isolation_refusal(mode: str) -> Optional[str]:
    """What a run would be refused with on this host, or None. The same checks the reward
    worker's launch makes, so Start and Try it agree."""
    from core.inference.tool_confinement import ToolConfinementUnavailable

    try:
        if _account_confinement() is not None:
            return None
    except ToolConfinementUnavailable as exc:
        return str(exc)
    if mode != "required":
        return None
    from core.inference import os_sandbox

    capability = os_sandbox.capability_snapshot(
        execution_kind = "python", selected_executable = sys.executable
    )
    if capability.available:
        return None
    return sandbox_refusal(capability.reason, capability.remediation)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _jsonable(tolist())
    return str(value)


def _final_answers(kwargs: dict[str, Any]) -> dict[str, Any]:
    # GSM8K answers end in "#### 72": rewards get the bare answer, as in the notebooks, and the
    # full text under answer_raw.
    answers = kwargs.get("answer")
    if not isinstance(answers, (list, tuple)):
        return kwargs
    parsed = []
    for value in answers:
        match = _HASH_ANSWER.search(value) if isinstance(value, str) else None
        parsed.append(match.group(1) if match else value)
    return {"answer_raw": list(answers), **kwargs, "answer": parsed}


def _safe_env(workdir: str) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": workdir,
        "TMP": workdir,
        "TEMP": workdir,
        "TMPDIR": workdir,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
    }
    for key in ("SystemRoot", "PATHEXT", "VIRTUAL_ENV"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def _unsloth_helpers_path() -> Optional[str]:
    import importlib.util

    try:
        spec = importlib.util.find_spec("unsloth_zoo")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for root in spec.submodule_search_locations:
        path = os.path.join(root, "rl_environments.py")
        if os.path.isfile(path):
            return path
    return None


def _kill_tree(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                stdin = subprocess.DEVNULL,
                stdout = subprocess.DEVNULL,
                stderr = subprocess.DEVNULL,
                timeout = 10,
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check = False,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001 - fall through to a plain kill
        pass
    try:
        proc.kill()
        proc.wait(timeout = 10)
    except Exception:  # noqa: BLE001
        pass


_JOB_OBJECT_LIMIT_PROCESS_MEMORY = _worker_io._JOB_OBJECT_LIMIT_PROCESS_MEMORY
_limit_job = _worker_io._limit_job


def _windows_job(proc):
    # taskkill /T cannot reach the children of an exited worker; a job object can, and it carries
    # the memory cap POSIX gets from RLIMIT_AS.
    if os.name != "nt" or proc is None:
        return None
    try:
        from core.inference.tools import _windows_job_capture
        job = _windows_job_capture(proc)
    except Exception:  # noqa: BLE001 - taskkill on a live worker is the fallback
        return None
    if job is not None:
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = job._kernel32
            setter = kernel32.SetInformationJobObject
            if hasattr(setter, "argtypes"):  # explicit widths, or ctypes truncates the handle
                setter.argtypes = [
                    wintypes.HANDLE,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    wintypes.DWORD,
                ]
                setter.restype = wintypes.BOOL
            limited = _limit_job(kernel32, job._handle, _reward_as_bytes)
        except Exception:  # noqa: BLE001 - the job still cleans up children
            limited = False
        if not limited:
            logger.warning("Python rewards: could not set the job limits on Windows.")
    return job


def _kill_group(proc, job = None) -> None:
    # A reward's children stay in the worker's group after it exits; _kill_tree skips an exited worker.
    if job is not None:
        try:
            job.terminate()
        except Exception:  # noqa: BLE001
            pass
        job.close()
        return
    if os.name == "nt" or proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass


# No CPU cap: one worker scores a whole run, and the batch timeout bounds a stuck call.
REWARD_FSIZE_BYTES = 100 * 1024 * 1024
# RLIMIT_FSIZE caps one file (and Windows has none), so the host also caps the folder as a whole.
REWARD_WORKDIR_BYTES = 1024 * 1024 * 1024
REWARD_WORKDIR_ENTRIES = 100_000
_QUOTA_CHECK_SECONDS = 1.0
_REPLY_LIMIT_BYTES = 16 * 1024 * 1024
# Memory is polled faster during a batch: on macOS this is the only memory cap there is.
_MEMORY_CHECK_SECONDS = 0.25
# With no batch running: a reward's leftover thread would otherwise spin for the whole run.
IDLE_CPU_SECONDS = HEARTBEAT_SECONDS / 2
REWARD_NOFILE = 4096
REWARD_NPROC = 10000
# The chat tools' override: the cap counts every process and thread the user already runs.
_NPROC_ENV = "UNSLOTH_STUDIO_SANDBOX_NPROC"
# Resolved before the fork: the settings store cannot be read in the child.
_reward_as_bytes: Optional[int] = None


def _reward_nproc() -> int:
    try:
        return int(os.environ.get(_NPROC_ENV, REWARD_NPROC))
    except ValueError:
        return REWARD_NPROC


def _reward_worker_preexec() -> None:
    os.setsid()
    if _libc is not None:
        # A process a reward detaches (setsid, then fork) is reparented to the worker, not to init.
        _libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    if _resource is None:
        return
    limits = [
        (_resource.RLIMIT_FSIZE, REWARD_FSIZE_BYTES),
        (_resource.RLIMIT_NOFILE, REWARD_NOFILE),
        (getattr(_resource, "RLIMIT_NPROC", None), _reward_nproc()),
        (_resource.RLIMIT_AS, _reward_as_bytes),
    ]
    for limit, value in limits:
        if limit is None or value is None:
            continue
        try:
            _soft, hard = _resource.getrlimit(limit)
            target = value if hard == _resource.RLIM_INFINITY else min(value, hard)
            _resource.setrlimit(limit, (target, target))
        except (ValueError, OSError):
            pass


def _disk_bytes(st: os.stat_result) -> int:
    # Allocated blocks too: fallocate(KEEP_SIZE) takes disk without growing st_size.
    return max(st.st_size, getattr(st, "st_blocks", 0) * 512)


def _tree_rss(pid: int, extra = ()) -> int:
    # RLIMIT_AS is per process (and refused on macOS): the host sums the tree, so a reward's
    # children can't each take the whole cap.
    total = 0
    try:
        import psutil
    except ImportError:
        return 0
    for p in _worker_pids(pid, extra):
        try:
            total += psutil.Process(p).memory_info().rss
        except Exception:  # noqa: BLE001 - a process that just exited
            continue
    return total


def _tree_cpu(pid: int, extra = ()) -> float:
    try:
        import psutil
    except ImportError:
        return 0.0
    total = 0.0
    for p in _worker_pids(pid, extra):
        try:
            t = psutil.Process(p).cpu_times()
            # A child's time moves to its parent's children_* once waited for (always 0 off Linux).
            total += t.user + t.system + t.children_user + t.children_system
        except Exception:  # noqa: BLE001 - a process that just exited
            continue
    return total


def _worker_pids(pid: int, extra = ()) -> list[int]:
    pids = [pid]
    try:
        import psutil
        pids += [c.pid for c in psutil.Process(pid).children(recursive = True)]
    except Exception:  # noqa: BLE001 - the worker alone still counts
        pass
    return list(dict.fromkeys([*pids, *extra]))


_sandbox_check = None


def _with_worker_mark(confinement, workdir: str):
    """On macOS an account's profile is the same for every tool it runs. Refusing this worker its
    own heartbeat file is what tells its processes from the account's others."""
    if confinement.mechanism != "sandbox-exec":
        return confinement
    from core.inference.tool_confinement import _sbpl

    *command, profile = confinement.wrapper
    alive = _sbpl(os.path.join(workdir, "alive"))
    profile += f"(deny file-write* (literal {alive}))\n"
    return replace(confinement, wrapper = (*command, profile))


def _seatbelt_members(workdir: Optional[str], refused: Optional[str] = None) -> list[int]:
    """Every process in this worker's Seatbelt sandbox, including one a reward moved out of the
    worker's group and tree (setsid, then fork): sandboxed, may write the worker's folder, may
    not write ``refused`` (the temp folder holding it by default). Seatbelt has no rule that
    refuses setsid."""
    global _sandbox_check
    if sys.platform != "darwin" or not workdir:
        return []
    refused = refused or os.path.dirname(workdir)
    if not os.path.exists(refused):  # refused to everyone, so it would match other sandboxes
        return []
    try:
        import ctypes
        import psutil

        if _sandbox_check is None:
            check = ctypes.CDLL(None).sandbox_check
            # Variadic: the path goes as a fourth argument beyond these.
            check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
            check.restype = ctypes.c_int
            _sandbox_check = check
        pids = psutil.pids()
    except Exception:  # noqa: BLE001 - the tracked pids still apply
        return []
    own, denied = (ctypes.c_char_p(p.encode()) for p in (workdir, refused))

    def writable(pid, path):
        return _sandbox_check(pid, b"file-write-data", 1, path) == 0

    me = os.getpid()
    return [
        p
        for p in pids
        if p != me
        and _sandbox_check(p, None, 0) == 1
        and writable(p, own)
        and not writable(p, denied)
    ]


def _unlinked_open_bytes(pid: int, extra = ()) -> int:
    """Disk the worker tree holds in files it deleted but kept open: no folder scan sees them.
    Linux reads /proc (always there, and gives allocated blocks); macOS asks its own lsof."""
    if os.name == "nt":
        return 0
    if os.path.isdir("/proc/self/fd"):
        seen, total = set(), 0
        for p in _worker_pids(pid, extra):
            fd_dir = f"/proc/{p}/fd"
            try:
                fds = os.listdir(fd_dir)
            except OSError:
                continue
            for fd in fds:
                path = os.path.join(fd_dir, fd)
                try:
                    if not os.readlink(path).endswith(" (deleted)"):
                        continue
                    st = os.stat(path)
                except OSError:
                    continue
                if (st.st_dev, st.st_ino) not in seen:
                    seen.add((st.st_dev, st.st_ino))
                    total += _disk_bytes(st)
        return total
    lsof = shutil.which("lsof") or "/usr/sbin/lsof"
    try:
        out = subprocess.run(
            [lsof, "-nP", "+L1", "-a", "-p", ",".join(map(str, _worker_pids(pid, extra))), "-Fs"],
            capture_output = True,
            text = True,
            encoding = "utf-8",
            errors = "replace",
            timeout = 10,
            check = False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(int(line[1:]) for line in out.splitlines() if line[:1] == "s" and line[1:].isdigit())


def _scratch_dirs(
    prepared,
    pid: Optional[int],
    extra = (),
) -> list[str]:
    """Where a sandboxed reward can write besides its folder: Seatbelt's private temp folder, and
    bubblewrap's /tmp and /dev/shm, which are the host's RAM and visible only through /proc."""
    if prepared is None:
        return []
    dirs = [path for path in prepared.cleanup_paths if os.path.isdir(path)]
    if prepared.backend != "bubblewrap" or pid is None:
        return dirs
    seen = set()
    for name in ("tmp", "dev/shm"):
        try:
            seen.add(os.stat(f"/{name}").st_dev)
        except OSError:
            pass
    for p in _worker_pids(pid, extra):
        for name in ("tmp", "dev/shm"):
            path = f"/proc/{p}/root/{name}"
            try:
                device = os.stat(path).st_dev
            except OSError:
                continue
            if device not in seen:
                seen.add(device)
                dirs.append(path)
    return dirs


def _workdir_over_quota(
    root: str,
    pid: Optional[int] = None,
    extra = (),
    scratch = (),
) -> bool:
    """Whether the worker holds more than the quota: its folder and ``scratch``, counted without
    following links or entering other mounts, plus files it deleted but kept open."""
    total = _unlinked_open_bytes(pid, extra) if pid is not None else 0
    if total > REWARD_WORKDIR_BYTES:
        return True
    entries = 0
    stack = []
    for top in (root, *scratch):
        try:
            stack.append((top, os.lstat(top).st_dev))
        except OSError:
            continue
    while stack:
        folder, device = stack.pop()
        try:
            it = os.scandir(folder)
        except OSError:
            continue
        with it:
            for entry in it:
                entries += 1
                try:
                    st = os.lstat(entry.path)
                    if st.st_dev != device:
                        continue
                    if entry.is_dir(follow_symlinks = False):
                        stack.append((entry.path, device))
                    else:
                        total += _disk_bytes(st)
                except OSError:
                    continue
                if total > REWARD_WORKDIR_BYTES or entries > REWARD_WORKDIR_ENTRIES:
                    return True
    return False


WORKDIR_PREFIX = "unsloth-rewards-"


def _confined_workdir_root() -> str:
    from utils.paths.storage_roots import ensure_dir, tmp_root

    root = tmp_root()
    ensure_dir(root)
    return os.path.realpath(root)  # Seatbelt matches canonical paths


def _sweep_orphan_workdirs(root: Optional[str] = None) -> None:
    # A host killed hard never runs close(), and a sandboxed worker may not remove its folder.
    stale = time.time() - 2 * _worker_io.ALIVE_TIMEOUT_SECONDS
    try:
        entries = list(os.scandir(root or tempfile.gettempdir()))
    except OSError:
        return
    for entry in entries:
        if not entry.name.startswith(WORKDIR_PREFIX):
            continue
        try:
            if not entry.is_dir(follow_symlinks = False):
                continue
            try:
                seen = os.lstat(os.path.join(entry.path, "alive")).st_mtime
            except FileNotFoundError:
                seen = entry.stat(follow_symlinks = False).st_mtime
            if seen < stale:
                shutil.rmtree(entry.path, ignore_errors = True)
        except OSError:
            continue


def _checked_result(
    result: Any, names: list[str], n: int
) -> tuple[dict[str, list[Optional[float]]], dict[str, str]]:
    """The worker's reply checked again here: reward code runs in the worker and can write it.
    Each reward gets ``n`` finite scores (or None), or an error of its own."""
    result = result if isinstance(result, dict) else {}
    scores = result.get("scores") if isinstance(result.get("scores"), dict) else {}
    errors = result.get("errors") if isinstance(result.get("errors"), dict) else {}
    good: dict[str, list[Optional[float]]] = {}
    bad: dict[str, str] = {}
    for name in names:
        values = scores.get(name)
        if name in errors:
            bad[name] = str(errors[name])[:2000]
        elif not isinstance(values, list):
            bad[name] = "returned no scores"
        elif len(values) != n:
            bad[name] = f"returned {len(values)} scores for {n} completions"
        elif not all(
            v is None
            or (
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                # False for NaN and infinity too; isfinite() raises on an int past float range.
                and abs(v) <= MAX_SCORE
            )
            for v in values
        ):
            bad[name] = "returned a score that is not None or a number from -1,000,000 to 1,000,000"
        else:
            good[name] = [None if v is None else float(v) for v in values]
    return good, bad


class RewardWorker:
    """One sandboxed process holding every Python reward of a run."""

    def __init__(
        self,
        specs: list[dict],
        *,
        mode: str = "auto",
        batch_timeout: float = BATCH_TIMEOUT_SECONDS,
        strict: bool = True,
    ):
        self.specs = [{"name": s["name"], "entry": s["entry"], "code": s["code"]} for s in specs]
        self.mode = mode
        # Training refuses a reward that does not load; Try it scores the others and names it.
        self.strict = strict
        self.batch_timeout = batch_timeout
        self.isolation: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._seq = 0
        self._proc = None
        self._job = None
        self._prepared = None
        self._workdir: Optional[str] = None
        self._closed = threading.Event()
        self._over_quota = False
        self._ready = False
        self._batches = 0
        # pid -> start time of every process seen in the tree: one that later leaves it is still killed.
        self._seen: dict[int, float] = {}

    def _heartbeat(self) -> None:
        last = None
        while not self._closed.wait(HEARTBEAT_SECONDS):
            if self._check_quota():
                return
            last = self._check_idle_cpu(last)
            if self._over_quota:
                return
            try:
                # Rewritten, not touched: touch() would follow a link the reward put there.
                _worker_io.put(os.path.join(self._workdir, "alive"), {})
            except (OSError, TypeError):
                return

    def start(self) -> "RewardWorker":
        from core.inference import os_sandbox

        if self._workdir is not None:
            raise PythonRewardError("This reward worker was already started.")
        global _reward_as_bytes
        try:
            from utils import sandbox_memory_limit
            _reward_as_bytes = sandbox_memory_limit.memory_limit_bytes()
        except Exception:  # noqa: BLE001 - no memory cap rather than no worker
            _reward_as_bytes = None
        if _reward_as_bytes and os.name != "nt":
            # Off Windows the cap on the whole tree is the host's psutil check (macOS refuses
            # RLIMIT_AS outright), so without psutil there would be no cap at all.
            try:
                import psutil  # noqa: F401
            except ImportError:
                raise PythonRewardError(
                    "Python rewards need the psutil package to hold them to the Sandbox memory "
                    "limit, and this install is missing it. Reinstall Unsloth Studio."
                ) from None
        from core.inference.tool_confinement import ToolConfinementUnavailable

        try:
            confinement = _account_confinement()
        except ToolConfinementUnavailable as exc:
            raise PythonRewardError(str(exc)) from None
        preexec = None if os.name == "nt" else _reward_worker_preexec
        if confinement is not None and confinement.preexec is not None:
            from core.inference.tools import _run_preexecs
            preexec = partial(_run_preexecs, preexec, confinement.preexec)
        # A confined worker can only write inside its account's own roots.
        root = None if confinement is None else _confined_workdir_root()
        _sweep_orphan_workdirs(root)
        self._workdir = tempfile.mkdtemp(prefix = WORKDIR_PREFIX, dir = root)
        Path(self._workdir, "alive").touch()
        shutil.copyfile(_WORKER_SOURCE, os.path.join(self._workdir, "worker.py"))
        try:
            self._prepared = os_sandbox.prepare_tool_launch(
                os_sandbox.ToolLaunchPlan(
                    argv = (sys.executable, "-u", os.path.join(self._workdir, "worker.py")),
                    workdir = self._workdir,
                    env = _safe_env(self._workdir),
                    preexec_fn = preexec,
                    # "full": the account's confinement is the boundary, as for its chat tools.
                    requested_mode = self.mode if confinement is None else "full",
                    execution_kind = "python",
                    model_cache_read_only = True,
                )
            )
            if confinement is not None:
                confinement = _with_worker_mark(confinement, self._workdir)
                self._prepared.argv = tuple(confinement.wrap(list(self._prepared.argv)))
                self._prepared.backend = confinement.mechanism
            popen_kwargs: dict[str, Any] = {
                "cwd": self._prepared.workdir,
                "env": self._prepared.env,
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "close_fds": self._prepared.close_fds,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            else:
                popen_kwargs["preexec_fn"] = self._prepared.preexec_fn
                if self._prepared.pass_fds:
                    popen_kwargs["pass_fds"] = tuple(self._prepared.pass_fds)
            self._proc = os_sandbox.spawn_prepared_launch(self._prepared, **popen_kwargs)
            self._job = _windows_job(self._proc)
            # From spawn, not ready: loading can outlast the worker's host watchdog.
            threading.Thread(target = self._heartbeat, daemon = True).start()
            # Only now: the worker waits for this before it runs any reward code.
            _worker_io.put(
                os.path.join(self._workdir, "rewards.json"),
                {
                    "specs": self.specs,
                    "unsloth_helpers": _unsloth_helpers_path(),
                    "memory_limit_bytes": _reward_as_bytes,
                    "sandbox": self._prepared.backend,
                },
            )
            record = self._prepared.execution_record
            self.isolation = {
                "backend": self._prepared.backend,
                "os_isolation": confinement is not None or bool(record and record.os_isolation),
            }
            ready = self._wait_for("ready.json", READY_TIMEOUT_SECONDS)
            # Reward code has run by now and can write this file.
            errors = ready.get("errors") if isinstance(ready, dict) else None
            if not isinstance(errors, dict):
                raise PythonRewardError("The reward worker wrote an unreadable ready.json.")
            if errors and self.strict:
                raise PythonRewardError(
                    "; ".join(f"{name}: {message}" for name, message in sorted(errors.items()))
                )
        except BaseException:
            self.close()
            raise
        self._ready = True
        atexit.register(self.close)
        logger.info("Python reward worker started (%s)", self.isolation)
        return self

    def _escaped(self, proc) -> list[int]:
        """Live processes the rewards started, wherever they moved: each one seen in the worker
        tree, and on Seatbelt every member of the sandbox."""
        if os.name == "nt" or proc is None:
            return []
        try:
            import psutil
        except ImportError:
            return []
        for pid in _worker_pids(proc.pid):
            if pid not in self._seen:
                try:
                    self._seen[pid] = psutil.Process(pid).create_time()
                except Exception:  # noqa: BLE001 - already gone
                    continue
        live = []
        for pid, created in list(self._seen.items()):
            try:
                p = psutil.Process(pid)
                same = p.create_time() == created and p.status() != psutil.STATUS_ZOMBIE
            except Exception:  # noqa: BLE001
                same = False
            if same:
                live.append(pid)
            else:
                self._seen.pop(pid, None)
        prepared = self._prepared
        if prepared is not None and prepared.backend in _worker_io.SEATBELT_BACKENDS:
            managed = prepared.backend == "sandbox-exec" and self._workdir
            refused = os.path.join(self._workdir, "alive") if managed else None
            for pid in _seatbelt_members(self._workdir, refused):
                try:
                    if psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                        live.append(pid)
                except Exception:  # noqa: BLE001
                    continue
        return list(dict.fromkeys(live))

    def _kill_all(
        self,
        proc,
        job = None,
    ) -> None:
        self._kill_descendants(proc)
        _kill_tree(proc)
        _kill_group(proc, job)
        self._kill_escaped(proc)

    def _kill_descendants(self, proc) -> None:
        """Linux: everything below the worker, which is their subreaper only while it lives. It
        is stopped first, so it starts nothing new."""
        if _libc is None or os.name == "nt" or proc is None or proc.poll() is not None:
            return
        try:
            os.kill(proc.pid, signal.SIGSTOP)
        except OSError:
            return
        for _ in range(50):
            pids = [pid for pid in self._escaped(proc) if pid != proc.pid]
            if not pids:
                return
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.02)

    def _kill_escaped(self, proc) -> None:
        """Every process the rewards started that left the worker's group and tree."""
        if os.name == "nt" or proc is None:
            return
        if self._workdir:
            # Seatbelt matches by path: a reward that removed its folder must still be found.
            os.makedirs(self._workdir, mode = 0o700, exist_ok = True)
        # Repeated: an escaped process can fork again while the first ones die.
        for _ in range(50):
            pids = self._escaped(proc)
            if not pids:
                return
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.02)
        logger.warning("Python rewards: processes a reward started were still running at close.")

    def _check_quota(self, memory_only: bool = False) -> bool:
        """Stops the worker once its folder, or its process tree's memory, is over the quota;
        True if it is."""
        workdir, proc = self._workdir, self._proc
        if self._over_quota or not workdir:
            return self._over_quota
        pid = proc.pid if proc is not None else None
        extra = self._escaped(proc)
        scratch = () if memory_only else _scratch_dirs(self._prepared, pid, extra)
        if not memory_only and _workdir_over_quota(workdir, pid, extra, scratch):
            self._over_quota = "disk"
        elif pid is not None and _reward_as_bytes and _tree_rss(pid, extra) > _reward_as_bytes:
            self._over_quota = "memory"
        if self._over_quota:
            logger.warning(
                "Python rewards: the reward worker went over its %s quota.", self._over_quota
            )
            if proc is not None:
                job, self._job = self._job, None
                self._kill_all(proc, job)
        return bool(self._over_quota)

    def _check_idle_cpu(self, last):
        """Stops the worker when it burned CPU over a heartbeat with no batch in it; returns the
        reading for the next call."""
        proc = self._proc
        if not self._ready or proc is None or self._lock.locked():
            return None
        now = (self._batches, _tree_cpu(proc.pid, self._escaped(proc)))
        if last is not None and last[0] == now[0] and now[1] - last[1] > IDLE_CPU_SECONDS:
            self._over_quota = "cpu"
            logger.warning("Python rewards: the reward worker kept using CPU between batches.")
            job, self._job = self._job, None
            self._kill_all(proc, job)
            return None
        return now

    def _quota_error(self) -> PythonRewardError:
        if self._over_quota == "cpu":
            return PythonRewardError(
                "A Python reward kept using CPU after it returned its scores (a thread or process "
                "it started), so the reward worker was stopped."
            )
        if self._over_quota == "memory":
            return PythonRewardError(
                f"The Python rewards used more than {(_reward_as_bytes or 0) // (1024 * 1024)} MB "
                "of memory across their processes, so the reward worker was stopped."
            )
        return PythonRewardError(
            f"The Python rewards wrote more than {REWARD_WORKDIR_BYTES // (1024 * 1024)} MB "
            f"(or {REWARD_WORKDIR_ENTRIES} files) to disk, so the reward worker was stopped."
        )

    def _wait_for(self, filename: str, timeout: float) -> dict:
        path = os.path.join(self._workdir, filename)
        deadline = time.monotonic() + timeout
        next_check = time.monotonic() + _MEMORY_CHECK_SECONDS
        next_disk = time.monotonic() + _QUOTA_CHECK_SECONDS
        while not os.path.exists(path):
            now = time.monotonic()
            if now >= next_check:
                next_check = now + _MEMORY_CHECK_SECONDS
                disk = now >= next_disk
                if disk:
                    next_disk = now + _QUOTA_CHECK_SECONDS
                if self._check_quota(memory_only = not disk):
                    raise self._quota_error()
            if self._proc.poll() is not None:
                if self._over_quota:
                    raise self._quota_error()
                raise PythonRewardError(
                    f"The reward worker exited (code {self._proc.returncode}). {self.log_tail()}".strip()
                )
            if time.monotonic() > deadline:
                raise PythonRewardError(f"The reward worker did not answer within {timeout:.0f} s.")
            time.sleep(_POLL_SECONDS)
        # The reward can write this file itself: bound the read and keep a bad one its own error.
        try:
            return _worker_io.take(path, limit = _REPLY_LIMIT_BYTES)
        except (OSError, ValueError, RecursionError) as exc:
            try:
                os.remove(path)
            except OSError:
                pass
            raise PythonRewardError(
                f"The reward worker wrote an unreadable {filename}: {exc}"
            ) from None

    def log_tail(self, limit: int = 2000) -> str:
        try:
            text = _worker_io.read_text(os.path.join(self._workdir, "worker.log"), tail = limit * 4)
        except (OSError, TypeError):
            return ""
        return text[-limit:].strip()

    def score(
        self, names: list[str], prompts: Any, completions: Any, kwargs: dict[str, Any]
    ) -> dict[str, list[Optional[float]]]:
        scores, errors = self.score_each(names, prompts, completions, kwargs)
        if errors:
            raise PythonRewardError(
                "; ".join(f"{name}: {message}" for name, message in sorted(errors.items()))
            )
        return scores

    def score_each(
        self, names: list[str], prompts: Any, completions: Any, kwargs: dict[str, Any]
    ) -> tuple[dict[str, list[Optional[float]]], dict[str, str]]:
        """Scores of the rewards that ran, and each failing reward's own error."""
        request = {
            "rewards": names,
            "prompts": _jsonable(prompts),
            "completions": _jsonable(completions),
            "kwargs": {
                k: _jsonable(v)
                for k, v in _final_answers(kwargs).items()
                if k not in _TRAINER_KWARGS
            },
        }
        with self._lock:
            if self._over_quota:
                raise self._quota_error()
            if self._proc is None or self._proc.poll() is not None:
                raise PythonRewardError("The reward worker is not running.")
            seq = self._seq
            self._batches += 1
            self._seq += 1
            path = os.path.join(self._workdir, f"req-{seq}.json")
            _worker_io.put(path, request)
            try:
                result = self._wait_for(f"res-{seq}.json", self.batch_timeout)
            except PythonRewardError:
                self._kill_all(self._proc)
                raise
        n = len(request["completions"]) if isinstance(request["completions"], list) else 0
        return _checked_result(result, names, n)

    def close(self) -> None:
        self._closed.set()
        # The hook holds this worker (and its reward code) until exit; Try it starts many.
        atexit.unregister(self.close)
        proc, self._proc = self._proc, None
        job, self._job = self._job, None
        if proc is not None and self._workdir:
            if _libc is not None or (os.name == "nt" and job is None):
                # A reward's children are only reachable through the worker while it lives.
                self._kill_descendants(proc)
                _kill_tree(proc)
            else:
                try:
                    _worker_io.put(os.path.join(self._workdir, "stop"), {})
                    proc.wait(timeout = 5)
                except Exception:  # noqa: BLE001
                    _kill_tree(proc)
            _kill_group(proc, job)
            self._kill_escaped(proc)
        elif job is not None:
            job.close()
        if self._prepared is not None:
            self._prepared.cleanup()
            self._prepared = None
        if self._workdir:
            shutil.rmtree(self._workdir, ignore_errors = True)
            self._workdir = None


def _as_turns(values: Any, role: str) -> Any:
    # TRL hands rewards plain strings for rendered prompts; notebooks read completion[0]["content"].
    if not isinstance(values, list):
        return values
    return [[{"role": role, "content": v}] if isinstance(v, str) else v for v in values]


def _without_padding(turns: Any) -> Any:
    # Arrow's None for fields only other rows' messages have; Try it never sees them.
    if not isinstance(turns, list):
        return turns
    from utils.datasets.chat_templates import _drop_none_values

    # Tool-call arguments stay as given: a null there can be the answer (nullable).
    return [
        {**_drop_none_values(m, verbatim = ("arguments",)), "content": m.get("content")}
        if isinstance(m, dict)
        else m
        for m in turns
    ]


def reward_call_inputs(prompts: Any, completions: Any, kwargs: dict[str, Any]) -> tuple:
    """(prompts, completions, kwargs) the worker gets for one TRL reward call; Try it sends its
    row through here too."""
    kwargs = dict(kwargs)
    turns = kwargs.pop(PROMPT_TURNS_COLUMN, None)
    tools = kwargs.pop(TOOLS_COLUMN, None)
    if isinstance(tools, list) and "tools" not in kwargs:
        kwargs["tools"] = [json.loads(t) if isinstance(t, str) else t for t in tools]
    prefills = kwargs.pop(PREFILL_COLUMN, None)
    if isinstance(turns, list) and isinstance(prompts, list) and len(turns) == len(prompts):
        prompts = [json.loads(t) if isinstance(t, str) else t for t in turns]
    if isinstance(prompts, list):
        prompts = [_without_padding(p) for p in prompts]
    if isinstance(prefills, list) and isinstance(completions, list):
        completions = [_with_prefill(p, c) for p, c in zip(prefills, completions)] + completions[
            len(prefills) :
        ]
    return _as_turns(prompts, "user"), _as_turns(completions, "assistant"), kwargs


def _with_prefill(prefill, completion):
    # A string in training, one assistant turn in Try it.
    if not isinstance(prefill, str) or not prefill:
        return completion
    if isinstance(completion, str):
        return prefill + completion
    if (
        isinstance(completion, list)
        and len(completion) == 1
        and isinstance(completion[0], dict)
        and isinstance(completion[0].get("content"), str)
    ):
        return [{**completion[0], "content": prefill + completion[0]["content"]}]
    return completion


def make_python_reward_funcs(
    specs: list[dict], worker: RewardWorker
) -> list[Callable[..., list[Optional[float]]]]:
    def make(name: str):
        def reward(
            prompts = None,
            completions = None,
            **kwargs,
        ):
            return worker.score([name], *reward_call_inputs(prompts, completions, kwargs))[name]

        reward.__name__ = name.replace("-", "_")
        return reward

    return [make(s["name"]) for s in specs]


_preview_lock = threading.Lock()
# Warm Try it workers by key: at most one idle per account, and none is closed while it scores.
_previews: dict[str, dict[str, Any]] = {}
PREVIEW_IDLE_SECONDS = 120.0
# Workers one account may have scoring older code while a new edit asks for another.
PREVIEWS_IN_FLIGHT = 2
_preview_seq = itertools.count()


def _drop_preview(key: str, entry: dict[str, Any]) -> None:
    with _preview_lock:
        if _previews.get(key) is not entry or entry["busy"]:
            return
        del _previews[key]
    if entry["worker"] is not None:
        entry["worker"].close()


def _close_preview() -> None:
    with _preview_lock:
        entries = list(_previews.values())
        _previews.clear()
    for entry in entries:
        if entry["timer"] is not None:
            entry["timer"].cancel()
        if entry["worker"] is not None:
            entry["worker"].close()


def _start_preview_worker(specs: list[dict], mode: str) -> RewardWorker:
    from core.inference.os_sandbox import SandboxUnavailableError
    try:
        return RewardWorker(specs, mode = mode, batch_timeout = 30.0, strict = False).start()
    except SandboxUnavailableError as exc:
        raise PythonRewardError(sandbox_refusal(str(exc), exc.remediation)) from exc


def preview_python_scores(
    specs: list[dict],
    prompts: list,
    completions: list,
    kwargs: dict[str, list],
    owner: Optional[str] = None,
    mode: str = "required",
) -> tuple[dict[str, Optional[float]], dict[str, Any], dict[str, str]]:
    """Score one reply for the Try it box, from the reward inputs training would pass
    (rl.grpo_reward_inputs). The worker is kept warm for a couple of minutes,
    since the box re-scores on every edit. ``mode`` is the os_sandbox mode, as in training:
    ``required`` refuses a host without OS isolation, ``auto`` is the opt-in to software safeguards.
    Returns the scores, the worker's isolation and each failing reward's error."""
    # Keyed by account: a warm worker keeps the reward's module state, which must not carry one
    # account's rows into another account's scores.
    key = json.dumps(
        [owner, mode, [[s["name"], s["entry"], s["code"]] for s in specs]], sort_keys = True
    )
    stale = []
    with _preview_lock:
        entry = _previews.get(key)
        if entry is None:
            if sum(o["owner"] == owner and o["busy"] > 0 for o in _previews.values()) >= (
                PREVIEWS_IN_FLIGHT
            ):
                raise PythonRewardError(
                    "An earlier Try it is still scoring; try again when it finishes."
                )
            for other_key, other in list(_previews.items()):
                if other["owner"] == owner and not other["busy"]:
                    del _previews[other_key]
                    stale.append(other)
            entry = {
                "owner": owner,
                "worker": None,
                "timer": None,
                "busy": 0,
                "seq": next(_preview_seq),
            }
            entry["start"] = threading.Lock()
            _previews[key] = entry
        if entry["timer"] is not None:
            entry["timer"].cancel()
            entry["timer"] = None
        entry["busy"] += 1
    for other in stale:
        if other["timer"] is not None:
            other["timer"].cancel()
        if other["worker"] is not None:
            other["worker"].close()
    call = reward_call_inputs(prompts, completions, kwargs)
    failed = True
    try:
        with entry["start"]:
            if entry["worker"] is None:
                entry["worker"] = _start_preview_worker(specs, mode)
        worker = entry["worker"]
        scores, errors = worker.score_each([s["name"] for s in specs], *call)
        failed = False
    finally:
        with _preview_lock:
            entry["busy"] -= 1
            superseded = any(
                o["owner"] == owner and o["seq"] > entry["seq"] for o in _previews.values()
            )
            if (failed or (superseded and not entry["busy"])) and _previews.get(key) is entry:
                del _previews[key]
            idle = not entry["busy"]
            mapped = _previews.get(key) is entry
            if idle and mapped:
                timer = threading.Timer(PREVIEW_IDLE_SECONDS, _drop_preview, (key, entry))
                timer.daemon = True
                entry["timer"] = timer
                timer.start()
        if idle and not mapped and entry["worker"] is not None:
            entry["worker"].close()
    return (
        {name: values[0] if values else None for name, values in scores.items()},
        worker.isolation,
        errors,
    )
