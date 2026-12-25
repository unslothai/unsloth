# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio tool launch contract and platform OS-isolation backends."""

from __future__ import annotations
import errno
import functools
import hashlib
import ntpath
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import threading
import time
from dataclasses import dataclass, field
from dataclasses import replace
from pathlib import Path
from typing import Any, BinaryIO, Callable, Literal
from loggers import get_logger

logger = get_logger(__name__)

# "software" is Sandbox Low: software safeguards without the OS sandbox, never Full access.
ToolExecutionMode = Literal["auto", "required", "full", "software"]
TOOL_EXECUTION_MODES = ("auto", "required", "full", "software")
PUBLIC_TOOL_EXECUTION_MODES = ("auto", "required")

PROFILE_VERSION = "unsloth-sandbox-v1"

SESSION_PACKAGES_RELPATH = ".unsloth-packages"


def _pip_prefix_dirs() -> "tuple[tuple[str, ...], str]":
    if sys.version_info >= (3, 10):
        scheme = sysconfig.get_preferred_scheme("prefix")
        # pip's own remap: the framework scheme's purelib is absolute, never under a --prefix.
        if scheme == "osx_framework_library":
            scheme = "posix_prefix"
    else:
        scheme = "nt" if os.name == "nt" else "posix_prefix"
    # A bare separator base turns nt's "{base}/Lib" into a UNC path that relpath rejects.
    base = os.path.join(os.path.abspath(os.sep), "prefix")
    paths = sysconfig.get_paths(scheme, vars = {"base": base, "platbase": base})
    # Only these: nt's stdlib/include sit on the install drive, where relpath raises.
    purelib, platlib, scripts = (
        os.path.relpath(paths[key], base) for key in ("purelib", "platlib", "scripts")
    )
    return tuple(dict.fromkeys((purelib, platlib))), scripts


_PIP_PREFIX_LIB_DIRS, _PIP_PREFIX_SCRIPTS_DIR = _pip_prefix_dirs()


def session_package_paths(packages: str) -> list[str]:
    # The bare folder keeps packages from chats that installed with pip --target importable.
    return [*(os.path.join(packages, path) for path in _PIP_PREFIX_LIB_DIRS), packages]


def session_script_dirs(packages: str) -> list[str]:
    # Debian's posix_local scheme puts scripts in local/bin; the bare folder serves pip --target chats.
    legacy = "Scripts" if os.name == "nt" else "bin"
    return list(
        dict.fromkeys(os.path.join(packages, path) for path in (_PIP_PREFIX_SCRIPTS_DIR, legacy))
    )


def studio_pip_prefix(packages: str) -> dict:
    return {
        "_UNSLOTH_PIP_PREFIX": packages,
        "_UNSLOTH_PIP_PREFIX_FOR": sys.prefix,
        "_UNSLOTH_PIP_PREFIX_PY": "%d.%d" % sys.version_info[:2],
    }


def with_session_packages(env: dict, workdir: str) -> dict:
    """Session packages for an unisolated launch, their binaries never shadowing PATH."""
    packages = os.path.join(workdir, SESSION_PACKAGES_RELPATH)
    # sitecustomize sets PIP_PREFIX only in Studio's own interpreter: a project venv's pip keeps installing there.
    updated = {**env, **studio_pip_prefix(packages)}
    if os.path.isdir(packages):
        # Block a planted usercustomize.py; a fresh chat keeps pip --user usable.
        updated["PYTHONNOUSERSITE"] = "1"
    for key, value in (
        ("PYTHONPATH", os.pathsep.join(session_package_paths(packages))),
        ("PATH", os.pathsep.join(session_script_dirs(packages))),
    ):
        updated[key] = os.pathsep.join(part for part in (updated.get(key, ""), value) if part)
    return updated


_SOFTWARE_SAFEGUARDS = (
    "process_guard",
    "command_and_code_analysis",
    "sanitized_environment",
    "resource_limits",
    "descriptor_closure",
    "workdir_policy",
    "streaming",
    "timeout",
    "cancellation",
    "reaping",
    "cleanup",
)
_OS_ISOLATION_SAFEGUARDS = _SOFTWARE_SAFEGUARDS + ("filesystem_isolation", "process_isolation")
_FULL_SAFEGUARDS = ("timeout", "cancellation", "reaping", "cleanup")


class SandboxUnavailableError(RuntimeError):
    """OS isolation is unavailable or the requested launch was refused."""

    def __init__(
        self,
        message: str = "",
        *,
        remediation: str = "",
    ) -> None:
        super().__init__(message)
        self.remediation = remediation


class WorkdirUnsafeError(SandboxUnavailableError):
    """Distinguished by type: a transient probe failure must not re-open the channel the scan found."""


class SandboxBuildError(SandboxUnavailableError):
    """Refused, never fallen back: the errno is reachable from inside the jail."""


@dataclass(frozen = True)
class SandboxCapability:
    """``available`` is never inferred from the binary existing: user namespaces may still be denied."""

    backend: str
    available: bool
    reason: str
    environment: str = "unknown"
    protection_state: str = "unavailable"
    profile_id: str = "none"
    limitations: tuple[str, ...] = ()
    probe_generation: str = ""
    environment_fingerprint: str = ""
    remediation: str = ""


@dataclass(frozen = True)
class ToolExecutionRecord:
    """Record the requested policy and the isolation and safeguards actually applied."""

    requested_mode: ToolExecutionMode
    effective_mode: str
    environment: str
    backend: str
    profile_id: str
    probe_generation: str
    os_isolation: bool
    retained_safeguards: tuple[str, ...]
    limitations: tuple[str, ...] = ()
    network_policy: str = "unrestricted"
    backend_tier: str = "unknown"
    runtime_revision: str = ""
    runtime_artifact_digest: str = ""
    schema_version: str = ""
    policy_hash: str = ""
    execution_status: str = "planned"
    completion_status: str = "pending"
    cleanup_status: str = "pending"

    def as_dict(self) -> dict[str, object]:
        return {
            "requested_mode": self.requested_mode,
            "effective_mode": self.effective_mode,
            "environment": self.environment,
            "backend": self.backend,
            "profile_id": self.profile_id,
            "probe_generation": self.probe_generation,
            "os_isolation": self.os_isolation,
            "retained_safeguards": list(self.retained_safeguards),
            "limitations": list(self.limitations),
            "network_policy": self.network_policy,
            "backend_tier": self.backend_tier,
            "runtime_revision": self.runtime_revision,
            "runtime_artifact_digest": self.runtime_artifact_digest,
            "schema_version": self.schema_version,
            "policy_hash": self.policy_hash,
            "execution_status": self.execution_status,
            "completion_status": self.completion_status,
            "cleanup_status": self.cleanup_status,
        }


@dataclass(frozen = True)
class ToolLaunchPlan:
    argv: tuple[str, ...]
    workdir: str
    env: dict[str, str]
    preexec_fn: Callable[[], None] | None = None
    requested_mode: ToolExecutionMode = "auto"
    timeout_seconds: int | None = None
    close_fds: bool = True
    terminate_descendants: bool = True
    # Set by the trusted tool owner, never inferred from model args.
    execution_kind: Literal["python", "terminal"] | None = None
    cancel_event: Any = None
    # Network only through a per-call proxy that refuses metadata and local addresses; unhonoured if unsupported.
    egress_proxy: bool = False
    # Host paths the user approved for this launch only, vetted by tools.py; a backend never infers them.
    approved_read_paths: tuple[str, ...] = ()
    approved_write_paths: tuple[str, ...] = ()
    # Scratch outside a chosen project folder, owned by tools.py: a backend never deletes it.
    private_temp_dir: str | None = None


@dataclass
class PreparedSandboxLaunch:
    argv: tuple[str, ...]
    workdir: str
    env: dict[str, str]
    preexec_fn: Callable[[], None] | None
    backend: str
    execution_record: ToolExecutionRecord | None = None
    pass_fds: tuple[int, ...] = ()
    owned_files: list[BinaryIO] = field(default_factory = list)
    cleanup_paths: list[str] = field(default_factory = list)
    timeout_seconds: int | None = None
    close_fds: bool = True
    terminate_descendants: bool = True
    cleanup_callbacks: list[Callable[[], None]] = field(default_factory = list)
    cleanup_diagnostics: list[str] = field(default_factory = list)
    spawn_callback: Callable | None = None
    launch_limitations: tuple[str, ...] = ()
    # The proxy URL when the launch honoured ToolLaunchPlan.egress_proxy.
    egress_proxy: str | None = None

    def cleanup(self) -> None:
        while self.cleanup_callbacks:
            callback = self.cleanup_callbacks.pop()
            try:
                callback()
            except Exception as exc:  # noqa: BLE001 - cleanup continues in LIFO order
                diagnostic = f"{type(exc).__name__}: {exc}"
                self.cleanup_diagnostics.append(diagnostic)
                logger.warning("Sandbox cleanup failed: %s", diagnostic, exc_info = True)
        while self.owned_files:
            try:
                self.owned_files.pop().close()
            except Exception as exc:  # noqa: BLE001 - cleanup must continue
                diagnostic = f"{type(exc).__name__}: {exc}"
                self.cleanup_diagnostics.append(diagnostic)
                logger.warning("Could not close sandbox-owned file: %s", diagnostic, exc_info = True)
        while self.cleanup_paths:
            path = self.cleanup_paths.pop()
            try:
                shutil.rmtree(path)
            except OSError:
                self.cleanup_diagnostics.append(f"could not remove private sandbox path: {path}")
                logger.warning("Could not remove private sandbox path %s", path, exc_info = True)


def spawn_prepared_launch(prepared: PreparedSandboxLaunch, **popen_kwargs: Any) -> object:
    if prepared.spawn_callback is not None:
        return prepared.spawn_callback(prepared, popen_kwargs)
    argv = prepared.argv
    if sys.platform == "win32":
        from . import mxc_policy
        argv = mxc_policy.host_spawn_args(argv)
    proc = subprocess.Popen(argv, **popen_kwargs)
    if prepared.execution_record is not None:
        prepared.execution_record = replace(prepared.execution_record, execution_status = "started")
    return proc


# `auto` launches on this, `required` refuses; one name so both readers agree.
WORKDIR_SCAN_INCOMPLETE = "workdir_scan_incomplete"
WORKDIR_SCAN_ENTRIES = 50_000
WORKDIR_SCAN_SECONDS = 5.0
CACHE_SCAN_ENTRIES = 50_000
CACHE_SCAN_SECONDS = 3.0
_SCAN_JOIN_GRACE_SECONDS = 0.5
_overran_workdirs: set[str] = set()
_overrun_recheck_after: dict[str, float] = {}
OVERRUN_RECHECK_SECONDS = 60.0

TOOL_TEMP_DIRNAME = "unsloth-tmp"
TOOL_TEMP_MODE = 0o700


class _ScanBudgetExceeded(Exception):
    """The walk ran out of budget: not a hazard, so it must not refuse an `auto` launch."""


def _extended_path(path: str) -> str:
    """The \\\\?\\ spelling of a Windows path, which reaches a file named nul, con or com1 instead of the device."""
    if path.startswith(("\\\\?\\", "\\\\.\\")):
        return path
    # Callers pass an absolute workdir. normpath is string-only; abspath would hand back \\.\nul for C:\work\nul.
    absolute = ntpath.normpath(path)
    if absolute.startswith("\\\\"):
        return "\\\\?\\UNC\\" + absolute[2:]
    return "\\\\?\\" + absolute


# The real filesystem API, not sys.platform: tests stand in a Windows platform over a POSIX tmp_path.
_NT_PATHS = os.name == "nt"


def _entry_path(path: str) -> str:
    return _extended_path(path) if _NT_PATHS else path


def directory_signature(path: str) -> tuple:
    """Identity plus mtime for one directory, the unit a cached verdict is re-checked in."""
    try:
        info = os.stat(_entry_path(path))
    except OSError:
        return (path, None)
    return (path, info.st_dev, info.st_ino, info.st_mtime_ns)


def directory_witness_matches(witness: "list[tuple]") -> bool:
    """Whether every directory a finished scan visited is still as it left it."""
    return all(directory_signature(entry[0]) == entry for entry in witness)


def _host_channel_hazard(
    root: str,
    max_entries: int,
    seconds: float,
    witness: "list[tuple] | None" = None,
) -> str | None:
    """Return a host-access hazard under *root*, or None."""
    # One namespace for listing and stat, so a directory named nul is walked as the one stat judged.
    top = _entry_path(root)
    hazard = _walk_for_host_channels(top, max_entries, seconds, witness)
    return hazard if hazard is None or top == root else hazard.replace(top, root)


def _walk_for_host_channels(
    root: str, max_entries: int, seconds: float, witness: "list[tuple] | None"
) -> str | None:
    deadline = time.monotonic() + seconds
    entries = 0
    # Only an unaccounted hard link leads outside; cp -al, git clone --local and pip make nlink > 1.
    links: dict[tuple[int, int], list] = {}
    unreadable: list[str] = []
    # POSIX: parent-listed stat stands in for path/.. if unswapped; if missing, ismount runs.
    listed: dict[str, os.stat_result] = {}
    if not _NT_PATHS:
        try:
            listed[root] = os.stat(root)
        except OSError:
            pass

    for base, dirs, names in os.walk(
        root, followlinks = False, onerror = lambda exc: unreadable.append(exc.filename or root)
    ):
        parent = listed.pop(base, None)
        signature = directory_signature(base) if witness is not None or parent is not None else None
        if parent is not None and signature[1:3] != (parent.st_dev, parent.st_ino):
            # Swapped since its parent listed it.
            parent = None
        if witness is not None:
            witness.append(signature)
        if unreadable:
            return f"{unreadable[0]} cannot be fully inspected"
        for name in (*dirs, *names):
            entries += 1
            if entries > max_entries or time.monotonic() > deadline:
                raise _ScanBudgetExceeded(
                    f"could not be fully checked for host channels "
                    f"(over {max_entries} entries or {seconds:.0f}s)"
                )
            path = os.path.join(base, name)
            try:
                info = os.lstat(path)
            except OSError:
                return f"changed during its safety scan: {path}"
            # Windows only: MXC grants the workdir by path, so a junction or symlink inside it widens the grant.
            if getattr(info, "st_file_attributes", 0) & 0x400:
                return f"contains a reparse point: {path}"
            if stat.S_ISLNK(info.st_mode):
                continue
            if stat.S_ISDIR(info.st_mode):
                # Misses a same-filesystem bind mount; Linux also asks the mount table. A Windows mounted folder is a
                # reparse point, refused above, and ntpath.ismount calls a directory named nul the \\.\nul device root.
                if not _NT_PATHS:
                    # path/.. is this parent: same device and another inode is exactly where ismount says no.
                    if (
                        parent is None
                        or info.st_dev != parent.st_dev
                        or info.st_ino == parent.st_ino
                    ):
                        if os.path.ismount(path):
                            return f"contains a nested host mount: {path}"
                    listed[path] = info
                continue
            if not stat.S_ISREG(info.st_mode):
                return f"contains a device or IPC node: {path}"
            if info.st_nlink > 1:
                found = links.setdefault((info.st_dev, info.st_ino), [0, info.st_nlink, path])
                found[0] += 1
    if unreadable:
        return f"{unreadable[0]} cannot be fully inspected"
    for found, total, path in links.values():
        if found < total:
            return f"{_HARD_LINKED}{path}"
    return None


_HARD_LINKED = "contains a file hard-linked from outside it: "


def _broke_staged_links() -> bool:
    # An older backend on the same home can stage an "Open in default app" link after this one started.
    try:
        from utils.paths.path_utils import prune_open_staging
        prune_open_staging()
        return True
    except Exception:  # noqa: BLE001
        return False


_scan_lock = threading.Lock()
# root -> (worker, answer, budget, deadline) of the walk in flight, so a concurrent launch shares it.
_scan_pending: "dict[str, tuple[threading.Thread, list, list, float]]" = {}


def _hazard_within_wall_clock(
    root: str,
    max_entries: int,
    seconds: float,
    prepare: "Callable[[float], None] | None" = None,
) -> str | None:
    """Scan on a worker so the budget is wall-clock: scandir/lstat on a stalled mount cannot be interrupted."""
    with _scan_lock:
        pending = _scan_pending.get(root)
        if pending is not None and not pending[0].is_alive():
            del _scan_pending[root]
            pending = None
        if pending is None:
            answer: list[str | None] = []
            budget: list[str] = []
            deadline = time.monotonic() + seconds

            def inspect() -> None:
                try:
                    if prepare is not None:
                        prepare(deadline)
                    answer.append(
                        _host_channel_hazard(
                            root, max_entries, max(0.1, deadline - time.monotonic())
                        )
                    )
                except _ScanBudgetExceeded as exc:
                    budget.append(str(exc))
                except Exception as exc:  # noqa: BLE001 - reported, never raised at the caller
                    budget.append(f"could not be checked for host channels: {exc}")

            worker = threading.Thread(target = inspect, name = "unsloth-workdir-scan", daemon = True)
            # Register under the lock, or a concurrent caller starts a second walk.
            pending = (worker, answer, budget, deadline)
            _scan_pending[root] = pending
            worker.start()
    worker, answer, budget, deadline = pending

    # Waits only out the walk's own budget: a walk a previous launch gave up on is past it already.
    worker.join(max(0.0, deadline + _SCAN_JOIN_GRACE_SECONDS - time.monotonic()))
    with _scan_lock:
        # By identity: another caller may already have replaced the entry.
        if not worker.is_alive() and _scan_pending.get(root) is pending:
            del _scan_pending[root]
    if budget:
        raise _ScanBudgetExceeded(budget[0])
    if not answer:
        raise _ScanBudgetExceeded(
            f"did not finish its host-channel check within {seconds:.0f}s (a wedged mount?)"
        )
    return answer[0]


def _looks_like_our_scratch_dir(path: str) -> bool:
    """Whether this directory was created the way tools.py creates one."""
    try:
        info = os.stat(path)
    except OSError:
        return False
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        return False
    if sys.platform == "win32":
        return True
    return stat.S_IMODE(info.st_mode) == TOOL_TEMP_MODE


def _ipc_endpoint_is_dead(path: str) -> bool:
    """Whether nothing is listening on this socket; False for anything the probe cannot settle."""
    verdict = _unix_socket_is_refused(path)
    if verdict is None:
        # sun_path is 108 bytes: reach long paths through a temporary symlink alias.
        import tempfile
        alias_dir = None
        try:
            alias_dir = tempfile.mkdtemp(prefix = "unsloth-ipc-")
            alias = os.path.join(alias_dir, "d")
            os.symlink(os.path.dirname(path), alias)
            verdict = _unix_socket_is_refused(os.path.join(alias, os.path.basename(path)))
        except OSError:
            verdict = None
        finally:
            if alias_dir is not None:
                shutil.rmtree(alias_dir, ignore_errors = True)
    return bool(verdict)


def _unix_socket_is_refused(path: str) -> bool | None:
    """True if nothing is listening, False if something is, None if undecided."""
    import socket

    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.2)
        probe.connect(path)
    except OSError as exc:
        if exc.errno == errno.ECONNREFUSED:
            return True
        # errno None is CPython's own path-too-long check, not a live endpoint.
        if exc.errno is None or exc.errno in (errno.ENAMETOOLONG, errno.ENOENT):
            return None
        return False
    finally:
        probe.close()
    return False


def clear_stale_tool_ipc(workdir: str, deadline: "float | None" = None) -> tuple[str, ...]:
    """Remove dead sockets from Studio's own 0700 scratch dir; FIFOs are never swept (idle is their normal state)."""
    scratch = os.path.join(workdir, TOOL_TEMP_DIRNAME)
    removed: list[str] = []
    try:
        if not os.path.isdir(scratch) or os.path.islink(scratch):
            return ()
        if not _looks_like_our_scratch_dir(scratch):
            return ()
        # By directory fd: the jail can swap a directory for a link mid-sweep. Windows has no fwalk.
        if hasattr(os, "fwalk"):
            walk = os.fwalk(scratch, follow_symlinks = False)
        else:
            walk = ((*step, None) for step in os.walk(scratch, followlinks = False))
        for base, dirs, names, dirfd in walk:
            dirs[:] = [name for name in dirs if not os.path.ismount(os.path.join(base, name))]
            for name in names:
                if deadline is not None and time.monotonic() > deadline:
                    logger.info("Stopped sweeping the tool scratch directory at its deadline")
                    return tuple(removed)
                path = os.path.join(base, name)
                try:
                    entry = os.lstat(path) if dirfd is None else os.lstat(name, dir_fd = dirfd)
                except OSError:
                    continue
                mode = entry.st_mode
                if not stat.S_ISSOCK(mode):
                    continue
                if entry.st_nlink > 1:
                    # Another link exists: removing this name would hide the walk's hard-link finding.
                    continue
                if not _ipc_endpoint_is_dead(path):
                    logger.info(
                        "Leaving a live IPC endpoint in the tool scratch directory: %s", path
                    )
                    continue
                try:
                    if dirfd is None:
                        os.unlink(path)
                    else:
                        # The probe went by path: unlink only the entry the walk saw.
                        again = os.lstat(name, dir_fd = dirfd)
                        if (again.st_dev, again.st_ino) != (entry.st_dev, entry.st_ino):
                            continue
                        os.unlink(name, dir_fd = dirfd)
                except OSError:
                    continue
                removed.append(path)
    except OSError:
        return tuple(removed)
    if removed:
        logger.info(
            "Removed %d stale IPC endpoint(s) left in the tool scratch directory: %s",
            len(removed),
            ", ".join(removed[:5]),
        )
    return tuple(removed)


def scan_workdir_for_host_channels(workdir: str) -> tuple[str, ...]:
    """Scan the writable workdir: a hazard fails the call, an overrun budget is recorded, not refused."""
    key = os.path.realpath(workdir)
    try:
        hazard = _hazard_within_wall_clock(
            workdir,
            WORKDIR_SCAN_ENTRIES,
            WORKDIR_SCAN_SECONDS,
            prepare = lambda deadline: clear_stale_tool_ipc(workdir, deadline),
        )
    except _ScanBudgetExceeded as exc:
        logger.warning("The session workdir %s: %s", workdir, exc)
        _overran_workdirs.add(key)
        return (WORKDIR_SCAN_INCOMPLETE,)
    _overran_workdirs.discard(key)
    if hazard is not None and hazard.startswith(_HARD_LINKED) and _broke_staged_links():
        # The hazard stands unless a full rescan proves it gone.
        try:
            hazard = _hazard_within_wall_clock(workdir, WORKDIR_SCAN_ENTRIES, WORKDIR_SCAN_SECONDS)
        except _ScanBudgetExceeded:
            pass
    if hazard is not None:
        raise WorkdirUnsafeError(f"the session workdir {hazard}")
    return ()


def workdir_scan_overran(workdir: str) -> bool:
    return bool(_overran_workdirs) and os.path.realpath(workdir) in _overran_workdirs


def recheck_overran_workdir(workdir: str) -> None:
    """For a folder launched without a scan: forget the overrun once it scans clean, at most once a minute."""
    if not workdir_scan_overran(workdir):
        return
    key = os.path.realpath(workdir)
    now = time.monotonic()
    if now < _overrun_recheck_after.get(key, 0.0):
        return
    _overrun_recheck_after[key] = now + OVERRUN_RECHECK_SECONDS
    try:
        hazard = _hazard_within_wall_clock(
            workdir,
            WORKDIR_SCAN_ENTRIES,
            WORKDIR_SCAN_SECONDS,
            prepare = lambda deadline: clear_stale_tool_ipc(workdir, deadline),
        )
    except _ScanBudgetExceeded:
        return
    if hazard is None:
        _overran_workdirs.discard(key)


def cache_share_hazard(path: str, witness: "list[tuple] | None" = None) -> str | None:
    """Return a reason not to share this writable cache component, or None."""
    try:
        return _host_channel_hazard(path, CACHE_SCAN_ENTRIES, CACHE_SCAN_SECONDS, witness)
    except _ScanBudgetExceeded as exc:
        return str(exc)


_LINUX_REQUIRED_BINARIES = ("bwrap",)
_FALLBACK_NOTE = "Python and Terminal still run, with software safeguards only and no OS isolation."


@functools.lru_cache(maxsize = 1)
def _linux_userns_blocked_by_apparmor() -> bool:
    """Whether Ubuntu's apparmor_restrict_unprivileged_userns denies bwrap's user namespace (cached)."""
    try:
        with open("/proc/sys/kernel/apparmor_restrict_unprivileged_userns", encoding = "utf-8") as f:
            if f.read().strip() != "1":
                return False
    except OSError:
        return False
    # The sysctl alone is not proof: a profile may permit bwrap.
    try:
        probe = subprocess.run(
            ["unshare", "--user", "--map-root-user", "true"],
            stdin = subprocess.DEVNULL,
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            timeout = 10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode != 0


def runtime_prefixes(workdir: str | None = None) -> tuple[str, ...]:
    prefixes = (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix)
    base = getattr(sys, "_base_executable", "") or sys.executable
    # uv venvs run through a cpython-3.13-* directory link that newer builds report as no prefix.
    linked = os.path.dirname(os.path.dirname(base))
    target = os.path.realpath(linked)
    if target not in map(os.path.realpath, prefixes):
        return prefixes
    # Files a tool can write stay out by their path in the workdir, which the link would hide.
    if workdir and Path(target).is_relative_to(os.path.realpath(workdir)):
        return prefixes
    return (*prefixes, linked)


@functools.lru_cache(maxsize = 1)
def editable_source_roots() -> tuple[str, ...]:
    """Editable code outside site-packages, from PEP 610 records shared by .pth and PEP 660 installs."""
    roots: list[str] = []
    try:
        from importlib import metadata
        import json
        from urllib.parse import unquote, urlparse
    except Exception:  # noqa: BLE001 - never fail a launch over this
        return ()
    try:
        distributions = list(metadata.distributions())
    except Exception:  # noqa: BLE001
        return ()
    for dist in distributions:
        try:
            raw = dist.read_text("direct_url.json")
            if not raw:
                continue
            record = json.loads(raw)
            if not record.get("dir_info", {}).get("editable"):
                continue
            parsed = urlparse(record.get("url", ""))
            if parsed.scheme != "file":
                continue
            path = os.path.abspath(unquote(parsed.path))
        except Exception:  # noqa: BLE001 - a malformed record is not a launch failure
            continue
        if path in ("/", "/usr") or not os.path.isdir(path):
            continue
        for importable in _importable_entries(path, _declared_names(dist)):
            if importable not in roots:
                roots.append(importable)
    return tuple(roots)


def model_library_roots() -> tuple[str, ...]:
    """Model and trusted tool folders, read silently; not the whole read-silent set (/etc)."""
    try:
        from . import tool_path_approval
        from utils.paths.storage_roots import well_known_model_dirs
        candidates = (
            *tool_path_approval._scan_folder_roots(),
            *well_known_model_dirs(),
        )
    except Exception:  # noqa: BLE001 - never fail a launch over the approval gate
        candidates = ()
    kept = list(_grantable_read_roots(candidates))
    kept.extend(root for root in trusted_tool_folder_roots() if root not in kept)
    return tuple(kept)


def trusted_tool_folder_roots() -> tuple[str, ...]:
    """Filtered as a model folder is; skills are read and run only."""
    folders: list[str] = []
    try:
        from utils.trusted_tool_folders_settings import trusted_tool_folders_for_caller
        folders.extend(trusted_tool_folders_for_caller())
    except Exception:  # noqa: BLE001 - never fail a launch over a stored setting
        pass
    try:
        from core.inference.skills import enabled_skill_folders
        folders.extend(enabled_skill_folders())
    except Exception:  # noqa: BLE001
        pass
    return grantable_trusted_roots(folders)


# A folder the owner saved: a whole project or tool checkout, rescanned at every launch.
_TRUSTED_FOLDER_SCAN_LIMIT = 100_000
_TRUSTED_FOLDER_SCAN_SECONDS = 10.0
# A folder one approved call names.
_APPROVED_FOLDER_SCAN_LIMIT = 5000


def grantable_trusted_roots(candidates) -> tuple[str, ...]:
    """Granted whole, so any sandboxed call could read a credential anywhere inside, not only at the top."""
    from storage.studio_db import is_denied_system_path

    # Saved as real paths: one that now resolves elsewhere was swapped for a link since.
    stable = tuple(
        path
        for path in candidates
        if path and os.path.realpath(path) == path and not is_denied_system_path(path)
    )
    state = studio_state_roots()
    return tuple(
        root
        for root in _grantable_read_roots(stable)
        if not overlaps_studio_state(root, state) and trusted_folder_problem(root) is None
    )


def overlaps_studio_state(path: str, state = None) -> bool:
    """Case-insensitive where the volume is: macOS realpath keeps the spelling it was given."""
    return any(
        _is_within(path, root) or _is_within(root, path)
        for root in (studio_state_roots() if state is None else state)
    )


class _TreeRefused(Exception):
    """The tree could not be checked whole; the message completes "it ..."."""


def _shown(path: str, folder: str) -> str:
    # A POSIX name need not be UTF-8, and this text ends up in a JSON response.
    relative = os.path.relpath(path, folder)
    return relative.encode("utf-8", "backslashreplace").decode("utf-8")


def _tree_rows(
    folder: str,
    limit: int,
    seconds: "float | None" = None,
) -> tuple:
    """(path, name, link target, nlink) of every entry; scandir, not walk."""
    rows = []
    pending = [folder]
    deadline = None if seconds is None else time.monotonic() + seconds
    while pending:
        if deadline is not None and time.monotonic() > deadline:
            raise _TreeRefused(f"takes more than {seconds:g} seconds to check")
        directory = pending.pop()
        try:
            entries = os.scandir(directory)
        except OSError:  # an execute-only directory still opens its files by name
            raise _TreeRefused(
                f"has a part that cannot be listed: {_shown(directory, folder)}"
            ) from None
        with entries:
            for entry in entries:
                if len(rows) >= limit:
                    raise _TreeRefused(f"holds more than {limit:,} files and folders")
                target = nlink = None
                try:
                    # is_symlink() misses a junction, and 3.11 has no DirEntry.is_junction.
                    linked = entry.is_symlink() or getattr(entry, "is_junction", lambda: False)()
                    is_dir = entry.is_dir(follow_symlinks = False)
                    if linked or (is_dir and os.name == "nt"):
                        target = os.path.realpath(entry.path)
                    if is_dir:
                        pending.append(entry.path)
                    elif not linked:
                        # Not entry.stat (st_nlink 0 on Windows); extended path, or a file named `nul` is the device.
                        info = os.lstat(_entry_path(entry.path))
                        # A socket, FIFO or device stays a host channel under a read-only bind.
                        if not stat.S_ISREG(info.st_mode):
                            raise _TreeRefused(
                                f"holds a socket, pipe or device: {_shown(entry.path, folder)}"
                            )
                        nlink = info.st_nlink
                except OSError:
                    raise _TreeRefused(
                        f"has a part that cannot be read: {_shown(entry.path, folder)}"
                    ) from None
                rows.append((entry.path, entry.name, target, nlink))
    return tuple(rows)


def _tree_fingerprint(folder: str) -> "tuple | None":
    """None past the cap for an approved call's folder, or if a part is unreadable."""
    try:
        return _tree_rows(folder, _APPROVED_FOLDER_SCAN_LIMIT)
    except _TreeRefused:
        return None


# folder -> (what the text checks read, rows they passed): those checks dominate every launch's rescan.
_clean_tree_rows: "dict[str, tuple[tuple, frozenset]]" = {}


def _credential_rows(
    folder: str,
    rows: tuple,
    limit: int = 1,
) -> "list[tuple[str, str]]":
    """Up to *limit* (path, what it is) that keep the tree from being granted whole."""
    from . import tools
    from .tool_path_approval import _CREDENTIAL_BASENAMES as approval_names
    from .tool_path_approval import (
        _credential_under_silent_root,
        _normalized_fs_text,
        _references_sensitive_path,
    )

    # Casefolded: a case-insensitive volume opens TOKEN as token.
    names = frozenset(name.casefold() for name in (*_CREDENTIAL_BASENAMES, *approval_names))
    context = (names, repr(tools._studio_auth_dir_markers()))
    cached = _clean_tree_rows.get(folder)
    clean = cached[1] if cached is not None and cached[0] == context else frozenset()
    found: "list[tuple[str, str]]" = []
    for row in rows:
        if row in clean:
            continue
        path, name, target, nlink = row
        if (
            name.casefold() in names
            # Separator-unified: the gate's patterns spell `.config/gh` with `/` inside.
            or _references_sensitive_path(path.replace("\\", "/"))
            # What the gate still asks for under a silent root, folded as the gate folds it.
            or _credential_under_silent_root(_normalized_fs_text(path))
        ):
            found.append((path, "named like a credential"))
        # A link or junction out of the folder reads its target unchecked.
        elif target is not None and not _is_within(target, folder):
            found.append((path, "a link out of the folder"))
        # A second name can alias a credential anywhere on the volume.
        elif nlink is not None and nlink > 1:
            found.append((path, "a hard-linked file"))
        if len(found) >= limit:
            return found
    if not found:
        if len(_clean_tree_rows) > 64:  # folders dropped from the setting
            _clean_tree_rows.clear()
        _clean_tree_rows[folder] = (context, frozenset(rows))
    return found


def _holds_a_nested_credential(folder: str) -> bool:
    """A tree too large to check, a hard-linked file or a link out of it counts as holding one."""
    rows = _tree_fingerprint(folder)
    return rows is None or bool(_credential_rows(folder, rows))


def trusted_folder_problem(folder: str, shown: int = 1) -> "str | None":
    """Why a saved folder may not be granted whole, completing "it ...", naming up to *shown* entries."""
    try:
        rows = _tree_rows(folder, _TRUSTED_FOLDER_SCAN_LIMIT, _TRUSTED_FOLDER_SCAN_SECONDS)
    except _TreeRefused as exc:
        return str(exc)
    found = _credential_rows(folder, rows, shown + 1)
    if not found:
        return None
    listed = ", ".join(f"{_shown(path, folder)} ({what})" for path, what in found[:shown])
    return f"holds {listed}{' and more' if len(found) > shown else ''}"


def _grantable_read_roots(candidates) -> tuple[str, ...]:
    from . import tool_path_approval

    state = studio_state_roots()
    forbidden = _never_a_model_library()
    hf_homes = _hf_home_roots()
    kept: list[str] = []
    for path in candidates:
        if not path or not os.path.isabs(path):
            continue
        real = os.path.realpath(path)
        # Refuse a registered folder that is a root, a home, the homes parent, or a system directory.
        if _is_filesystem_root(real) or not os.path.isdir(real):
            continue
        if os.path.normcase(real) in forbidden:
            continue
        # The approval gate still asks for a credential inside a model folder; a whole-folder grant would not.
        if tool_path_approval._references_sensitive_path(real + os.sep):
            continue
        # The root check can't see an HF home's token / stored_tokens at this folder's top.
        if any(_is_within(home, real) for home in hf_homes) or _holds_a_credential_file(real):
            continue
        if any(_paths_overlap(real, root) for root in state):
            continue
        if real not in kept:
            kept.append(real)
    return tuple(kept)


_CREDENTIAL_BASENAMES = (".env",)  # plus the approval gate's own list, read at call time


def _per_launch(name: str, compute, *env_names: str):
    try:
        from utils.scan_memo import memoized
    except ImportError:  # probe child / installer: no memo
        return compute()
    return memoized((name, *(os.environ.get(env) for env in env_names)), compute)


_HOME_ENV = ("HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH")


def _hf_home_roots() -> tuple[str, ...]:
    return _per_launch(
        "os_sandbox._hf_home_roots",
        _hf_home_roots_uncached,
        "HF_TOKEN_PATH",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "XDG_CACHE_HOME",
        *_HOME_ENV,
    )


def _hf_home_roots_uncached() -> tuple[str, ...]:
    homes: list[str] = []
    try:
        from utils.hf_cache_settings import known_hf_cache_homes

        # Cache history and download homes often hold only hub bytes; a home counts once it holds a token.
        for home in known_hf_cache_homes():
            home = os.path.realpath(str(home))
            if any(
                os.path.lexists(os.path.join(home, name)) for name in ("token", "stored_tokens")
            ):
                homes.append(home)
    except Exception:  # noqa: BLE001 - never fail a launch over the cache settings
        pass
    # HF_TOKEN_PATH moves token, and stored_tokens beside it, out of the HF home.
    token_path = os.environ.get("HF_TOKEN_PATH")
    if token_path and token_path != os.devnull:
        token_path = os.path.expanduser(os.path.expandvars(token_path))
        if os.path.isabs(token_path):
            homes.append(os.path.dirname(os.path.realpath(token_path)))
    return tuple(homes)


def _is_within(path: str, root: str) -> bool:
    if sys.platform in ("darwin", "win32"):
        # Case-insensitive volumes; over-matching on a case-sensitive one only skips a grant.
        path, root = path.casefold(), root.casefold()
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def _holds_a_credential_file(folder: str) -> bool:
    from .tool_path_approval import _CREDENTIAL_BASENAMES as approval_names
    names = (*_CREDENTIAL_BASENAMES, *sorted(approval_names))
    return any(os.path.lexists(os.path.join(folder, name)) for name in names)


def _is_filesystem_root(path: str, pathmod: Any = None) -> bool:
    """Whether *path* is a filesystem root; not ``path == os.sep``, which misses Windows drive roots."""
    return (pathmod or os.path).dirname(path) == path


_NEVER_A_MODEL_LIBRARY = (
    "/",
    "/etc",
    "/usr",
    "/var",
    "/opt",
    "/bin",
    "/lib",
    "/home",
    "/Users",
    "/root",
    "/tmp",
)

_WINDOWS_SYSTEM_VARS = (
    "SystemRoot",
    "windir",
    "ProgramFiles",
    "ProgramFiles(x86)",
    "ProgramW6432",
    "ProgramData",
    "PUBLIC",
)


def _never_a_model_library() -> frozenset[str]:
    """Normcased real paths no registered folder may grant, root included."""
    return _per_launch(
        "os_sandbox._never_a_model_library",
        _never_a_model_library_uncached,
        *_HOME_ENV,
        *_WINDOWS_SYSTEM_VARS,
    )


def _never_a_model_library_uncached() -> frozenset[str]:
    paths = list(_NEVER_A_MODEL_LIBRARY)
    try:
        home = os.path.realpath(os.path.expanduser("~"))
    except OSError:
        home = ""
    if home:
        paths.extend((home, os.path.dirname(home)))
    for name in _WINDOWS_SYSTEM_VARS:
        value = (os.environ.get(name) or "").strip()
        if value and os.path.isabs(value):
            paths.append(os.path.realpath(value))
    return frozenset(os.path.normcase(path) for path in paths if path)


def _paths_overlap(first: str, second: str) -> bool:
    """Whether either path is the other, or contains it."""
    try:
        common = os.path.commonpath([first, second])
    except ValueError:
        return False
    return common in (first, second)


def studio_state_roots() -> tuple[str, ...]:
    """Studio's persisted-state home (auth.db); denied because it may sit under a granted root such as Docker's /opt."""
    return _per_launch(
        "os_sandbox.studio_state_roots",
        _studio_state_roots_uncached,
        "UNSLOTH_STUDIO_HOME",
        "STUDIO_HOME",
        *_HOME_ENV,
    )


def _studio_state_roots_uncached() -> tuple[str, ...]:
    roots: list[str] = []
    try:
        from utils.paths.storage_roots import studio_root
        roots.append(os.path.realpath(str(studio_root())))
    except Exception:  # noqa: BLE001 - a launch never fails over this
        pass
    for name in ("UNSLOTH_STUDIO_HOME", "STUDIO_HOME"):
        value = (os.environ.get(name) or "").strip()
        if value:
            roots.append(os.path.realpath(os.path.expanduser(value)))
    return tuple(dict.fromkeys(path for path in roots if path and path != os.sep))


@functools.lru_cache(maxsize = 1)
def editable_import_roots() -> tuple[str, ...]:
    """Import roots need listing: bwrap creates empty parents, Seatbelt needs literal grants."""
    return tuple(dict.fromkeys(os.path.dirname(path) for path in editable_source_roots()))


def _declared_names(dist) -> frozenset[str]:
    """Declared names also identify PEP 420 namespaces, which have no __init__.py."""
    names: set[str] = set()
    try:
        raw = dist.read_text("top_level.txt") or ""
        names.update(line.strip() for line in raw.splitlines() if line.strip())
    except Exception:  # noqa: BLE001 - a missing or unreadable record is not fatal
        pass
    try:
        project = (dist.metadata["Name"] or "").strip()
    except Exception:  # noqa: BLE001
        project = ""
    if project:
        names.add(re.sub(r"[-_.]+", "_", project).lower())
    return frozenset(name for name in names if name and "/" not in name and name != "..")


def _within_root(path: str, root: str) -> bool:
    """Whether *path* stays under *root* once resolved, by whole components."""
    resolved, base = os.path.realpath(path), os.path.realpath(root)
    return resolved == base or resolved.startswith(base.rstrip(os.sep) + os.sep)


def _importable_entries(
    project_root: str, declared: frozenset[str] = frozenset()
) -> tuple[str, ...]:
    """Grant package entries, never the checkout's .env, .git or unrelated fixtures."""
    import_roots = [
        entry
        for entry in sys.path
        if entry
        and (
            os.path.abspath(entry) == project_root
            or os.path.abspath(entry).startswith(project_root + os.sep)
        )
    ]
    # A PEP 660 finder puts nothing on sys.path, so fall back to the common layouts.
    guessed = [
        fallback
        for fallback in (project_root, os.path.join(project_root, "src"))
        if fallback not in import_roots and os.path.isdir(fallback)
    ]
    found: list[str] = []
    for import_root in (*import_roots, *guessed):
        try:
            names = sorted(os.listdir(import_root))
        except OSError:
            continue
        for name in names:
            if name.startswith(".") or name.endswith((".egg-info", ".dist-info")):
                continue
            entry = os.path.join(import_root, name)
            declared_here = name in declared or name.removesuffix(".py") in declared
            if import_root in guessed and not declared_here:
                continue
            # Both backends grant resolved targets, so a declared symlink must stay in the checkout.
            if not _within_root(entry, project_root):
                continue
            package = os.path.isdir(entry) and (
                declared_here or os.path.exists(os.path.join(entry, "__init__.py"))
            )
            module = name.endswith(".py") and (declared_here or os.path.isfile(entry))
            if (package or module) and entry not in found:
                found.append(entry)
    return tuple(found)


# Measured on Ubuntu 24.04: apparmor-profiles ships this profile disabled, under extra-profiles.
_BWRAP_APPARMOR_FIX = (
    "sudo apt-get install -y apparmor-profiles && sudo install -m 644 "
    "/usr/share/apparmor/extra-profiles/bwrap-userns-restrict /etc/apparmor.d/ && "
    "sudo apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict"
)

# First match wins: an apt host with dnf also on PATH is still apt-managed.
_BWRAP_INSTALL_COMMANDS = (
    ("apt-get", "sudo apt-get update; sudo apt-get install -y bubblewrap"),
    ("dnf", "sudo dnf install -y bubblewrap"),
    ("pacman", "sudo pacman -S --needed bubblewrap"),
    ("zypper", "sudo zypper install -y bubblewrap"),
    ("apk", "sudo apk add bubblewrap"),
)


_PACMAN_ROOT = "/var/lib/pacman"


def pacman_lists_missing() -> bool:
    root = Path(_PACMAN_ROOT)
    return root.is_dir() and not any(root.glob("sync/*.db"))


def bwrap_install_command() -> str | None:
    """The one command that installs bubblewrap here, or None on an unknown package manager."""
    for manager, command in _BWRAP_INSTALL_COMMANDS:
        if shutil.which(manager):
            if manager == "pacman" and pacman_lists_missing():
                return command.replace(" -S ", " -Sy ")
            return command
    return None


def linux_unavailable_remediation() -> str:
    from . import sandbox_linux

    try:
        sandbox_linux._trusted_bwrap_path()
    except sandbox_linux.BwrapUntrustedError as exc:
        # Installing another copy would be refused the same way; say what to change instead.
        if exc.pinned or exc.hidden_root:
            return f"{exc}. {_FALLBACK_NOTE}"
    except SandboxUnavailableError:
        pass
    # A pinned bwrap need not be on PATH.
    missing = (
        []
        if os.environ.get(sandbox_linux.BWRAP_PATH_ENV)
        else [name for name in _LINUX_REQUIRED_BINARIES if shutil.which(name) is None]
    )
    if missing:
        command = bwrap_install_command()
        # Installing bwrap alone leaves it blocked on Ubuntu 23.10+; keep it one copy-paste.
        if command and "apt-get" in command and _linux_userns_blocked_by_apparmor():
            command = f"{command} && {_BWRAP_APPARMOR_FIX}"
        how = (
            f"run `{command}`"
            if command
            else "install bubblewrap with your distribution's package manager"
        )
        return (
            f"bubblewrap (bwrap) is not installed. To isolate tool calls, {how}; Unsloth picks "
            f"it up within a minute, no restart needed. {_FALLBACK_NOTE}"
        )
    if _linux_userns_blocked_by_apparmor():
        fix = (
            "Load Ubuntu's own bwrap profile, which covers only /usr/bin/bwrap: "
            f"`sudo apt-get update; {_BWRAP_APPARMOR_FIX}`. "
            if shutil.which("apt-get")
            else ""
        )
        return (
            "This host denies unprivileged user namespaces "
            "(kernel.apparmor_restrict_unprivileged_userns=1, the default on Ubuntu 23.10 and "
            "newer), so bubblewrap cannot build a sandbox even though it is installed. "
            f"{fix}{_FALLBACK_NOTE}"
        )
    return f"This host cannot start an OS sandbox. {_FALLBACK_NOTE}"


def _runtime_identity() -> str:
    """Changes with the interpreter or this module, so a swapped venv re-probes."""
    digest = hashlib.sha256()
    for path in (sys.executable, __file__):
        resolved = os.path.realpath(path)
        digest.update(resolved.encode())
        try:
            info = os.stat(resolved)
            digest.update(str((info.st_size, info.st_mtime_ns)).encode())
        except OSError:
            digest.update(b"missing")
    digest.update((PROFILE_VERSION + sys.platform + platform.release()).encode())
    digest.update((os.path.abspath(sys.executable) + sys.prefix).encode())
    if sys.platform == "linux":
        try:
            from . import sandbox_linux
            digest.update(sandbox_linux.bwrap_identity().encode())
        except Exception as exc:  # noqa: BLE001 - an unavailable backend still needs a cache key
            digest.update(f"untrusted-bwrap:{exc}".encode())
    return digest.hexdigest()


def _unavailable(reason: str, remediation: str, identity: str) -> SandboxCapability:
    return SandboxCapability(
        backend = "none",
        available = False,
        reason = reason,
        environment = sys.platform,
        protection_state = "unavailable",
        limitations = ("no_os_isolation",),
        probe_generation = hashlib.sha256((identity + "unavailable").encode()).hexdigest(),
        environment_fingerprint = identity,
        remediation = remediation,
    )


def capability_snapshot(
    *,
    force: bool = False,
    execution_kind = None,
    selected_executable = None,
    cancel_event = None,
) -> SandboxCapability:
    if sys.platform == "win32":
        from .sandbox_windows_mxc import capability_snapshot as windows_capability
        return windows_capability(
            force = force,
            execution_kind = execution_kind,
            selected_executable = selected_executable,
            cancel_event = cancel_event,
        )
    if force and sys.platform == "linux":
        # A forced re-check (Settings > Refresh) also re-decides the /proc layout, which joins the identity.
        from .sandbox_linux import forget_proc_layout
        forget_proc_layout()
    identity = _runtime_identity()
    if sys.platform == "linux":
        from . import sandbox_linux
        backend = sandbox_linux
    elif sys.platform == "darwin":
        from . import sandbox_macos
        backend = sandbox_macos
    else:
        return _unavailable(
            "OS isolation for Unsloth tools is available on Linux and macOS only.",
            f"No sandbox backend exists for this platform. {_FALLBACK_NOTE}",
            identity,
        )

    from .sandbox_probe import UndecidedReason, probe

    available, reason = probe(backend, force = force)
    if not available and isinstance(reason, UndecidedReason):
        # Tool code can exhaust the host; that says nothing about the backend, so auto must not fall back on it.
        return replace(
            _unavailable(
                reason,
                "The sandbox check ran out of host resources (disk space, memory or open files). "
                "Free them and try again.",
                identity,
            ),
            protection_state = "undecided",
        )
    if not available:
        remediation = (
            linux_unavailable_remediation()
            if sys.platform == "linux"
            else f"This host cannot start an OS sandbox. {_FALLBACK_NOTE}"
        )
        return _unavailable(reason, remediation, identity)
    return SandboxCapability(
        backend = backend.BACKEND_NAME,
        available = True,
        reason = reason,
        environment = sys.platform,
        protection_state = "preview",
        # The Linux layout can vary per host (an empty /proc in containers); macOS has one profile.
        profile_id = getattr(backend, "profile_id", lambda: backend.PROFILE_ID)(),
        limitations = getattr(backend, "limitations", lambda: backend.LIMITATIONS)(),
        probe_generation = hashlib.sha256((identity + "available").encode()).hexdigest(),
        environment_fingerprint = identity,
        remediation = (
            "Python and Terminal run with OS isolation. The network is not confined; a tool "
            "call can still reach the internet and services listening on this machine's loopback."
        ),
    )


# Last answer per tool, read by the "off" gate; a reset, a real launch or a new _host_key() replaces it.
ISOLATED_TOOLS = ("python", "terminal")
_tool_isolation_lock = threading.Lock()
_tool_isolation: dict[str, tuple[bool, str, str, str]] = {}
_tool_isolation_refreshing: set[str] = set()
# A reset raises the generation floor; answers from older checks are dropped.
_tool_isolation_generation = 0
_tool_isolation_floor = 0
_tool_isolation_noted: dict[str, int] = {}


# Set to 1: no startup or background probes; only real launches update the answer.
WARMUP_DISABLE_ENV = "UNSLOTH_DISABLE_SANDBOX_WARMUP"


def _background_probes_disabled() -> bool:
    return os.environ.get(WARMUP_DISABLE_ENV, "").strip() == "1"


def tool_isolation_target(tool: str) -> str | None:
    if tool == "python":
        return sys.executable
    if sys.platform != "win32":
        return shutil.which("bash") or "bash"
    from . import tools

    if tools._terminal_profile(False) == "cmd_isolated":
        return tools._windows_system_cmd()
    return tools._windows_bash() or tools._windows_system_cmd()


def note_tool_isolation(
    tool: str | None,
    available: bool,
    *,
    backend: str = "",
    reason: str = "",
    generation: int | None = None,
) -> None:
    global _tool_isolation_generation
    if tool not in ISOLATED_TOOLS:
        return
    from .sandbox_probe import UndecidedReason

    # Host resource exhaustion is not a verdict: an empty key makes the next read check again.
    key = "" if isinstance(reason, UndecidedReason) else _host_key()
    with _tool_isolation_lock:
        if generation is None:
            _tool_isolation_generation += 1
            generation = _tool_isolation_generation
        elif generation < _tool_isolation_floor or generation < _tool_isolation_noted.get(tool, 0):
            return
        _tool_isolation_noted[tool] = generation
        _tool_isolation[tool] = (bool(available), backend, reason, key)


def tool_isolation_generation() -> int:
    """Take before a check and pass to note_tool_isolation(generation=...): an older check stays out."""
    global _tool_isolation_generation
    with _tool_isolation_lock:
        _tool_isolation_generation += 1
        return _tool_isolation_generation


def forget_tool_isolation() -> None:
    global _tool_isolation_floor
    with _tool_isolation_lock:
        _tool_isolation.clear()
        _tool_isolation_noted.clear()
        _tool_isolation_floor = _tool_isolation_generation + 1


def refresh_tool_isolation(tool: str, *, force: bool = False) -> bool:
    """Blocking: the capability for one tool, remembered for cached_tool_isolation."""
    generation = tool_isolation_generation()
    try:
        capability = capability_snapshot(
            force = force,
            execution_kind = tool,
            selected_executable = tool_isolation_target(tool),
        )
        available, backend, reason = (
            bool(capability.available),
            capability.backend,
            capability.reason,
        )
    except Exception as exc:  # noqa: BLE001 - an unknown answer reads as not isolated
        logger.debug("tool isolation refresh for %s failed: %s", tool, exc)
        available, backend, reason = False, "none", f"the capability check failed: {exc}"
    note_tool_isolation(tool, available, backend = backend, reason = reason, generation = generation)
    return available


def _refresh_tool_isolation_in_background(tool: str) -> None:
    try:
        refresh_tool_isolation(tool)
    finally:
        with _tool_isolation_lock:
            _tool_isolation_refreshing.discard(tool)


def has_tool_isolation_answer(tool: str) -> bool:
    with _tool_isolation_lock:
        return tool in _tool_isolation


def cached_tool_isolation(tool: str) -> bool | None:
    """Never blocks: whether ``tool`` last qualified for OS isolation (None before the first answer)."""
    cached = cached_tool_capability(tool)
    return None if cached is None else cached[0]


def _host_key() -> str:
    """Stat-only (no bwrap preflight): moves when the venv is swapped or bwrap installed."""
    key = os.path.realpath(sys.executable)
    if sys.platform == "linux":
        from . import sandbox_linux
        try:
            key += repr(sandbox_linux._bwrap_file_identity(sandbox_linux._trusted_bwrap_path()))
        except Exception as exc:  # noqa: BLE001 - no trusted bwrap is a key too
            key += type(exc).__name__
    return key


def cached_tool_capability(tool: str) -> tuple[bool, str, str] | None:
    """Never blocks: last (available, backend, reason) or None; a missing or other-key answer starts one check."""
    key = _host_key()
    with _tool_isolation_lock:
        entry = _tool_isolation.get(tool)
        start = (
            tool in ISOLATED_TOOLS
            and not _background_probes_disabled()
            and (entry is None or entry[3] != key)
            and tool not in _tool_isolation_refreshing
        )
        if start:
            _tool_isolation_refreshing.add(tool)
    if start:
        try:
            threading.Thread(
                target = _refresh_tool_isolation_in_background,
                args = (tool,),
                name = f"unsloth-tool-isolation-{tool}",
                daemon = True,
            ).start()
        except RuntimeError:
            with _tool_isolation_lock:
                _tool_isolation_refreshing.discard(tool)
    return None if entry is None else entry[:3]


def warm_tool_isolation() -> None:
    for tool in ISOLATED_TOOLS:
        refresh_tool_isolation(tool)


def start_tool_isolation_warmup() -> threading.Thread | None:
    """warm_tool_isolation on a daemon thread. Not on Windows: the MXC check launches a container."""
    if _background_probes_disabled() or sys.platform == "win32":
        return None
    thread = threading.Thread(
        target = warm_tool_isolation, name = "unsloth-sandbox-warmup", daemon = True
    )
    thread.start()
    return thread


def _record(
    plan: ToolLaunchPlan,
    capability: SandboxCapability,
    *,
    effective_mode: str,
    os_isolation: bool,
    backend: str,
    profile_id: str,
    safeguards: tuple[str, ...],
    limitations: tuple[str, ...],
) -> ToolExecutionRecord:
    return ToolExecutionRecord(
        requested_mode = plan.requested_mode,
        effective_mode = effective_mode,
        environment = capability.environment,
        backend = backend,
        profile_id = profile_id,
        probe_generation = capability.probe_generation,
        os_isolation = os_isolation,
        retained_safeguards = tuple(
            item for item in safeguards if item != "timeout" or plan.timeout_seconds is not None
        ),
        limitations = limitations,
    )


def _software_only_limitations() -> tuple[str, ...]:
    limitations = ["no_os_isolation", "host_files_readable", "unrestricted_network"]
    if sys.platform != "win32":
        limitations.append("detached_descendant_cleanup_unverified")
    return tuple(limitations)


def _software_launch(plan: ToolLaunchPlan, record: ToolExecutionRecord) -> PreparedSandboxLaunch:
    return PreparedSandboxLaunch(
        argv = plan.argv,
        workdir = plan.workdir,
        env = plan.env,
        preexec_fn = plan.preexec_fn,
        backend = "software-safeguards",
        timeout_seconds = plan.timeout_seconds,
        close_fds = plan.close_fds,
        terminate_descendants = plan.terminate_descendants,
        execution_record = record,
    )


def prepare_tool_launch(plan: ToolLaunchPlan) -> PreparedSandboxLaunch:
    """Unavailable hosts fall back in auto; unsafe workdirs and build failures refuse."""
    try:
        from utils.scan_memo import scan_memo
    except ImportError:  # outside the backend (probe child, installer) there is no memo
        return _prepare_tool_launch(plan)
    # One scope per launch: the grant-root checks re-read HF homes and scan folders; nothing carries over.
    with scan_memo():
        return _prepare_tool_launch(plan)


def _never_broad_grants(paths) -> tuple[str, ...]:
    """Last check before any backend: a root, the home folder or one above it, or Studio state is never granted."""
    try:
        home = os.path.realpath(os.path.expanduser("~"))
    except (OSError, ValueError):
        return ()
    kept = []
    for path in paths:
        if (
            isinstance(path, str)
            and os.path.isabs(path)
            and not _is_filesystem_root(path)
            and not (home and _is_within(home, path))
            and not overlaps_studio_state(path)
        ):
            kept.append(path)
        else:
            logger.warning("Approved path %r is not granted inside the sandbox", path)
    return tuple(kept)


def _prepare_tool_launch(plan: ToolLaunchPlan) -> PreparedSandboxLaunch:
    if plan.cancel_event is not None and plan.cancel_event.is_set():
        raise SandboxBuildError("execution cancelled before sandbox preparation")
    if plan.requested_mode not in TOOL_EXECUTION_MODES:
        raise SandboxUnavailableError(f"unknown tool execution mode: {plan.requested_mode!r}")
    if plan.approved_read_paths or plan.approved_write_paths:
        plan = replace(
            plan,
            approved_read_paths = _never_broad_grants(plan.approved_read_paths),
            approved_write_paths = _never_broad_grants(plan.approved_write_paths),
        )

    if plan.requested_mode == "full":
        return PreparedSandboxLaunch(
            argv = plan.argv,
            workdir = plan.workdir,
            env = plan.env,
            preexec_fn = plan.preexec_fn,
            backend = "none",
            timeout_seconds = plan.timeout_seconds,
            close_fds = plan.close_fds,
            terminate_descendants = plan.terminate_descendants,
            execution_record = ToolExecutionRecord(
                requested_mode = plan.requested_mode,
                effective_mode = "full",
                environment = sys.platform,
                backend = "none",
                profile_id = "full-access",
                probe_generation = "",
                os_isolation = False,
                retained_safeguards = tuple(
                    item
                    for item in _FULL_SAFEGUARDS
                    if item != "timeout" or plan.timeout_seconds is not None
                ),
                limitations = ("security_restrictions_disabled",),
            ),
        )

    if plan.requested_mode == "software":
        # Chosen, not a fallback: no probe, so a host with a working OS sandbox is not checked for it.
        return _software_launch(
            plan,
            ToolExecutionRecord(
                requested_mode = plan.requested_mode,
                effective_mode = "software_safeguards",
                environment = sys.platform,
                backend = "software-safeguards",
                profile_id = "software-safeguards-v1",
                probe_generation = "",
                os_isolation = False,
                retained_safeguards = tuple(
                    item
                    for item in _SOFTWARE_SAFEGUARDS
                    if item != "timeout" or plan.timeout_seconds is not None
                ),
                limitations = _software_only_limitations(),
            ),
        )

    # Taken before the check: a reset while it runs must not be undone by this launch's answer.
    generation = tool_isolation_generation()
    capability = capability_snapshot(
        execution_kind = plan.execution_kind,
        selected_executable = plan.argv[0] if plan.argv else None,
        cancel_event = plan.cancel_event,
    )

    note_tool_isolation(
        plan.execution_kind,
        capability.available,
        backend = capability.backend,
        reason = capability.reason,
        generation = generation,
    )

    if plan.cancel_event is not None and plan.cancel_event.is_set():
        raise SandboxBuildError("execution cancelled before sandbox launch")

    if not capability.available:
        if capability.protection_state == "undecided":
            # Typed as a build failure: tools.py re-raises it rather than falling back to the host.
            raise SandboxBuildError(
                f"OS_ISOLATION_UNAVAILABLE: {capability.reason}",
                remediation = capability.remediation,
            )
        if plan.requested_mode == "required":
            raise SandboxUnavailableError(
                f"OS_ISOLATION_UNAVAILABLE: {capability.reason}",
                remediation = capability.remediation,
            )
        return _software_launch(
            plan,
            _record(
                plan,
                capability,
                effective_mode = "software_safeguards",
                os_isolation = False,
                backend = "software-safeguards",
                profile_id = "software-safeguards-v1",
                safeguards = _SOFTWARE_SAFEGUARDS,
                limitations = _software_only_limitations(),
            ),
        )

    if sys.platform == "win32":
        from .sandbox_windows_mxc import prepare
        return prepare(plan, capability)
    if sys.platform == "linux":
        from . import sandbox_linux as backend
    else:
        from . import sandbox_macos as backend

    try:
        prepared = backend.prepare(plan)
        if plan.requested_mode == "required" and WORKDIR_SCAN_INCOMPLETE in (
            prepared.launch_limitations
        ):
            # `auto` degrades on an overrun scan; `required` fails closed, since the unvisited part may hold a hazard.
            prepared.cleanup()
            raise WorkdirUnsafeError(
                "the session workdir is too large to check for host channels, "
                "so this call needs the user's approval. Call the tool again to ask for it."
            )
    except (WorkdirUnsafeError, SandboxBuildError):
        raise  # can be tool-induced; says nothing about the backend itself
    except SandboxUnavailableError:
        # Cached pass is stale: reset so "off" asks instead of failing on it until a Refresh.
        from .sandbox_probe import reset_probe_cache
        reset_probe_cache()
        raise
    except OSError as exc:
        # Must be typed: raw, tools.py's general except would fall back to software safeguards.
        raise SandboxBuildError(f"the sandbox could not be built on this host: {exc}") from exc
    prepared.execution_record = _record(
        plan,
        capability,
        effective_mode = "os_isolated",
        os_isolation = True,
        backend = capability.backend,
        profile_id = capability.profile_id,
        safeguards = _OS_ISOLATION_SAFEGUARDS,
        limitations = capability.limitations + prepared.launch_limitations,
    )
    return prepared


def verify_prepared_completion(prepared: PreparedSandboxLaunch, proc) -> dict | None:
    if prepared.backend == "mxc-processcontainer":
        from .sandbox_windows_mxc import verify_success
        return verify_success(prepared, proc)
    reason = getattr(proc, "_unsloth_completion_reason", None)
    if prepared.execution_record is None or reason not in {"finished", "timed_out", "cancelled"}:
        return None
    prepared.execution_record = replace(
        prepared.execution_record,
        execution_status = "completed",
        completion_status = reason,
    )
    return {"timedOut": reason == "timed_out", "cancelled": reason == "cancelled"}


def finalize_prepared_cleanup(prepared: PreparedSandboxLaunch) -> None:
    if prepared.backend == "mxc-processcontainer" or prepared.execution_record is None:
        return
    prepared.execution_record = replace(
        prepared.execution_record,
        cleanup_status = "uncertain" if prepared.cleanup_diagnostics else "complete",
    )
