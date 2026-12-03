# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Confine managed-account tool procs: Landlock (Linux), sandbox-exec (macOS), else refuse."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil
import sys
import threading
from dataclasses import dataclass
from functools import partial
from typing import Callable, Optional

from utils.account_context import is_owner_context

_OVERRIDE_ENV = "UNSLOTH_STUDIO_ALLOW_UNCONFINED_TOOLS"

# Landlock syscall numbers are architecture independent.
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_RULE_PATH_BENEATH = 1
_LANDLOCK_RULE_NET_PORT = 2
_NET_CONNECT_TCP = 1 << 1  # ABI 4
# The Blender MCP add-on executes any Python it is sent on 127.0.0.1:9876 with no authentication,
# as the owner and outside every sandbox. Landlock filters TCP by port only, so these ports are
# refused on every host for managed tools.
_OWNER_BRIDGE_PORTS = frozenset({9876})
_PR_SET_NO_NEW_PRIVS = 38
_PR_CAPBSET_DROP = 24
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2
_LINUX_CAPABILITY_VERSION_3 = 0x20080522
_EPERM = 1
_EINVAL = 22

_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_MAKE_CHAR = 1 << 6
_FS_MAKE_BLOCK = 1 << 11
_FS_MAKE_SYM = 1 << 12
_FS_REFER = 1 << 13  # ABI 2
_FS_TRUNCATE = 1 << 14  # ABI 3
_FS_IOCTL_DEV = 1 << 15  # ABI 5
# ABI 6: scope abstract AF_UNIX sockets and signals. Pathname sockets: see _unix_socket_filter.
_SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0
_SCOPE_SIGNAL = 1 << 1
_FS_ABI1_MASK = (1 << 13) - 1

_SYSTEM_READ_ROOTS = (
    "/usr",
    "/lib",
    "/lib32",
    "/lib64",
    "/bin",
    "/sbin",
    "/etc",
    "/opt",
    "/run",
    "/snap",
    "/nix",
    "/var/lib",
    "/proc",
    "/sys",
)
_MACOS_READ_ROOTS = (
    "/usr",
    "/bin",
    "/sbin",
    "/etc",
    "/private/etc",
    "/System",
    "/Library",
    "/opt",
    "/Applications",
)
# Pseudo-devices plus accelerator nodes; the rest of /dev stays out: other session ptys, same-UID shm, and block devices.
_DEVICE_NODES = ("/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom", "/dev/tty")
_ACCELERATOR_NODES = (
    "/dev/nvidiactl",
    "/dev/nvidia-uvm",
    "/dev/nvidia-uvm-tools",
    "/dev/nvidia-modeset",
    "/dev/nvidia-caps",
    "/dev/dri",
    "/dev/kfd",
)

# Readable by the service user, so DAC alone does not stop a tool. The rest of /run is readable.
# /run/media, /run/mount and /run/host are user storage: removable drives, a container's host root.
_PRIVATE_RUNTIME_ROOTS = (
    "/run/user",
    "/run/secrets",
    "/run/credentials",
    "/run/media",
    "/run/mount",
    "/run/host",
    # The Docker launcher stages the initial admin password here; cloud-init keeps user-data copies here.
    "/run/unsloth",
    "/run/cloud-init",
)
# Secrets a root-run Studio (the Docker image) could otherwise hand a managed tool; the rest of /etc
# (ld.so.cache, nsswitch, hosts, resolv.conf, ssl/certs) is what tool processes need.
_PRIVATE_SYSTEM_PATHS = (
    "/etc/shadow",
    "/etc/shadow-",
    "/etc/gshadow",
    "/etc/gshadow-",
    "/etc/security/opasswd",
    "/etc/sudoers",
    "/etc/sudoers.d",
    "/etc/ssl/private",
    "/etc/pki/tls/private",
    "/etc/letsencrypt",
    "/etc/krb5.keytab",
    "/etc/ipsec.secrets",
    "/etc/docker/key.json",
    "/etc/ssh/ssh_host_*_key",
    "/etc/wireguard",
    "/etc/NetworkManager/system-connections",
    # cloud-init user-data often carries the headless Studio password (UNSLOTH_STUDIO_PASSWORD).
    "/var/lib/cloud",
    "/var/lib/tailscale",
)


# A root-run server reads root-only entries that DAC hides from any other service user.
_ROOT_ONLY_SCAN_ROOTS = ("/etc", "/opt", "/run", "/var/lib")
_ROOT_UID = 0


def _root_only_children() -> list[str]:
    """Direct children of the system roots that only root may read, when the server runs as root.

    A non-root Studio cannot read them either, so tools lose nothing they had there."""
    geteuid = getattr(os, "geteuid", None)
    if geteuid is None or geteuid() != _ROOT_UID:
        return []
    import stat

    out: list[str] = []
    for root in _ROOT_ONLY_SCAN_ROOTS:
        try:
            names = sorted(os.listdir(root))
        except OSError:
            continue
        for name in names:
            child = os.path.join(root, name)
            try:
                info = os.lstat(child)
            except OSError:
                continue
            if stat.S_ISLNK(info.st_mode):
                continue
            if info.st_uid == _ROOT_UID and not info.st_mode & 0o044:
                out.append(child)
    return out


def _private_system_paths() -> list[str]:
    import glob

    out: list[str] = []
    for pattern in _PRIVATE_SYSTEM_PATHS:
        out.extend(sorted(glob.glob(pattern)) if any(ch in pattern for ch in "*?[") else [pattern])
    for path in _root_only_children():
        if path not in out:
            out.append(path)
    return out


class ToolConfinementUnavailable(RuntimeError):
    """This host cannot confine a managed account's tool process."""


@dataclass(frozen = True)
class Confinement:
    """``preexec`` runs in the forked child (Linux); ``wrap`` rewrites argv (macOS)."""

    mechanism: str
    preexec: Optional[Callable[[], None]] = None
    wrapper: tuple[str, ...] = ()

    def wrap(self, argv: list[str]) -> list[str]:
        return [*self.wrapper, *argv] if self.wrapper else argv

    @property
    def confines(self) -> bool:
        """Whether this confines anything; ``unconfined-by-owner`` is a placeholder and must not skip the generic sandbox."""
        return self.preexec is not None or bool(self.wrapper)


def unconfined_tools_allowed() -> bool:
    return (os.environ.get(_OVERRIDE_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def refusal_message() -> str:
    return (
        "Code execution is unavailable for this account: this host cannot confine tool "
        "processes to your workspace (Landlock ABI 6 on Linux 6.12 or later, sandbox-exec "
        f"on macOS). The installation owner can set {_OVERRIDE_ENV}=1 to allow unconfined "
        "tool processes for managed accounts."
    )


def _existing(paths) -> list[str]:
    seen: list[str] = []
    for raw in paths:
        if not raw:
            continue
        try:
            path = os.path.realpath(raw)
        except (OSError, ValueError):
            continue
        if os.path.exists(path) and path not in seen:
            seen.append(path)
    return seen


def _interpreter_roots() -> list[str]:
    return _existing(
        (
            sys.prefix,
            sys.base_prefix,
            sys.exec_prefix,
            getattr(sys, "base_exec_prefix", ""),
            os.path.dirname(sys.executable),
            os.environ.get("VIRTUAL_ENV", ""),
        )
    )


def project_home_overlaps_tool_read_roots(path: Path) -> bool:
    """A running child keeps its read grants after the owner changes project locations.
    New private projects must stay outside those shared software directories."""
    from core.inference.tools import _SANDBOX_SITE_DIR
    from utils.paths.path_utils import macos_volume_ignores_case

    candidate = os.path.realpath(path)
    fold = sys.platform == "darwin" and macos_volume_ignores_case(candidate)

    def normalized(raw):
        resolved = os.path.realpath(raw)
        return resolved.casefold() if fold else resolved

    candidate = normalized(candidate)

    def overlaps(raw):
        root = normalized(raw)
        return _contains(root, candidate) or _contains(candidate, root)

    if any(overlaps(root) for root in (*_interpreter_roots(), _SANDBOX_SITE_DIR)):
        return True
    if sys.platform == "darwin":
        return any(
            overlaps(root)
            for root in (*_MACOS_READ_ROOTS, "/private/var/db", *_darwin_user_cache_dirs())
        )
    if sys.platform == "linux":
        # These subtrees are excluded from the /run grant, including removable media.
        if any(_contains(normalized(root), candidate) for root in _PRIVATE_RUNTIME_ROOTS):
            return False
        return any(overlaps(root) for root in _SYSTEM_READ_ROOTS)
    return False


def _ensure_dirs(paths) -> list[str]:
    """Landlock rules need existing paths; ``ensure_dir`` refuses a launch racing account delete."""
    from utils.paths.storage_roots import ensure_dir

    roots = []
    for root in paths:
        try:
            ensure_dir(Path(root))
        except OSError:
            continue
        roots.append(str(root))
    return _existing(roots)


def _readable_account_roots() -> list[str]:
    """Account workspace: readable, never writable, else a tool could rewrite its own grants."""
    from utils.paths.storage_roots import workspace_root
    return _ensure_dirs((workspace_root(),))


def _writable_roots() -> list[str]:
    from core.inference.tools import sandbox_root
    from utils.paths.storage_roots import project_workspaces_root, tmp_root
    return _ensure_dirs((sandbox_root(), tmp_root(), project_workspaces_root()))


def _hf_cache_roots() -> tuple[str, ...]:
    """Install-wide HF cache: an ancestor read grant would leak other accounts' repos and tokens."""
    try:
        from utils.hf_cache_settings import known_hf_cache_homes, known_hf_hub_caches
        return tuple(str(p) for p in (*known_hf_cache_homes(), *known_hf_hub_caches()))
    except Exception:
        return ()


def _protected_roots() -> list[str]:
    from core.inference.tools import shared_sandbox_root
    from utils.project_workspace_settings import owner_project_workspaces_roots
    from utils.paths.storage_roots import (
        shared_project_workspaces_root,
        shared_tmp_root,
        studio_root,
    )

    roots = _with_shared_bases(
        _existing((studio_root(),)),
        (
            shared_sandbox_root(),
            shared_project_workspaces_root(),
            shared_tmp_root(),
            *_hf_cache_roots(),
        ),
    )
    # Keep absent owner locations too: granting an ancestor would also expose a
    # project directory recreated beneath it after the rules were installed.
    return list(
        dict.fromkeys(
            (*roots, *(os.path.realpath(root) for root in owner_project_workspaces_roots()))
        )
    )


def _contains(ancestor: str, path: str) -> bool:
    return path == ancestor or path.startswith(ancestor.rstrip(os.sep) + os.sep)


def _with_shared_bases(roots: list[str], bases) -> list[str]:
    out = list(roots)
    for base in _existing(bases):
        if not any(_contains(root, base) for root in out):
            out.append(base)
    return out


def _grant_excluding(
    path: str, access: int, protected: list[str], rules: list[tuple[str, int]]
) -> None:
    """Landlock has no deny rule, so grant an ancestor child by child."""
    inside = [p for p in protected if _contains(path, p)]
    if not inside:
        # A plain-file rule may not carry directory rights.
        rules.append((path, access if os.path.isdir(path) else access & ~_FS_READ_DIR))
        return
    if any(p == path for p in inside):
        return
    try:
        children = sorted(os.listdir(path))
    except OSError:
        return
    for name in children:
        child = os.path.join(path, name)
        if not os.path.exists(child):
            # A dangling link cannot carry a rule.
            continue
        if os.path.islink(child):
            # A link opens as its target, so one near a protected root would grant that tree.
            target = os.path.realpath(child)
            if any(_contains(p, target) or _contains(target, p) for p in protected):
                continue
        _grant_excluding(child, access, protected, rules)


class _RulesetAttr(ctypes.Structure):
    # Later ABIs accept this ABI 1 size, zeroing the rest.
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _ScopedRulesetAttr(ctypes.Structure):
    _fields_ = [
        ("handled_access_fs", ctypes.c_uint64),
        ("handled_access_net", ctypes.c_uint64),
        ("scoped", ctypes.c_uint64),
    ]


class _PathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _NetPortAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("port", ctypes.c_uint64)]


class _CapHeader(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]


class _CapData(ctypes.Structure):
    _fields_ = [
        ("effective", ctypes.c_uint32),
        ("permitted", ctypes.c_uint32),
        ("inheritable", ctypes.c_uint32),
    ]


class _SockFilter(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_uint16),
        ("jt", ctypes.c_uint8),
        ("jf", ctypes.c_uint8),
        ("k", ctypes.c_uint32),
    ]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(_SockFilter))]


_libc = None
if sys.platform == "linux":
    try:
        import ctypes.util
        _name = ctypes.util.find_library("c")
        _libc = ctypes.CDLL(_name, use_errno = True) if _name else None
    except (OSError, AttributeError):
        _libc = None

_landlock_abi: Optional[int] = None


def landlock_abi() -> int:
    """Highest Landlock ABI of the running kernel, 0 when unavailable."""
    global _landlock_abi
    if _landlock_abi is not None:
        return _landlock_abi
    abi = 0
    if sys.platform == "linux" and _libc is not None:
        try:
            got = _libc.syscall(
                _SYS_LANDLOCK_CREATE_RULESET, None, 0, _LANDLOCK_CREATE_RULESET_VERSION
            )
            abi = int(got) if got > 0 else 0
        except (OSError, AttributeError, ValueError):
            abi = 0
    _landlock_abi = abi
    return abi


def _handled_mask(abi: int) -> int:
    mask = _FS_ABI1_MASK
    if abi >= 2:
        mask |= _FS_REFER
    if abi >= 3:
        mask |= _FS_TRUNCATE
    if abi >= 5:
        mask |= _FS_IOCTL_DEV
    return mask


def _writable_access(handled: int) -> int:
    """Writable-root rights minus symlink and device rights: the server follows links, so a tool
    must not plant one, nor mknod a disk; real devices come only from explicit device rules"""
    return handled & ~(_FS_MAKE_SYM | _FS_MAKE_CHAR | _FS_MAKE_BLOCK | _FS_IOCTL_DEV)


def _device_nodes() -> list[str]:
    import glob
    return _existing((*_DEVICE_NODES, *_ACCELERATOR_NODES, *sorted(glob.glob("/dev/nvidia[0-9]*"))))


def _landlock_rules(abi: int, sandbox_site_dir: str) -> list[tuple[str, int]]:
    handled = _handled_mask(abi)
    read = _FS_READ_FILE | _FS_READ_DIR | _FS_EXECUTE
    device = _FS_READ_FILE | _FS_WRITE_FILE | (_FS_IOCTL_DEV if abi >= 5 else 0)
    rules: list[tuple[str, int]] = []
    writable_roots = _writable_roots()
    protected = _protected_roots()
    # /dev is protected too, so a system-root link such as /run/shm cannot grant a device tree.
    system_protected = _with_shared_bases(
        protected, (*_PRIVATE_RUNTIME_ROOTS, "/dev", *_private_system_paths())
    )
    for path in _existing(_SYSTEM_READ_ROOTS):
        _grant_excluding(path, read, system_protected, rules)
    for path in _interpreter_roots():
        _grant_excluding(path, read, protected, rules)
    for path in _existing((sandbox_site_dir,)):
        _grant_excluding(path, read, protected, rules)
    for path in _readable_account_roots():
        rules.append((path, read))
    for path in _device_nodes():
        rules.append((path, device | (_FS_READ_DIR if os.path.isdir(path) else 0)))
    writable = _writable_access(handled)
    for path in writable_roots:
        rules.append((path, writable))
    return rules


def _drop_capabilities() -> None:
    """Forked child drops every capability (bounding set first, needs CAP_SETPCAP) so a root-run
    Studio never hands a tool its privileges; a capset failure raises"""
    libc = _libc
    header = _CapHeader(_LINUX_CAPABILITY_VERSION_3, 0)
    data = (_CapData * 2)()
    if libc.capget(ctypes.byref(header), data) < 0:
        raise OSError(ctypes.get_errno(), "capget failed")
    if not any(d.effective or d.permitted or d.inheritable for d in data):
        return
    for cap in range(64):
        if libc.prctl(_PR_CAPBSET_DROP, cap, 0, 0, 0) < 0:
            err = ctypes.get_errno()
            if err in (_EINVAL, _EPERM):
                # Past the kernel's last capability, or no CAP_SETPCAP (a non-root server holding an
                # ambient capability): the sets are still cleared below.
                break
            raise OSError(err, "PR_CAPBSET_DROP failed")
    header = _CapHeader(_LINUX_CAPABILITY_VERSION_3, 0)
    data = (_CapData * 2)()
    if libc.capset(ctypes.byref(header), data) < 0:
        raise OSError(ctypes.get_errno(), "capset failed")


def _unix_socket_filter():
    """Built in the parent (the child must not allocate); None on an arch the filter cannot describe."""
    import platform

    from core.inference.sandbox_seccomp import unix_socket_program

    try:
        code = unix_socket_program(platform.machine())
    except RuntimeError:
        return None
    instructions = (_SockFilter * len(code))(*(_SockFilter(*item) for item in code))
    prog = _SockFprog(len(code), ctypes.cast(instructions, ctypes.POINTER(_SockFilter)))
    # The program references the array, so keep both alive in the partial.
    return (prog, instructions)


_bridge_ruleset_lock = threading.Lock()
_bridge_ruleset: Optional[int] = None


def _bridge_port_ruleset() -> int:
    """A ruleset that allows TCP connect to every port but the owner bridges; built once in the
    server (65k rules) and stacked by each child. -1 when the kernel cannot build it."""
    global _bridge_ruleset
    with _bridge_ruleset_lock:
        if _bridge_ruleset is not None:
            return _bridge_ruleset
        fd = -1
        libc = _libc
        if libc is not None and landlock_abi() >= 4:
            attr = _ScopedRulesetAttr(0, _NET_CONNECT_TCP, 0)
            fd = libc.syscall(
                _SYS_LANDLOCK_CREATE_RULESET, ctypes.byref(attr), ctypes.sizeof(attr), 0
            )
            rule = _NetPortAttr(_NET_CONNECT_TCP, 0)
            for port in range(65536) if fd >= 0 else ():
                if port in _OWNER_BRIDGE_PORTS:
                    continue
                rule.port = port
                if (
                    libc.syscall(
                        _SYS_LANDLOCK_ADD_RULE, fd, _LANDLOCK_RULE_NET_PORT, ctypes.byref(rule), 0
                    )
                    < 0
                ):
                    os.close(fd)
                    fd = -1
                    break
        _bridge_ruleset = fd if fd >= 0 else -1
        return _bridge_ruleset


def _landlock_preexec(
    handled: int,
    rules: list[tuple[str, int]],
    scoped: int = 0,
    unix_filter = None,
    net_ruleset: int = -1,
) -> None:
    """Runs in the forked child: no imports, no allocation beyond ctypes."""
    libc = _libc
    attr = _ScopedRulesetAttr(handled, 0, scoped) if scoped else _RulesetAttr(handled)
    ruleset_fd = libc.syscall(
        _SYS_LANDLOCK_CREATE_RULESET, ctypes.byref(attr), ctypes.sizeof(attr), 0
    )
    if ruleset_fd < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")
    try:
        for path, access in rules:
            try:
                parent_fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except FileNotFoundError:
                # A path can vanish after the walk; Landlock denies by default, so skipping only narrows,
                # while raising kills the call as an opaque preexec_fn error.
                continue
            try:
                beneath = _PathBeneathAttr(access & handled, parent_fd)
                rc = libc.syscall(
                    _SYS_LANDLOCK_ADD_RULE,
                    ruleset_fd,
                    _LANDLOCK_RULE_PATH_BENEATH,
                    ctypes.byref(beneath),
                    0,
                )
                if rc < 0:
                    raise OSError(ctypes.get_errno(), f"landlock_add_rule failed for {path}")
            finally:
                os.close(parent_fd)
        # After the rule opens, which may need the server's DAC rights on a root-run Studio.
        _drop_capabilities()
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) < 0:
            raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")
        if libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0) < 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
        # A second layer: TCP connect to the owner's code-execution bridges (see _OWNER_BRIDGE_PORTS).
        if net_ruleset >= 0 and libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, net_ruleset, 0) < 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self (net) failed")
        if unix_filter is not None and (
            libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(unix_filter[0]), 0, 0)
            < 0
        ):
            raise OSError(ctypes.get_errno(), "seccomp AF_UNIX filter failed")
    finally:
        os.close(ruleset_fd)


# Only ABI 6+ (Linux 6.12) scopes signals; below it a child can kill the server over the shared UID.
_MIN_LANDLOCK_ABI = 6


def _linux_confinement(sandbox_site_dir: str) -> Optional[Confinement]:
    abi = landlock_abi()
    if abi < _MIN_LANDLOCK_ABI:
        return None
    handled = _handled_mask(abi)
    rules = _landlock_rules(abi, sandbox_site_dir)
    return Confinement(
        mechanism = f"landlock-abi{abi}",
        preexec = partial(
            _landlock_preexec,
            handled,
            rules,
            _SCOPE_SIGNAL | _SCOPE_ABSTRACT_UNIX_SOCKET,
            _unix_socket_filter(),
            _bridge_port_ruleset(),
        ),
    )


def _sbpl(path: str) -> str:
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _darwin_user_cache_dirs() -> tuple[str, ...]:
    try:
        cache = (os.confstr("CS_DARWIN_USER_CACHE_DIR") or "").rstrip(os.sep)
    except (AttributeError, ValueError, OSError):
        return ()
    if not cache:
        return ()
    bare = cache[len("/private") :] if cache.startswith("/private/") else cache
    return (bare, "/private" + bare)


def _macos_system_rules(writable_roots) -> list[str]:
    """The owner Seatbelt profile's filtered forms: IP networking, the account's own AF_UNIX
    sockets and mDNSResponder, named sysctls, mach services and shm segments. An unfiltered
    network grant would let a tool connect to any host socket (docker.sock, ssh-agent)."""
    from core.inference.sandbox_macos import (
        _MACH_SERVICES,
        _MDNSRESPONDER_SOCKET,
        _SYSCTL_NAMES,
        _SYSCTL_PREFIXES,
        _sbpl_string,
    )

    spellings: list[str] = []
    for path in writable_roots:
        spellings.append(path)
        if path.startswith("/private/"):
            spellings.append(path[len("/private") :])
        elif path.startswith(("/var/", "/tmp/")):
            spellings.append("/private" + path)
    # One path filter per rule: combining paths breaks multiprocessing on macOS 15.
    socket_roots = [f"(subpath {_sbpl(path)})" for path in dict.fromkeys(spellings)]
    mdns = [
        f"(literal {_sbpl(path)})" for path in (_MDNSRESPONDER_SOCKET, "/var/run/mDNSResponder")
    ]
    shm = "(allow ipc-posix-shm-read-data ipc-posix-shm-write-create ipc-posix-shm-write-data ipc-posix-shm-write-unlink "
    return [
        '(allow network-bind (local ip "*:*"))',
        "(allow network-inbound)",
        '(allow network-outbound (remote ip "*:*"))',
        # Later rules win: the owner's code-execution bridges (see _OWNER_BRIDGE_PORTS) stay shut.
        *(
            f'(deny network-outbound (remote ip "localhost:{port}"))'
            for port in sorted(_OWNER_BRIDGE_PORTS)
        ),
        *(f"(allow network-bind (local unix-socket {root}))" for root in socket_roots),
        *(f"(allow network-outbound (remote unix-socket {root}))" for root in socket_roots),
        "(allow network-outbound " + " ".join(mdns) + ")",
        *(f"(allow network-outbound (remote unix-socket {path}))" for path in mdns),
        "(allow sysctl-read "
        + " ".join(
            (
                *(f"(sysctl-name {_sbpl_string(name)})" for name in _SYSCTL_NAMES),
                *(f"(sysctl-name-prefix {_sbpl_string(name)})" for name in _SYSCTL_PREFIXES),
            )
        )
        + ")",
        "(allow mach-lookup\n"
        + "\n".join(f"  (global-name {_sbpl_string(name)})" for name in _MACH_SERVICES)
        + ")",
        shm + '(ipc-posix-name-regex #"^/__KMP_REGISTERED_LIB_[0-9]+$"))',
        shm + '(ipc-posix-name-regex #"^/torch_[0-9]+_[0-9]+_[0-9]+$"))',
        shm + '(ipc-posix-name-regex #"^/psm_[0-9a-f]+$"))',
    ]


def macos_profile(
    *,
    read_roots: list[str],
    hidden_roots: list[str],
    writable_roots: list[str],
    account_read_roots: list[str] = (),
) -> str:
    """sandbox-exec profile; later rules win, so account roots outrank the install deny."""
    lines = [
        "(version 1)",
        "(deny default)",
        "(allow process-fork)",
        "(allow process-exec)",
        "(allow signal (target same-sandbox))",
        # Network, mach, sysctl and shm grants filtered exactly as the owner's profile filters them.
        *_macos_system_rules(writable_roots),
        "(allow file-read-metadata)",
        # dyld reads the root directory at launch and aborts the child if denied.
        '(allow file-read-data (literal "/"))',
        # Pseudo-devices only; the rest of /dev (other sessions' ttys, disks) stays denied.
        '(allow file-read* file-write* (literal "/dev/null") (literal "/dev/zero") (literal "/dev/random")'
        ' (literal "/dev/urandom") (literal "/dev/tty") (literal "/dev/dtracehelper"))',
        '(allow file-ioctl (literal "/dev/tty") (literal "/dev/dtracehelper"))',
        '(allow file-read* (subpath "/dev/fd"))',
        # No shared /private/tmp: the account tmp root is granted with the writable roots.
        '(allow file-read* (subpath "/private/var/db"))',
        # The per-user darwin tree holds every account tmp root: deny it, keep dyld's cache dir.
        '(deny file-read* file-write* (subpath "/private/var/folders") (subpath "/var/folders"))',
        *(f"(allow file-read* (subpath {_sbpl(path)}))" for path in _darwin_user_cache_dirs()),
    ]
    for path in read_roots:
        lines.append(f"(allow file-read* (subpath {_sbpl(path)}))")
    for path in hidden_roots:
        lines.append(f"(deny file-read* file-write* (subpath {_sbpl(path)}))")
    for path in read_roots:
        if not any(_contains(root, path) and root != path for root in hidden_roots):
            continue
        lines.append(f"(allow file-read* (subpath {_sbpl(path)}))")
        for root in hidden_roots:
            if _contains(path, root) and root != path:
                lines.append(f"(deny file-read* file-write* (subpath {_sbpl(root)}))")
    for path in account_read_roots:
        lines.append(f"(allow file-read* (subpath {_sbpl(path)}))")
    for path in writable_roots:
        lines.append(f"(allow file-read* file-write* (subpath {_sbpl(path)}))")
    # file-write* covers symlinks; deny last (later rules win), matching Landlock's held MAKE_SYM.
    lines.append("(deny file-write-create (vnode-type SYMLINK))")
    return "\n".join(lines) + "\n"


def _macos_confinement(sandbox_site_dir: str) -> Optional[Confinement]:
    sandbox_exec = shutil.which("sandbox-exec")
    if not sandbox_exec:
        return None
    from core.inference.tools import shared_sandbox_root
    from utils.project_workspace_settings import owner_project_workspaces_roots
    from utils.paths.storage_roots import (
        shared_project_workspaces_root,
        shared_tmp_root,
        studio_root,
    )

    read_roots = _existing(
        (
            *_MACOS_READ_ROOTS,
            *_interpreter_roots(),
            sandbox_site_dir,
        )
    )
    writable_roots = _writable_roots()
    # Seatbelt rules can name absent paths: a volume may return while the child lives.
    owner_project_roots = [os.path.realpath(root) for root in owner_project_workspaces_roots()]
    hidden_roots = _with_shared_bases(
        _existing((str(studio_root()), str(shared_tmp_root()), os.path.expanduser("~"))),
        (
            shared_sandbox_root(),
            shared_project_workspaces_root(),
            *owner_project_roots,
            *_hf_cache_roots(),
        ),
    )
    # A home-directory deny is followed by narrower interpreter read grants. Keep
    # owner project locations inside those grants so the profile can deny them again.
    hidden_roots = list(
        dict.fromkeys(
            (
                *hidden_roots,
                *(
                    root
                    for root in owner_project_roots
                    if any(_contains(read, root) for read in read_roots)
                ),
            )
        )
    )
    profile = macos_profile(
        read_roots = read_roots,
        hidden_roots = hidden_roots,
        account_read_roots = _readable_account_roots(),
        writable_roots = writable_roots,
    )
    return Confinement(mechanism = "sandbox-exec", wrapper = (sandbox_exec, "-p", profile))


def account_confinement(sandbox_site_dir: str) -> Optional[Confinement]:
    """Confinement for the account's next tool child; ``None`` for owner, raises on bad host."""
    if is_owner_context():
        return None
    confinement = None
    if sys.platform == "linux":
        confinement = _linux_confinement(sandbox_site_dir)
    elif sys.platform == "darwin":
        confinement = _macos_confinement(sandbox_site_dir)
    if confinement is not None:
        return confinement
    if unconfined_tools_allowed():
        return Confinement(mechanism = "unconfined-by-owner")
    raise ToolConfinementUnavailable(refusal_message())
