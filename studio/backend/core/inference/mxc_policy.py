# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Trusted policy construction for the Windows MXC Studio profile."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import ntpath
import os
from pathlib import Path
import re
import shutil
import site
import subprocess
import sys
import unicodedata
import uuid

from . import os_sandbox
from . import mxc_read_grants
from . import mxc_runtime
from .mxc_runtime import MXC_SCHEMA_VERSION

logger = logging.getLogger(__name__)

MAX_ENVIRONMENT_ENTRIES = 512
DACL_FALLBACK_ENV = "UNSLOTH_MXC_ALLOW_DACL_FALLBACK"
_WSL_TERMINAL_MARKERS = ("\\system32\\bash.exe", "\\windowsapps\\bash.exe")
# CreateProcessW's lpCommandLine bound, in UTF-16 units; cmd itself stops at 8191 characters of payload.
MAX_COMMAND_LINE = 32767
_CMD_NAMES = {"cmd", "cmd.exe"}
_CMD_SWITCHES = {"/d", "/s"}
_DRIVE_ROOT = re.compile(r"[A-Za-z]:\\\Z")


def _studio_ui_policy() -> dict:
    return {
        "ui": {
            "disable": False,
            "clipboard": "none",
            "injection": False,
        },
        "processContainer": {
            "ui": {
                "isolation": "container",
                "desktopSystemControl": False,
                "systemSettings": "none",
                "ime": False,
            }
        },
    }


class MxcPolicyError(RuntimeError):
    pass


def dacl_fallback_enabled() -> bool:
    """Opt-in to the AppContainer tier (temporarily adds ACEs); always off on MXC 1.1.0, which has none."""
    if not mxc_runtime.selected_pin().has_host_prep:
        return False
    if DACL_FALLBACK_ENV in os.environ:
        return os.environ[DACL_FALLBACK_ENV].strip() == "1"
    try:
        from utils.mxc_isolation_settings import dacl_fallback_setting
        return dacl_fallback_setting()
    except Exception:  # noqa: BLE001 - outside the backend (installer, probe child) there is no setting
        return False


def _appcontainer_local_appdata(workdir: str) -> str:
    """Launch LOCALAPPDATA root so AppContainer's rewritten TEMP matches the created profile.

    Windows rewrites the child's TEMP/TMP to ``%LOCALAPPDATA%\\Packages\\<id>\\AC\\Temp`` from the
    launch environment, but creates the package under the user's real LocalAppData. A workdir
    override made TEMP point at a folder that never existed (#23646). Fall back to *workdir* only
    when the host profile root is missing, so the MXC validator still receives a value.
    """
    host = os.environ.get("LOCALAPPDATA")
    if host:
        try:
            if os.path.isdir(host):
                return os.path.realpath(host)
        except OSError:
            pass
    return workdir


def _reject_grants_over_dacl_journal(grants: list[str]) -> None:
    # A workload that can write the journal chooses which ACLs wxc-exec rewrites on recovery.
    journal = os.path.normcase(os.path.realpath(mxc_runtime.dacl_state_path()))
    for grant in grants:
        root = os.path.normcase(grant).rstrip("\\/")
        if journal == root or journal.startswith(root + os.sep):
            raise MxcPolicyError(f"an MXC grant would expose the DACL restore journal: {grant}")


def _object_identity(path: str, *, directory: bool) -> dict[str, int]:
    """Read stable volume/file identity without following the final reparse point."""
    if os.name != "nt":
        metadata = os.stat(path, follow_symlinks = False)
        return {"volumeSerialNumber": metadata.st_dev, "fileId": metadata.st_ino}
    import ctypes
    from ctypes import wintypes

    class FileInformation(ctypes.Structure):
        _fields_ = [
            ("dwFileAttributes", wintypes.DWORD),
            ("ftCreationTime", wintypes.FILETIME),
            ("ftLastAccessTime", wintypes.FILETIME),
            ("ftLastWriteTime", wintypes.FILETIME),
            ("dwVolumeSerialNumber", wintypes.DWORD),
            ("nFileSizeHigh", wintypes.DWORD),
            ("nFileSizeLow", wintypes.DWORD),
            ("nNumberOfLinks", wintypes.DWORD),
            ("nFileIndexHigh", wintypes.DWORD),
            ("nFileIndexLow", wintypes.DWORD),
        ]

    create_file = ctypes.windll.kernel32.CreateFileW
    create_file.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create_file.restype = wintypes.HANDLE
    flags = 0x00200000 | (0x02000000 if directory else 0)
    handle = create_file(path, 0x80, 0x1 | 0x2, None, 3, flags, None)
    invalid = ctypes.c_void_p(-1).value
    if handle in (None, invalid):
        raise MxcPolicyError(f"could not open the MXC policy object identity: {path}")
    try:
        information = FileInformation()
        if not ctypes.windll.kernel32.GetFileInformationByHandle(handle, ctypes.byref(information)):
            raise MxcPolicyError(f"could not read the MXC policy object identity: {path}")
        if information.dwFileAttributes & 0x400:
            raise MxcPolicyError(f"MXC policy objects may not be reparse points: {path}")
        return {
            "volumeSerialNumber": int(information.dwVolumeSerialNumber),
            "fileId": (int(information.nFileIndexHigh) << 32) | int(information.nFileIndexLow),
        }
    finally:
        close_handle = ctypes.windll.kernel32.CloseHandle
        close_handle.argtypes = [wintypes.HANDLE]
        close_handle.restype = wintypes.BOOL
        close_handle(handle)


def _long_path(path: str) -> str:
    """Expand 8.3 components (RUNNER~1); realpath already returns the long form."""
    if os.name != "nt":
        return path
    import ctypes
    from ctypes import wintypes

    get_long_path = ctypes.windll.kernel32.GetLongPathNameW
    get_long_path.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD]
    get_long_path.restype = wintypes.DWORD
    size = get_long_path(path, None, 0)
    if not size:
        return path
    buffer = ctypes.create_unicode_buffer(size)
    if not get_long_path(path, buffer, size):
        return path
    return buffer.value


def _is_reparse(path: str) -> bool:
    try:
        return bool(os.lstat(path).st_file_attributes & 0x400)
    except (AttributeError, OSError):
        return os.path.islink(path)


def _safe_canonical_path(path: str, *, directory: bool) -> str:
    absolute = os.path.abspath(path)
    if absolute.startswith(("\\\\", "\\?\\", "\\.\\")):
        raise MxcPolicyError(
            f"UNC and device namespace paths are not supported by the MXC profile: {absolute}"
        )
    _, tail = os.path.splitdrive(absolute)
    if ":" in tail:
        raise MxcPolicyError(f"alternate data stream paths are not supported: {absolute}")
    if unicodedata.normalize("NFC", absolute) != absolute:
        raise MxcPolicyError(f"non-canonical Unicode paths are not supported: {absolute}")
    if directory and not os.path.isdir(absolute):
        raise MxcPolicyError(f"required MXC policy directory is unavailable: {absolute}")
    if not directory and not os.path.isfile(absolute):
        raise MxcPolicyError(f"required MXC runtime is unavailable: {absolute}")
    canonical = os.path.realpath(absolute)
    if os.path.normcase(canonical) != os.path.normcase(_long_path(absolute)):
        raise MxcPolicyError(f"MXC policy paths may not traverse a reparse point: {absolute}")
    current = Path(absolute)
    for candidate in (current, *current.parents):
        if _is_reparse(str(candidate)):
            raise MxcPolicyError(f"MXC policy paths may not contain a reparse point: {candidate}")
    return canonical


def _scan_workdir(workdir: str, *, required: bool) -> tuple[str, ...]:
    """Reparse points and outside hard links refuse; an overrun budget degrades `auto` only."""
    try:
        limitations = os_sandbox.scan_workdir_for_host_channels(workdir)
    except os_sandbox.WorkdirUnsafeError as exc:
        raise MxcPolicyError(str(exc)) from exc
    if required and os_sandbox.WORKDIR_SCAN_INCOMPLETE in limitations:
        raise MxcPolicyError(
            "the session workdir is too large to check for host channels, "
            "so this call needs the user's approval. Call the tool again to ask for it."
        )
    return limitations


def _trusted_terminal_path_dirs(plan) -> list[str]:
    """PATH entries under Program Files (admin-writable only): the Git userland tools.py adds for bash."""
    if plan.execution_kind != "terminal":
        return []
    from .tools import _is_trusted_windows_program_dir

    result: list[str] = []
    for entry in (plan.env.get("PATH") or "").split(os.pathsep):
        if not (entry and os.path.isabs(entry) and _is_trusted_windows_program_dir(entry)):
            continue
        if not os.path.isdir(entry):
            continue
        # Skipped, not fatal: one third-party link on PATH (Java 8's java8path, #13656) failed every Terminal launch.
        try:
            result.append(_safe_canonical_path(entry, directory = True))
        except MxcPolicyError as exc:
            logger.info("Not granting a Terminal PATH entry to the MXC profile: %s", exc)
    return result


def _runtime_read_roots(executable: str, extra: list[str] = ()) -> list[str]:
    # Resolve base_prefix first: uv junction can be retargeted on upgrade. Never broaden grants to the profile or drive root; reject reparse points in inputs
    base_prefix = os.path.realpath(sys.base_prefix)
    roots = [os.path.dirname(os.path.abspath(executable)), sys.prefix, base_prefix, *extra]
    roots.extend(site.getsitepackages())
    roots.append(str(Path(__file__).with_name("sandbox_site")))
    system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
    if system_root:
        roots.append(system_root)
    result: list[str] = []
    seen: set[str] = set()
    for root in roots:
        if not root:
            continue
        # sys.prefix is also site.getsitepackages()[0] on Windows; other spellings keep their checks.
        if root in seen:
            continue
        seen.add(root)
        if not os.path.isdir(root):
            continue
        canonical = _safe_canonical_path(root, directory = True)
        drive, tail = os.path.splitdrive(canonical)
        if not tail.strip("\\/"):
            raise MxcPolicyError(f"volume-root MXC grant is forbidden: {canonical}")
        result.append(canonical)
    return _without_nested(result)


def _without_nested(roots: list[str]) -> list[str]:
    """Drop grants inside another, first spelling wins: on the DACL tier each re-walks its tree."""
    return [
        root
        for index, root in enumerate(roots)
        if not any(
            _within(root, other) and (not _within(other, root) or other_index < index)
            for other_index, other in enumerate(roots)
            if other_index != index
        )
    ]


def _within(path: str, root: str) -> bool:
    folded, base = os.path.normcase(path), os.path.normcase(root).rstrip("\\/")
    return folded == base or folded.startswith(base + os.sep)


def _model_read_roots(workdir: str, granted: list[str]) -> list[str]:
    """Registered model folders and editable package sources, read-only as on Linux and macOS; one that cannot be granted is skipped."""
    covered = [workdir, *granted]
    result: list[str] = []
    candidates = [("model folder", root) for root in os_sandbox.model_library_roots()]
    # Directories only: a single-module editable install is a file, which the profile does not grant.
    candidates += [
        ("editable package", root)
        for root in os_sandbox.editable_source_roots()
        if os.path.isdir(root)
    ]
    for what, root in candidates:
        try:
            canonical = _safe_canonical_path(root, directory = True)
        except MxcPolicyError as exc:
            logger.info("Not granting a %s to the MXC profile: %s", what, exc)
            continue
        if any(_within(canonical, value) for value in covered):
            continue
        covered.append(canonical)
        result.append(canonical)
    return result


def _approved_grant_problem(folder: str) -> str | None:
    """Why an approved folder may not join this launch's grants, or None. MXC grants are inherited folder grants."""
    from storage.studio_db import is_denied_system_path

    if is_denied_system_path(folder):
        return "a denied system path"
    if os_sandbox.overlaps_studio_state(folder):
        return "it overlaps Studio state"
    journal = os.path.realpath(mxc_runtime.dacl_state_path())
    if _within(journal, folder):
        return "it contains the DACL restore journal"
    # Bounded scan first, so the unbounded walk below only sees small trees.
    if os_sandbox._holds_a_nested_credential(folder):
        return "it holds a credential, a link out, or too many entries to check"
    return mxc_read_grants.ineligible_reason(folder, deep = True)


def _approved_grants(paths) -> list[str]:
    result: list[str] = []
    for path in paths or ():
        if not isinstance(path, str) or not path or not os.path.isabs(path):
            continue
        try:
            if os.path.isdir(path):
                folder = _safe_canonical_path(path, directory = True)
            else:
                # A file grant becomes its parent folder, which must pass the same checks.
                _safe_canonical_path(path, directory = False)
                folder = _safe_canonical_path(os.path.dirname(path), directory = True)
        except (MxcPolicyError, OSError) as exc:
            logger.info("Not granting an approved path to the MXC profile: %s", exc)
            continue
        problem = _approved_grant_problem(folder)
        if problem:
            logger.info("Not granting approved %s to the MXC profile: %s", folder, problem)
            continue
        result.append(folder)
    return _without_nested(list(dict.fromkeys(result)))


def is_cmd_argv(argv) -> bool:
    """``cmd [/d] [/s] /c <payload>``: the Terminal shape whose payload must reach cmd unescaped."""
    if len(argv) < 3 or not all(isinstance(part, str) for part in argv):
        return False
    if ntpath.basename(argv[0]).casefold() not in _CMD_NAMES or argv[-2].casefold() != "/c":
        return False
    switches = [part.casefold() for part in argv[1:-2]]
    return len(set(switches)) == len(switches) and set(switches) <= _CMD_SWITCHES


def cmd_command_line(cmd_path: str, payload: str) -> str:
    """Quotes for cmd: /s strips only the outer pair, and list2cmdline escapes break paths, so a denied read looks like a command that never ran"""
    if "\0" in payload:
        raise MxcPolicyError("the Terminal command contains a NUL character")
    if "\n" in payload or "\r" in payload:
        raise MxcPolicyError(
            "cmd runs only the first line of a multi-line command; send one command per call"
        )
    command_line = f'"{cmd_path}" /d /s /c "{payload}"'
    if len(command_line) > MAX_COMMAND_LINE:
        raise MxcPolicyError("the Terminal command exceeds the Windows command-line limit")
    return command_line


def host_spawn_args(argv):
    """What Popen gets for an unisolated launch: a cmd Terminal keeps cmd's own quoting there too."""
    if not is_cmd_argv(argv):
        return argv
    try:
        return cmd_command_line(_system_cmd(), argv[-1])
    except MxcPolicyError:
        return argv  # a multi-line or oversized command keeps today's argv behaviour on the host


def _system_cmd() -> str:
    """System32's cmd.exe. COMSPEC is caller-controlled, so it is never consulted."""
    try:
        import ctypes

        buffer = ctypes.create_unicode_buffer(260)
        size = ctypes.windll.kernel32.GetSystemDirectoryW(buffer, len(buffer))
        if 0 < size < len(buffer):
            return os.path.join(buffer.value, "cmd.exe")
    except (AttributeError, OSError):
        pass
    system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or "C:\\Windows"
    return ntpath.join(system_root, "System32", "cmd.exe")


def _checked_cwd_alias(cwd_alias: str, workdir_identity: dict[str, int]) -> str:
    """A drive letter defined to name the workdir: stock git cannot resolve a nested cwd inside the container."""
    if not isinstance(cwd_alias, str) or not _DRIVE_ROOT.match(cwd_alias):
        raise MxcPolicyError(
            f"the MXC workdir alias must be a drive root such as Z:\\: {cwd_alias!r}"
        )
    try:
        identity = _object_identity(cwd_alias, directory = True)
    except OSError as exc:
        raise MxcPolicyError(f"the MXC workdir alias cannot be opened: {cwd_alias}") from exc
    if identity != workdir_identity:
        raise MxcPolicyError(
            f"the MXC workdir alias does not name the session workdir: {cwd_alias}"
        )
    return cwd_alias


def _selected_runtime(plan) -> str:
    executable = plan.argv[0]
    if plan.execution_kind == "terminal" and is_cmd_argv(plan.argv):
        selected = _system_cmd()
    elif os.path.isabs(executable):
        selected = executable
    elif plan.execution_kind == "terminal":
        selected = shutil.which(executable, path = plan.env.get("PATH"))
        if selected is None and executable.casefold() in {"cmd", "cmd.exe"}:
            selected = os.environ.get("COMSPEC")
        if selected is None:
            raise MxcPolicyError(
                f"the selected terminal executable could not be resolved: {executable}"
            )
    else:
        raise MxcPolicyError("the selected Python executable must be absolute")
    canonical = _safe_canonical_path(selected, directory = False)
    lowered = canonical.replace("/", "\\").casefold()
    if plan.execution_kind == "terminal" and any(
        marker in lowered for marker in _WSL_TERMINAL_MARKERS
    ):
        raise MxcPolicyError(
            "the selected bash.exe is WSL-backed and is not covered by the Windows MXC profile"
        )
    return selected


def canonical_config_bytes(config: dict) -> bytes:
    """Serialize exactly the deterministic request sent to WXC."""
    return json.dumps(
        config,
        ensure_ascii = False,
        sort_keys = True,
        separators = (",", ":"),
    ).encode("utf-8")


def compute_policy_hash(config: dict) -> str:
    return policy_hash_of_bytes(canonical_config_bytes(config))


def policy_hash_of_bytes(config_bytes: bytes) -> str:
    """The policy hash of bytes canonical_config_bytes already produced."""
    return "sha256:" + hashlib.sha256(config_bytes).hexdigest()


def verify_launch_identities(request: dict) -> None:
    """Re-check the selected workload and workdir immediately before WXC dispatch."""
    if _object_identity(request["runtimePath"], directory = False) != request["runtimeIdentity"]:
        raise MxcPolicyError("the selected workload executable changed before WXC dispatch")
    if _object_identity(request["cwd"], directory = True) != request["workdirIdentity"]:
        raise MxcPolicyError("the MXC workdir changed before WXC dispatch")
    if request.get("cwdAlias") is not None:
        _checked_cwd_alias(request["cwdAlias"], request["workdirIdentity"])
    _safe_canonical_path(request["cwd"], directory = True)
    _scan_workdir(request["cwd"], required = request["requireCompleteScan"])
    for grant in request.get("approvedGrants") or ():
        # A folder swapped for a link after approval refuses the launch; it never runs on the host.
        if _safe_canonical_path(grant["path"], directory = True) != grant["path"]:
            raise MxcPolicyError(
                f"an approved MXC grant changed before WXC dispatch: {grant['path']}"
            )
        if _object_identity(grant["path"], directory = True) != grant["identity"]:
            raise MxcPolicyError(
                f"an approved MXC grant changed before WXC dispatch: {grant['path']}"
            )


def _with_session_packages(env: dict[str, str], workdir: str) -> dict[str, str]:
    """As on Linux and macOS: the interpreter is read-only in the container, so pip installs into the session."""
    packages = os.path.join(workdir, os_sandbox.SESSION_PACKAGES_RELPATH)

    def key(name: str) -> str:
        # Windows environment names are case-insensitive, and the inherited PATH is often spelled Path.
        return next((k for k in env if k.upper() == name), name)

    env[key("PIP_PREFIX")] = packages
    env[key("PIP_IGNORE_INSTALLED")] = "1"
    env[key("PYTHONNOUSERSITE")] = "1"
    # Appended, so an installed package or script cannot shadow the sandbox shim or a trusted command.
    for name, value in (
        ("PYTHONPATH", os.pathsep.join(os_sandbox.session_package_paths(packages))),
        ("PATH", os.path.join(packages, "Scripts")),
        ("PATH", os.path.join(packages, "bin")),
    ):
        name = key(name)
        env[name] = os.pathsep.join(part for part in (env.get(name, ""), value) if part)
    return env


def _egress_denied_cidrs() -> list[str]:
    from .providers import _METADATA_IPS
    from .sandbox_egress import _LOCAL_NAT64, _NAT64, _THIS_NETWORK

    ipv4 = [_THIS_NETWORK] + [
        ipaddress.ip_network(cidr) for cidr in ("169.254.0.0/16", "224.0.0.0/4", "240.0.0.0/4")
    ]
    ipv4 += [ipaddress.ip_network(ip) for ip in _METADATA_IPS if ip.version == 4]
    ipv4 = list(ipaddress.collapse_addresses(ipv4))
    ipv6 = [_LOCAL_NAT64] + [
        ipaddress.ip_network(cidr) for cidr in ("::/128", "fe80::/10", "ff00::/8")
    ]
    ipv6 += [ipaddress.ip_network(ip) for ip in _METADATA_IPS if ip.version == 6]
    for network in ipv4:
        address = int(network.network_address)
        ipv6.append(
            ipaddress.ip_network((int(_NAT64.network_address) | address, 96 + network.prefixlen))
        )
        ipv6.append(
            ipaddress.ip_network(((0x2002 << 112) | (address << 80), 16 + network.prefixlen))
        )
    return [str(network) for network in (*ipv4, *ipaddress.collapse_addresses(ipv6))]


def _egress_rules(plan) -> dict:
    if not getattr(plan, "egress_proxy", False):
        return {}
    if not getattr(plan, "egress_rules_probe", False):
        from . import mxc_probe

        # The fallback tiers refuse a policy with egress rules, and wxc-exec does not report the tier.
        cancel_event = plan.cancel_event
        available, _ = mxc_probe.probe(
            plan.argv[0],
            execution_kind = "terminal",
            cancel_event = cancel_event,
            egress_rules = True,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise MxcPolicyError("execution cancelled during MXC egress qualification")
        if not available:
            return {}
    return {"deny": [{"to": [{"cidr": cidr} for cidr in _egress_denied_cidrs()]}]}


def _download_rc_dir() -> str:
    directory = mxc_runtime._studio_root() / "mxc-runtime" / "download-rc"
    directory.mkdir(parents = True, exist_ok = True)
    # MXC filters addresses. curl can restrict redirect schemes, and GNU Wget can only cap the count.
    files = (
        (".curlrc", 'proto = "=http,https"\nproto-redir = "=http,https"\n'),
        ("wgetrc", "netrc = off\nmax_redirect = 0\n"),
    )
    for name, text in files:
        path = directory / name
        try:
            current = path.read_text(encoding = "utf-8")
        except OSError:
            current = None
        if current != text:
            staged = directory / f"{name}.{uuid.uuid4().hex}"
            staged.write_text(text, encoding = "utf-8")
            os.replace(staged, path)
    return _safe_canonical_path(str(directory), directory = True)


def build_launch_request(
    plan,
    *,
    run_id: str | None = None,
    cwd_alias: str | None = None,
) -> dict:
    if sys.platform != "win32":
        raise MxcPolicyError("MXC policy construction is Windows-only")
    if plan.execution_kind not in {"python", "terminal"}:
        raise MxcPolicyError("the MXC profile requires a trusted Python or Terminal launch plan")
    if not plan.argv:
        raise MxcPolicyError("the MXC launch argv is empty")
    if len(plan.env) > MAX_ENVIRONMENT_ENTRIES:
        raise MxcPolicyError("the sanitized environment exceeds the MXC policy bound")
    if any(not isinstance(k, str) or not k or "=" in k for k in plan.env):
        raise MxcPolicyError("the sanitized environment contains an invalid variable name")

    required = getattr(plan, "requested_mode", None) == "required"
    workdir = _safe_canonical_path(plan.workdir, directory = True)
    limitations = _scan_workdir(workdir, required = required)
    selected_runtime = _selected_runtime(plan)
    runtime_roots = _runtime_read_roots(selected_runtime, _trusted_terminal_path_dirs(plan))
    readonly = _without_nested(runtime_roots + _model_read_roots(workdir, runtime_roots))
    egress_rules = _egress_rules(plan)
    rc_dir = _download_rc_dir() if egress_rules else None
    if rc_dir:
        readonly = _without_nested(readonly + [rc_dir])
    # User-approved paths for this launch only: per-launch grants like the workdir's, never the persistent cache.
    approved_write = [
        path
        for path in _approved_grants(getattr(plan, "approved_write_paths", ()))
        if not _within(path, workdir)
    ]
    private_temp_dir = getattr(plan, "private_temp_dir", None)
    private_temp = (
        [_safe_canonical_path(private_temp_dir, directory = True)]
        if private_temp_dir is not None
        else []
    )
    readwrite = [workdir, *approved_write, *private_temp]
    approved_read = [
        path
        for path in _approved_grants(getattr(plan, "approved_read_paths", ()))
        if not any(_within(path, root) for root in readwrite)
    ]
    if approved_read:
        readonly = _without_nested(readonly + approved_read)
    _reject_grants_over_dacl_journal([*readwrite, *readonly])
    # Tier 3 walks every readonly tree per launch, so a one-time grant skips it. Read fresh: a grant on a stale cached on would outlive another process opt-out
    mxc_read_grants.refresh_saved_switches()
    if dacl_fallback_enabled():
        mxc_read_grants.ensure(runtime_roots)
    else:
        mxc_read_grants.revoke_recorded()
    execution_argv = list(plan.argv)
    execution_argv[0] = selected_runtime
    if plan.execution_kind == "terminal" and is_cmd_argv(plan.argv):
        command_line = cmd_command_line(selected_runtime, plan.argv[-1])
    else:
        command_line = subprocess.list2cmdline(execution_argv)
    workdir_identity = _object_identity(workdir, directory = True)
    if cwd_alias is not None:
        cwd_alias = _checked_cwd_alias(cwd_alias, workdir_identity)
    run_id = run_id or uuid.uuid4().hex
    workload_env = dict(plan.env)
    # Downloads use the tool binaries on the isolated PATH, with no session-installed executables.
    if not rc_dir:
        workload_env = _with_session_packages(workload_env, workdir)
    # MXC ProcessContainer validator requires LOCALAPPDATA. AppContainer launch rewrites TEMP/TMP to
    # %LOCALAPPDATA%\Packages\<id>\AC\Temp using this value as the root, while CreateAppContainerProfile
    # still creates the package under the user's real LocalAppData. Pointing LOCALAPPDATA at the sandbox
    # workdir made TEMP name a path that was never created, so uv's Windows trampoline printed
    # "warning: Failed to set cwd to temp dir" on every Python tool call (#23646). Prefer the host
    # LocalAppData so the rewritten TEMP matches the profile; Windows then sets the child's
    # LOCALAPPDATA to the package AC folder itself, and MXC grants keep the rest of the host profile closed.
    workload_env.setdefault("LOCALAPPDATA", _appcontainer_local_appdata(workdir))
    if rc_dir:
        wgetrc = os.path.join(rc_dir, "wgetrc")
        workload_env.update(
            CURL_HOME = rc_dir,
            WGETRC = wgetrc,
            SYSTEM_WGETRC = wgetrc,
            # cmd would otherwise run a curl.bat the workload left in the current directory.
            NoDefaultCurrentDirectoryInExePath = "1",
        )
    ui_policy = _studio_ui_policy()
    config = {
        "version": MXC_SCHEMA_VERSION,
        "containerId": f"unsloth-{run_id}",
        "containment": "processcontainer",
        "lifecycle": {"destroyOnExit": True, "preservePolicy": False},
        "process": {
            "commandLine": command_line,
            # Grants, scans and identities stay on the canonical workdir; only the workload starts in the alias.
            "cwd": cwd_alias or workdir,
            "env": [f"{key}={value}" for key, value in sorted(workload_env.items())],
            "timeout": 0
            if plan.timeout_seconds is None
            else max(1, int(plan.timeout_seconds * 1000)),
        },
        "filesystem": {
            "readwritePaths": readwrite,
            "readonlyPaths": readonly,
            "deniedPaths": [],
        },
        # 0.8.0 blocked host loopback too, and "deny" is the only value the DACL tier accepts.
        "network": {
            "egress": {"default": "allow", **egress_rules},
            "ingress": {"default": "allow", "hostLoopback": "deny"},
        },
        "processContainer": {
            "leastPrivilege": False,
            "capabilities": ["internetClient", "privateNetworkClientServer"],
            "ui": ui_policy["processContainer"]["ui"],
        },
        "ui": ui_policy["ui"],
        "fallback": {"allowDaclMutation": dacl_fallback_enabled()},
    }
    config_bytes = canonical_config_bytes(config)
    request = {
        "runtimePath": os.path.realpath(selected_runtime),
        "runtimeIdentity": _object_identity(selected_runtime, directory = False),
        "cwd": workdir,
        "workdirIdentity": workdir_identity,
        "cwdAlias": cwd_alias,
        "config": config,
        "configBytes": config_bytes,
        "policyHash": policy_hash_of_bytes(config_bytes),
        "requireCompleteScan": required,
        "egressRules": bool(egress_rules),
        "launchLimitations": limitations,
        "approvedGrants": [
            {"path": path, "identity": _object_identity(path, directory = True)}
            for path in (*approved_write, *approved_read, *private_temp)
            if path in readwrite or path in readonly
        ],
    }
    return request
