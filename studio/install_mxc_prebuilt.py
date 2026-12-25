#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Install Microsoft's pinned MXC runtime for Studio on Windows: the one release this Windows runs, chosen from its OS facts (1.3.0 with the built-in container, else 1.0.1)."""

from __future__ import annotations

import argparse
import functools
import http.client
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Callable
import urllib.error
import urllib.request

_STUDIO_DIR = Path(__file__).resolve().parent
if str(_STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(_STUDIO_DIR))

from backend.core.inference import mxc_runtime  # noqa: E402
from prebuilt_core import (  # noqa: E402
    BusyInstallConflict,
    install_lock,
    install_lock_path,
    make_staging_dir,
    swap_into_place,
)


class MxcInstallError(RuntimeError):
    pass


def _verify_archive(archive: Path, pin: mxc_runtime.MxcPin) -> None:
    actual_size = archive.stat().st_size
    if actual_size != pin.archive_size:
        raise MxcInstallError(
            f"MXC {pin.version} release size mismatch: "
            f"expected {pin.archive_size}, got {actual_size}"
        )
    actual_digest = mxc_runtime._sha256_file(archive)
    if actual_digest != pin.archive_sha256:
        raise MxcInstallError(
            f"MXC {pin.version} release checksum mismatch: "
            f"expected {pin.archive_sha256}, got {actual_digest}"
        )


def _redacted(text: str, url: str) -> str:
    """Hide a registry's user:password (urllib echoes it in InvalidURL) without parsing the URL."""
    netloc = url.split("://", 1)[-1].split("/", 1)[0]
    if "@" not in netloc:
        return text
    userinfo = netloc.rsplit("@", 1)[0]
    for secret in sorted({userinfo, userinfo.partition(":")[2]} - {""}, key = len, reverse = True):
        text = text.replace(secret, "***")
    return text


# A mirror with the public registry behind it gets less time per socket operation: a mirror
# that drops packets must not stall setup for long before the fallback.
_MIRROR_TIMEOUT_S = 20
_PUBLIC_TIMEOUT_S = 60
_RETRY_PAUSE_S = 2
_BUSY_DELAYS_S = (0.5, 1, 2, 4)


def _download(destination: Path, url: str, size: int, timeout: float) -> None:
    request = urllib.request.Request(url, headers = {"User-Agent": "unsloth-studio-mxc-prebuilt"})
    with urllib.request.urlopen(request, timeout = timeout) as response:
        announced = response.headers.get("Content-Length")
        if announced is not None and announced.strip() != str(size):
            raise MxcInstallError(f"served {announced} bytes, expected {size}")
        with destination.open("wb") as out:
            # One byte past the pin is enough to reject an oversized body without reading it all.
            remaining = size + 1
            while remaining and (chunk := response.read(min(1024 * 1024, remaining))):
                out.write(chunk)
                remaining -= len(chunk)
            out.flush()
            os.fsync(out.fileno())


def _worth_another_try(exc: Exception) -> bool:
    """Not a stalled source: that already took its full time."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500 or exc.code == 429
    reason = getattr(exc, "reason", None)
    return not isinstance(exc, (TimeoutError, ValueError)) and not isinstance(reason, TimeoutError)


def _download_verified(destination: Path, pin: mxc_runtime.MxcPin) -> None:
    failures = {}
    urls = pin.urls
    for attempt in range(2):
        again = []
        for url in urls:
            mirror = not url.startswith(mxc_runtime.PUBLIC_NPM_REGISTRIES)
            timeout = _MIRROR_TIMEOUT_S if mirror else _PUBLIC_TIMEOUT_S
            try:
                _download(destination, url, pin.archive_size, timeout)
                _when_released(lambda: _verify_archive(destination, pin))
                return
            # ValueError / HTTPException: malformed registry URL (no scheme, bad port).
            except (OSError, ValueError, http.client.HTTPException, MxcInstallError) as exc:
                _when_released(lambda: destination.unlink(missing_ok = True))
                failures[url] = _redacted(f"{url.split('@microsoft/')[0]}: {exc}", url)
                if _worth_another_try(exc):
                    again.append(url)
        if not again:
            break
        urls = again
        if attempt == 0:
            time.sleep(_RETRY_PAUSE_S)
    raise MxcInstallError(
        f"could not download the pinned Microsoft MXC package: {'; '.join(failures.values())}"
    )


def _approved_members(pin: mxc_runtime.MxcPin) -> dict[str, tuple[str, int]]:
    exec_member, exec_size, _ = mxc_runtime.artifact("exec", pin)
    members = {exec_member: ("wxc-exec.exe", exec_size)}
    if pin.has_host_prep:
        prep_member, prep_size, _ = mxc_runtime.artifact("prep", pin)
        members[prep_member] = ("wxc-host-prep.exe", prep_size)
    if (mxc_runtime._expected_architecture(), "ffi") in pin.artifacts:
        ffi_member, ffi_size, _ = mxc_runtime.artifact("ffi", pin)
        members[ffi_member] = ("mxc_ffi.dll", ffi_size)
    return members


def _validate_install(install_dir: Path, pin: mxc_runtime.MxcPin) -> None:
    mxc_runtime._validate_runtime(install_dir, pin)
    if pin.has_host_prep:
        mxc_runtime._validate_host_prep(install_dir, pin)
    if (mxc_runtime._expected_architecture(), "ffi") in pin.artifacts:
        mxc_runtime._validate_artifact(install_dir, "mxc_ffi.dll", "ffi", pin)


def _already_installed(install_dir: Path, pin: mxc_runtime.MxcPin) -> bool:
    try:
        _when_released(lambda: _validate_install(install_dir, pin))
    except (BusyInstallConflict, mxc_runtime.MxcRuntimeUnavailable, OSError):
        # OSError: a folder an elevated run left unreadable (#24860) is replaced, not fatal.
        return False
    # A wxc-host-prep left beside a pin without one is an unapproved binary.
    return pin.has_host_prep or not (install_dir / "wxc-host-prep.exe").exists()


def _acl_blocks_inheritance(path: Path) -> bool:
    import ctypes
    from ctypes import wintypes
    try:
        advapi32 = ctypes.WinDLL("advapi32", use_last_error = True)
        needed = wintypes.DWORD()
        read = advapi32.GetFileSecurityW
        read.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        dacl = 0x4  # DACL_SECURITY_INFORMATION
        read(str(path), dacl, None, 0, ctypes.byref(needed))
        descriptor = ctypes.create_string_buffer(needed.value)
        if not needed.value or not read(str(path), dacl, descriptor, needed, ctypes.byref(needed)):
            return False
        control, revision = wintypes.WORD(), wintypes.DWORD()
        if not advapi32.GetSecurityDescriptorControl(
            descriptor, ctypes.byref(control), ctypes.byref(revision)
        ):
            return False
        return bool(control.value & 0x1000)  # SE_DACL_PROTECTED
    except (AttributeError, OSError):
        return False


def _share_with_the_user(install_dir: Path, pin: mxc_runtime.MxcPin) -> bool:
    if not _is_elevated() or not _acl_blocks_inheritance(install_dir):
        return False
    stage = make_staging_dir(install_dir.parent, f".{install_dir.name}-")
    try:
        for target, _size in _approved_members(pin).values():
            shutil.copyfile(install_dir / target, stage / target)
        _put_in_place(stage, install_dir, pin)
    except (OSError, BusyInstallConflict, mxc_runtime.MxcRuntimeUnavailable) as exc:
        # Not fatal: administrators can still use it, and the next install retries.
        print(f"[mxc-prebuilt] could not reset the runtime folder's permissions: {exc}")
        return False
    finally:
        shutil.rmtree(stage, ignore_errors = True)
    mxc_runtime.forget_verified_runtime()
    return True


def _replay_retiring_journal(install_dir: Path, incoming: mxc_runtime.MxcPin | None = None) -> None:
    journal = mxc_runtime.dacl_state_path()
    executable = install_dir / "wxc-exec.exe"
    last_chance = incoming is not None and not incoming.has_host_prep

    def unfinished(problem: str) -> None:
        if last_chance:
            raise MxcInstallError(
                f"{problem}; kept the current MXC runtime so it can restore the folder permissions its "
                f"journal ({journal}) lists before MXC {incoming.version}, which cannot, replaces it "
                f"(set {mxc_runtime.PIN_ENV}={mxc_runtime.LEGACY_PIN.version} to stay on it)"
            )
        print(f"[mxc-prebuilt] {problem}")

    try:
        if not any(journal.iterdir()):
            return
    except FileNotFoundError:
        return
    except OSError as exc:
        unfinished(f"the DACL journal could not be read: {exc}")
        return
    if not executable.is_file() or executable.is_symlink():
        return
    try:
        digest = mxc_runtime._sha256_file(executable)
    except (OSError, mxc_runtime.MxcRuntimeUnavailable) as exc:
        unfinished(f"the MXC runtime being replaced could not be read: {exc}")
        return
    known = set(mxc_runtime.RETIRED_DACL_EXEC_SHA256)
    known.update(
        sha256
        for (_architecture, kind), (
            _member,
            _size,
            sha256,
        ) in mxc_runtime.LEGACY_PIN.artifacts.items()
        if kind == "exec"
    )
    if digest not in known:
        return  # not a runtime Studio approved: nothing here may run it, and it could not replay anyway
    if _is_elevated():
        # The journal is user-writable and names the ACLs to rewrite: never replay it as administrator.
        unfinished(
            "the DACL journal is not replayed from an elevated installer; run it as yourself"
        )
        return
    guard = mxc_runtime._open_artifact_guard(executable)
    try:
        if mxc_runtime._sha256_file(executable) != digest:
            unfinished("the MXC runtime changed while its DACL journal was being replayed")
            return
        env = dict(os.environ, MXC_DACL_STATE_DIR = str(journal))
        try:
            completed = subprocess.run(
                [str(executable), "--probe"],
                stdin = subprocess.DEVNULL,
                capture_output = True,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                cwd = str(install_dir),
                env = env,
                timeout = mxc_runtime.DACL_RECOVERY_SECONDS,
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check = False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            unfinished(f"the DACL journal replay before the upgrade did not run: {exc}")
            return
        if not mxc_runtime.dacl_recovery_clean(completed):
            unfinished(
                "the DACL journal replay before the upgrade reported: "
                f"{(completed.stderr or '').strip()[-300:]}"
            )
        elif last_chance:
            # wxc-exec skips the entries of a run that is still alive and still reports no error.
            try:
                left = len(list(journal.glob("*.json")))
            except OSError:
                left = -1
            if left:
                unfinished(
                    "the DACL journal still lists entries after its replay (a sandboxed run may be active)"
                )
    finally:
        guard.close()


def _validate_archive_entries(
    bundle: tarfile.TarFile, pin: mxc_runtime.MxcPin
) -> dict[str, tarfile.TarInfo]:
    members = _approved_members(pin)
    seen: set[str] = set()
    approved: dict[str, list[tarfile.TarInfo]] = {name: [] for name in members}
    for entry in bundle.getmembers():
        name = entry.name
        path = PurePosixPath(name)
        if (
            not name
            or "\\" in name
            or path.is_absolute()
            or any(part in {"", ".", ".."} for part in path.parts)
        ):
            raise MxcInstallError("the Microsoft MXC archive contains an unsafe member path")
        folded = name.rstrip("/").casefold()
        if folded in seen:
            raise MxcInstallError("the Microsoft MXC archive contains a duplicate member")
        seen.add(folded)
        if not (entry.isfile() or entry.isdir()):
            raise MxcInstallError("the Microsoft MXC archive contains a link or special file")
        if name in approved:
            approved[name].append(entry)
    result: dict[str, tarfile.TarInfo] = {}
    for name, (target, size) in members.items():
        if len(approved[name]) != 1:
            raise MxcInstallError(
                f"the Microsoft MXC archive does not contain one approved {target}"
            )
        entry = approved[name][0]
        if not entry.isfile() or entry.size != size:
            raise MxcInstallError(
                f"the approved {target} archive member has an unexpected shape or size"
            )
        result[target] = entry
    return result


class NoBuiltinContainer(Exception):
    def __init__(self, tier: str | None) -> None:
        super().__init__(f"wxc-exec --probe tier: {tier}")
        self.tier = tier


class KeptCurrentRuntime(Exception):
    """No verdict on the primary candidate, so the working runtime already installed stays."""


def _when_released(step: Callable):
    """Runs ``step`` again for a few seconds while a virus scanner holds its files."""
    for delay in (*_BUSY_DELAYS_S, None):
        try:
            return step()
        except (BusyInstallConflict, mxc_runtime.MxcRuntimeBusy, PermissionError) as exc:
            if delay is None:
                raise BusyInstallConflict(str(exc)) from exc
            time.sleep(delay)


def _put_in_place(stage: Path, install_dir: Path, pin: mxc_runtime.MxcPin) -> None:
    def step() -> None:
        _validate_install(stage, pin)  # a scanner may have removed a file since the last check
        swap_into_place(stage, install_dir)

    _when_released(step)


def _require_builtin_container(
    root: Path,
    *,
    install_dir: Path | None = None,
    pin: mxc_runtime.MxcPin | None = None,
) -> None:
    """Raise NoBuiltinContainer when ``pin`` (default: the primary) at ``root`` reports another tier, or none.

    No verdict never demotes; it keeps another approved runtime at ``install_dir`` instead of replacing it unproven.
    """
    pin = pin or mxc_runtime.PRIMARY_PIN
    try:
        tier = _when_released(lambda: mxc_runtime.probe_tier(root, pin = pin))
    except (
        BusyInstallConflict,
        mxc_runtime.MxcRuntimeUnavailable,
        OSError,
        subprocess.SubprocessError,
    ) as exc:
        problem = f"MXC {pin.version} could not be probed: {exc}"
    else:
        if tier != "base-container":
            raise NoBuiltinContainer(tier)
        return
    if install_dir is not None and root != install_dir:
        for kept in mxc_runtime.PINS:
            if kept is not pin and _already_installed(install_dir, kept):
                raise KeptCurrentRuntime(
                    f"{problem}; kept the installed MXC {kept.version}, the next install tries again"
                )
    print(f"[mxc-prebuilt] {problem}; installing it", file = sys.stderr)


def _install_selected(
    install_dir: Path, pin: mxc_runtime.MxcPin
) -> tuple[bool, mxc_runtime.MxcPin]:
    """Install the one BaseContainer ``pin`` the selector chose, qualified by its own `wxc-exec --probe`.

    Only when that probe reports another tier does it fall back one step, to MXC 1.0.1 (AppContainer +
    DACL), and record that for this Windows release. The BaseContainer pins share one OS requirement,
    so no older one is tried. (changed, installed pin)."""
    qualify = functools.partial(_require_builtin_container, install_dir = install_dir, pin = pin)
    try:
        return install_mxc_release(install_dir, pin, qualify = qualify), pin
    except NoBuiltinContainer as exc:
        failure = exc
    legacy = mxc_runtime.LEGACY_PIN
    print(
        f"[mxc-prebuilt] this Windows cannot run MXC {pin.version} ({failure}); "
        f"installing MXC {legacy.version} for the fallback sandbox"
    )
    changed = install_mxc_release(install_dir, legacy)
    # Only once a runtime is in place: a failed fallback asks the newest pin again next time.
    mxc_runtime.record_probe_demotion(f"MXC {pin.version} {failure}")
    return changed, legacy


def install_mxc_release(
    install_dir: Path,
    pin: mxc_runtime.MxcPin | None = None,
    *,
    qualify: Callable[[Path], None] | None = None,
) -> bool:
    """Install ``pin``'s approved binaries; True only when files changed. ``qualify`` vets a candidate before the swap."""
    if sys.platform != "win32":
        raise MxcInstallError("the MXC runtime installer is Windows-only")
    mxc_runtime._expected_architecture()
    pin = pin or mxc_runtime.target_pin()

    install_dir = install_dir.expanduser().resolve()
    install_dir.parent.mkdir(parents = True, exist_ok = True)
    with install_lock(install_lock_path(install_dir)):
        if _already_installed(install_dir, pin):
            if qualify is not None:
                qualify(install_dir)
            return _share_with_the_user(install_dir, pin)

        stage = make_staging_dir(install_dir.parent, f".{install_dir.name}-")
        try:
            archive = stage / ".mxc-sdk.tgz"
            _download_verified(archive, pin)
            try:
                with _when_released(lambda: tarfile.open(archive, "r:gz")) as bundle:
                    for target, entry in _validate_archive_entries(bundle, pin).items():
                        # Never tar.extract: the member path is not trusted.
                        source = bundle.extractfile(entry)
                        if source is None:
                            raise MxcInstallError(f"the approved {target} member is unreadable")
                        with source, (stage / target).open("wb") as output:
                            shutil.copyfileobj(source, output, length = 1024 * 1024)
                            output.flush()
                            os.fsync(output.fileno())
            except (OSError, tarfile.TarError) as exc:
                raise MxcInstallError("the pinned Microsoft MXC archive is invalid") from exc
            _when_released(archive.unlink)
            _when_released(lambda: _validate_install(stage, pin))
            if qualify is not None:
                qualify(stage)
            if install_dir.is_dir():
                _replay_retiring_journal(install_dir, pin)
            _put_in_place(stage, install_dir, pin)
            mxc_runtime.forget_verified_runtime()
        finally:
            shutil.rmtree(stage, ignore_errors = True)
    return True


def _is_elevated() -> bool:
    import ctypes
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError):
        return False


def _run_elevated(executable: Path, arguments: list[str], directory: str) -> int:
    """UAC prompt via ShellExecuteExW("runas"): CreateProcess cannot start this exe unelevated."""
    import ctypes
    from ctypes import wintypes

    class ShellExecuteInfo(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("fMask", wintypes.ULONG),
            ("hwnd", wintypes.HWND),
            ("lpVerb", wintypes.LPCWSTR),
            ("lpFile", wintypes.LPCWSTR),
            ("lpParameters", wintypes.LPCWSTR),
            ("lpDirectory", wintypes.LPCWSTR),
            ("nShow", ctypes.c_int),
            ("hInstApp", wintypes.HINSTANCE),
            ("lpIDList", wintypes.LPVOID),
            ("lpClass", wintypes.LPCWSTR),
            ("hkeyClass", wintypes.HKEY),
            ("dwHotKey", wintypes.DWORD),
            ("hIconOrMonitor", wintypes.HANDLE),
            ("hProcess", wintypes.HANDLE),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    shell32 = ctypes.WinDLL("shell32", use_last_error = True)
    shell32.ShellExecuteExW.argtypes = [ctypes.POINTER(ShellExecuteInfo)]
    shell32.ShellExecuteExW.restype = wintypes.BOOL
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    info = ShellExecuteInfo()
    info.cbSize = ctypes.sizeof(ShellExecuteInfo)
    info.fMask = 0x40 | 0x100 | 0x400  # NOCLOSEPROCESS | NOASYNC | FLAG_NO_UI
    info.lpVerb = "runas"
    info.lpFile = str(executable)
    info.lpParameters = subprocess.list2cmdline(arguments)
    info.lpDirectory = directory
    info.nShow = 1  # its console shows the progress of a multi-minute run
    if not shell32.ShellExecuteExW(ctypes.byref(info)):
        error = ctypes.get_last_error()
        if error == 1223:
            raise MxcInstallError("the Windows administrator prompt was declined")
        raise MxcInstallError(
            f"could not start the elevated host preparation (Windows error {error})"
        )
    if not info.hProcess:
        raise MxcInstallError("wxc-host-prep started without a process handle")
    try:
        # INFINITE: killing prepare-system-drive mid-propagation leaves C:\ half re-ACLed.
        if kernel32.WaitForSingleObject(info.hProcess, 0xFFFFFFFF) != 0:
            raise MxcInstallError("could not wait for wxc-host-prep")
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code)):
            raise MxcInstallError("could not read the wxc-host-prep exit code")
        return int(code.value)
    finally:
        kernel32.CloseHandle(info.hProcess)


def _system_directory() -> str:
    """System32 from the API: SystemRoot is a user-settable variable, and this path runs elevated."""
    import ctypes

    buffer = ctypes.create_unicode_buffer(260)
    if not ctypes.windll.kernel32.GetSystemDirectoryW(buffer, 260):
        raise MxcInstallError("could not locate the Windows system directory")
    return buffer.value


def _host_prep_script(executable: Path, arguments: list[str]) -> str:
    """Elevated: copy the pinned exe into a fresh admin-only dir, re-hash it, run it from there.

    The install dir is user-writable, so running host-prep in place would let a planted DLL
    (it LoadLibrary's dbghelp.dll) execute as administrator.
    """

    def quote(value: str) -> str:
        return "'" + value.replace("'", "''") + "'"

    lines = (
        "$ErrorActionPreference = 'Stop'",
        # .NET only: cmdlets such as Get-FileHash fail to load when PSModulePath is pwsh 7's.
        # Known folder, not $env:ProgramData: user variables can shadow it.
        "$root = [Environment]::GetFolderPath('CommonApplicationData')",
        "$dir = [IO.Path]::Combine($root, 'unsloth-mxc-host-prep-' + [guid]::NewGuid().ToString('N'))",
        "if ([IO.Directory]::Exists($dir)) { exit 92 }",
        "$null = [IO.Directory]::CreateDirectory($dir)",
        "try {",
        "  $icacls = [IO.Path]::Combine([Environment]::SystemDirectory, 'icacls.exe')",
        "  $null = & $icacls $dir /inheritance:r /grant:r '*S-1-5-32-544:(OI)(CI)F' "
        "'*S-1-5-18:(OI)(CI)F'",
        "  if ($LASTEXITCODE -ne 0) { exit 90 }",
        # Anything planted before the ACL change stays: the dir must still be empty.
        "  if ([IO.Directory]::GetFileSystemEntries($dir).Length -ne 0) { exit 92 }",
        "  $exe = [IO.Path]::Combine($dir, 'wxc-host-prep.exe')",
        f"  [IO.File]::Copy({quote(str(executable))}, $exe)",
        "  $stream = [IO.File]::OpenRead($exe)",
        "  try { $digest = [Security.Cryptography.SHA256]::Create().ComputeHash($stream) } "
        "finally { $stream.Dispose() }",
        "  $hash = [BitConverter]::ToString($digest).Replace('-', '')",
        f"  if ($hash -ne '{mxc_runtime.artifact('prep')[2].upper()}') {{ exit 91 }}",
        f"  & $exe {' '.join(quote(value) for value in arguments)}",
        "  exit $LASTEXITCODE",
        "} finally {",
        "  try { [IO.Directory]::Delete($dir, $true) } catch { }",
        "}",
    )
    script = "".join(line.strip() + (" " if line.endswith("{") else "; ") for line in lines)
    # A double quote would be stripped by command-line parsing.
    if '"' in script:
        raise MxcInstallError("the host-prep path cannot be passed to PowerShell")
    return script.rstrip("; ")


_HOST_PREP_SCRIPT_ERRORS = {
    90: "could not restrict the host-prep staging directory to administrators",
    91: "the staged wxc-host-prep.exe does not match its pinned digest",
    92: "the host-prep staging directory was not empty after it was locked down",
}


def _run_host_prep(executable: Path, step: str) -> int:
    arguments = [step, "--quiet"] if step == "prepare-null-device" else [step]
    system = _system_directory()
    powershell = os.path.join(system, "WindowsPowerShell", "v1.0", "powershell.exe")
    # Inline text, never a script file: the elevated process must not read user-writable files.
    script = _host_prep_script(executable, arguments)
    launcher = ["-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script]
    print(f"[mxc-prebuilt] running wxc-host-prep {step}; this can take several minutes")
    if _is_elevated():
        code = subprocess.run(
            [powershell, *launcher],
            cwd = system,
            stdin = subprocess.DEVNULL,
            check = False,
        ).returncode
    else:
        code = _run_elevated(Path(powershell), launcher, system)
    if code in _HOST_PREP_SCRIPT_ERRORS:
        raise MxcInstallError(_HOST_PREP_SCRIPT_ERRORS[code])
    return code


def prepare_host(install_dir: Path) -> tuple[str, ...]:
    """Run the host preparation MXC's Tier 3 reports missing; both steps when it cannot tell."""
    if sys.platform != "win32":
        raise MxcInstallError("MXC host preparation is Windows-only")
    install_dir = install_dir.expanduser().resolve()
    steps = mxc_runtime.probe_host_prep_steps(
        package_root = install_dir, replay_journal = not _is_elevated()
    )
    if steps is None:
        steps = mxc_runtime.HOST_PREP_STEPS
    if not steps:
        return ()
    if not _is_elevated() and not mxc_runtime.host_prep_uac_allowed():
        command = subprocess.list2cmdline(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--prepare-host",
                "--install-dir",
                str(install_dir),
            ]
        )
        raise MxcInstallError(
            f"wxc-host-prep {', '.join(steps)} needs administrator rights, and Unsloth does not open an "
            f"administrator (UAC) prompt itself. Run this once in an administrator PowerShell: & {command}"
        )
    with mxc_runtime.acquire_host_prep(package_root = install_dir) as lease:
        for step in steps:
            code = _run_host_prep(lease.info.path, step)
            if code != 0:
                raise MxcInstallError(f"wxc-host-prep {step} failed with exit code {code}")
    return tuple(steps)


def _align_studio_home(install_dir: Path) -> None:
    """Keep the demotion marker and DACL journal beside ``install_dir`` (setup.ps1 also honours UNSLOTH_HOME)."""
    if install_dir.parent.name != "mxc-runtime":
        return
    if not (os.environ.get("UNSLOTH_STUDIO_HOME") or os.environ.get("STUDIO_HOME") or "").strip():
        os.environ["UNSLOTH_STUDIO_HOME"] = str(install_dir.parent.parent)


def _usable_install_dir(install_dir: Path) -> Path:
    usable = mxc_runtime.usable_package_root(install_dir)
    if usable != install_dir:
        print(f"[mxc-prebuilt] only administrators can read {install_dir}; using {usable}")
    return usable


def _drop_the_spare(install_dir: Path) -> None:
    """Remove the folder an unelevated install used while ``install_dir`` was closed to it."""
    spare = mxc_runtime.user_package_root(install_dir)
    if spare.is_dir() and not _acl_blocks_inheritance(install_dir):
        shutil.rmtree(spare, ignore_errors = True)


def _too_old_for_mxc() -> str | None:
    """Why this Windows cannot run MXC; None when it can, or when the build is unreadable."""
    release = mxc_runtime._windows_release()
    if release is None or release[1] >= mxc_runtime.MIN_WINDOWS_BUILD:
        return None
    return (
        f"{mxc_runtime._release_text(release)} cannot run Microsoft MXC, which needs build "
        f"{mxc_runtime.MIN_WINDOWS_BUILD} or newer"
    )


def _windows_update_note() -> str | None:
    """What brings the sandbox when only a Windows update is missing and the fallback sandbox is off."""
    try:
        from core.inference import mxc_policy, sandbox_setup_plan
        if mxc_policy.dacl_fallback_enabled():
            return None
        update = sandbox_setup_plan.windows_builtin_container_update()
    except Exception:  # noqa: BLE001 - a hint only; the runtime is installed either way
        return None
    if update is None:
        return None
    return f"Windows build {update[1]} or newer turns the sandbox on; this PC runs {update[0]}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--install-dir", type = Path)
    parser.add_argument(
        "--prepare-host",
        action = "store_true",
        help = "Run the elevated wxc-host-prep steps the opt-in DACL mode needs "
        "(prepare-null-device again after every reboot).",
    )
    args = parser.parse_args(argv)
    if args.install_dir is not None:
        # Before either branch: pin selection reads the marker and journal under the Studio home.
        _align_studio_home(args.install_dir.expanduser().resolve())
        args.install_dir = _usable_install_dir(args.install_dir.expanduser().resolve())
    if args.prepare_host:
        try:
            steps = prepare_host(args.install_dir or mxc_runtime._installed_package_root())
        except (MxcInstallError, mxc_runtime.MxcRuntimeUnavailable, OSError) as exc:
            print(f"[mxc-prebuilt] {exc}", file = sys.stderr)
            return 1
        print(
            f"[mxc-prebuilt] host prepared: {', '.join(steps)}"
            if steps
            else "[mxc-prebuilt] host already prepared"
        )
        return 0
    if args.install_dir is None:
        parser.error("--install-dir is required")
    install_dir = args.install_dir.expanduser().resolve()
    try:
        too_old = _too_old_for_mxc()
        if too_old:
            print(f"[mxc-prebuilt] skipped: {too_old}")
            return 0
        pin, reason = mxc_runtime.selection()
        print(f"[mxc-prebuilt] selected MXC {pin.version}: {reason}")
        if pin in mxc_runtime.BASE_CONTAINER_PINS and mxc_runtime.forced_pin() is None:
            changed, pin = _install_selected(install_dir, pin)
        else:
            changed = install_mxc_release(install_dir, pin)
    except KeptCurrentRuntime as exc:
        print(f"[mxc-prebuilt] {exc}")
        return 0
    except (BusyInstallConflict, mxc_runtime.MxcRuntimeBusy) as exc:
        print(
            "[mxc-prebuilt] the files are in use by a running Python or Terminal call or by a virus "
            f"scanner; try again in a minute: {exc}",
            file = sys.stderr,
        )
        return 3
    except (MxcInstallError, mxc_runtime.MxcRuntimeUnavailable, OSError) as exc:
        print(f"[mxc-prebuilt] {exc}", file = sys.stderr)
        return 1
    _drop_the_spare(install_dir)
    version = pin.version
    print(
        f"[mxc-prebuilt] MXC {version} installed and validated"
        if changed
        else f"[mxc-prebuilt] MXC {version} already matches"
    )
    note = None if pin in mxc_runtime.BASE_CONTAINER_PINS else _windows_update_note()
    if note:
        print(f"[mxc-prebuilt] windows update: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
