# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Stdlib only: the CLI imports it. Profile format per #21701 and #21878."""

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

PROFILE_ID = "00000000-0000-4000-8000-756e736c6f74"
KEY_NAME = "Claude Desktop"
# Studio serves its main model under any name; the picker needs a claude- one.
MODEL_NAME = "claude-unsloth"
# Claude's own instructions and tools, before any user text.
PROMPT_TOKENS = 23_000
CACHE_ENV = {
    "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    "CLAUDE_CODE_TOTAL_TOKENS_REMINDER": "off",
}
_PROFILE_FIXED = {
    # Forces 3p: a 1p choice in claude_desktop_config.json otherwise overrides appliedId.
    "deploymentMode": "3p",
    # Auto mode needs a server judge for each command, which a local model can't run; keep it off.
    "autoModeEnabled": False,
}
_BUNDLE = "com.anthropic.claudefordesktop"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_APP_BEHAVIOR_KEYS = {
    "disableAutoUpdates",
    "releaseChannel",
    "autoUpdaterEnforcementHours",
    "autoUpdaterIdleRestartHours",
    "installedUpdateEnforcementHours",
    "relaunchEnforcementHours",
    "configRecheckIntervalMinutes",
    "egressProxyUrl",
    "egressProxyPacUrl",
    "installedUpdateEnforcementEnabled",
    "updateViaUpdatesHost",
    "disableWslSessions",
    "claudeCodeProcessWrapperEnabled",
    "builtinBrowserClientCertificateHosts",
    "remoteFileDownloads",
    "organizationAnnouncement",
    "deploymentLogo",
    "disableConfigDeprecationWarnings",
    "sshHostProgramsPreinstalled",
}


def _local_app_data() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")


def root() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Claude-3p"
    if os.name == "nt":
        plain = _local_app_data() / "Claude-3p"
        packaged = _local_app_data() / "Packages/Claude_pzs8sxrjxfjjc/LocalCache/Local/Claude-3p"
        return packaged if packaged.is_dir() and not plain.is_dir() else plain
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "Claude-3p"


def _paths() -> tuple:
    library = root() / "configLibrary"
    return library / f"{PROFILE_ID}.json", library / "_meta.json", root() / "unsloth.json"


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _retry(operation, *args):
    for delay in (0.05, 0.1, 0.2, 0.4, 0):
        try:
            return operation(*args)
        except PermissionError:
            if not delay:
                raise
            time.sleep(delay)


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents = True, exist_ok = True, mode = 0o700)
    fd, temp = tempfile.mkstemp(prefix = f".{path.name}.", dir = path.parent)
    try:
        with open(fd, "w", encoding = "utf-8") as handle:
            handle.write(json.dumps(data, indent = 2) + "\n")
        _retry(os.replace, temp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp)
        raise


def _load(path: Path) -> dict:
    # A file that is there but unreadable is never written over.
    text = _retry(path.read_text, "utf-8")
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise OSError(f"Claude Desktop's settings at {path} couldn't be read.")
    return data


def _library(path: Path) -> dict:
    try:
        return _load(path)
    except FileNotFoundError:
        return {}


def _others(meta: dict) -> list:
    entries = meta.get("entries")
    return [
        e
        for e in (entries if isinstance(entries, list) else [])
        if not (isinstance(e, dict) and e.get("id") == PROFILE_ID)
    ]


def state() -> dict:
    return _read(_paths()[2])


def profile_key(record: Optional[dict] = None) -> Optional[str]:
    if record and record.get("pending_key"):
        return record["pending_key"]
    return _read(_paths()[0]).get("inferenceGatewayApiKey")


def connected() -> bool:
    return _read(_paths()[1]).get("appliedId") == PROFILE_ID


@contextlib.contextmanager
def _profile_lock():
    directory = root()
    directory.mkdir(parents = True, exist_ok = True, mode = 0o700)
    with (directory / ".unsloth.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


@_profile_lock()
def connect(
    base: str,
    key: str,
    label: str,
    *,
    expected: Optional[dict] = None,
    **record,
) -> None:
    if expected is not None and state() != expected:
        raise OSError("Claude Desktop session changed. Retry the connection.")
    profile, meta_path, state_path = _paths()
    meta = _library(meta_path)
    previous = meta.get("appliedId")
    if previous == PROFILE_ID:
        previous = state().get("previous")
    session = {"previous": previous, "base": base, **record}
    managed = record.get("key_id") is not None
    # A crash before the profile swap must still allow revoking the minted key.
    _write(state_path, {**session, "pending_key": key} if managed else session)
    _write(
        profile,
        {
            "deploymentDisplayName": "Unsloth",
            "inferenceProvider": "gateway",
            **_PROFILE_FIXED,
            "inferenceGatewayBaseUrl": base,
            "inferenceGatewayApiKey": key,
            "inferenceGatewayAuthScheme": "bearer",
            "inferenceModels": [{"name": MODEL_NAME, "labelOverride": label}],
            "modelDiscoveryEnabled": False,
            # Off, the Code tab sends every tool up front: 63k tokens before any text, against 29k.
            "toolSearchEnabled": True,
            "inferenceStreamIdleTimeoutSec": 1800,
        },
    )
    if managed:
        _write(state_path, session)
    entries = [*_others(meta), {"id": PROFILE_ID, "name": "Unsloth"}]
    _write(meta_path, {**meta, "appliedId": PROFILE_ID, "entries": entries})


@_profile_lock()
def adopt(expected: dict, studio: dict) -> bool:
    if state() != expected:
        return False
    _write(_paths()[2], {**expected, "studio": studio})
    return True


@_profile_lock()
def set_model(expected: dict, label: str, window: int) -> None:
    """For the next launch. The rest of the profile stays: the app may have sealed its key there."""
    if state() != expected:
        raise OSError("Claude Desktop session changed. Try again.")
    profile, _, state_path = _paths()
    try:
        current = _load(profile)
    except FileNotFoundError:
        raise OSError("Its Unsloth profile is missing. Disconnect, then connect again.") from None
    models = [{"name": MODEL_NAME, "labelOverride": label}]
    _write(profile, {**current, **_PROFILE_FIXED, "inferenceModels": models})
    _write(state_path, {**expected, "model": label, "window": window})


@_profile_lock()
def disconnect(expected_digest: Optional[str] = None, keep_key: bool = False) -> dict:
    profile, meta_path, state_path = _paths()
    record = state()
    if expected_digest is not None and _session_digest(record) != expected_digest:
        return {}
    meta = _library(meta_path)
    entries = _others(meta)
    if meta.get("appliedId") == PROFILE_ID:
        previous = record.get("previous")
        if any(isinstance(e, dict) and e.get("id") == previous for e in entries):
            meta["appliedId"] = previous
        else:
            meta.pop("appliedId")
    if entries or "appliedId" in meta:
        _write(meta_path, {**meta, "entries": entries})
    else:
        with contextlib.suppress(FileNotFoundError):
            _retry(meta_path.unlink)
    if record.get("key_id") is not None and not record.get("pending_key"):
        key = profile_key()
        if key:
            _write(state_path, {**record, "pending_key": key})
    # With keep_key the record stays, so the next Studio start can revoke the key.
    for path in (profile,) if keep_key else (profile, state_path):
        with contextlib.suppress(FileNotFoundError):
            _retry(path.unlink)
    return record


def _run(command: list, timeout: float = 15) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = timeout,
        creationflags = _NO_WINDOW,
    )


def _powershell(script: str) -> str:
    return _run(["powershell", "-NoProfile", "-Command", script]).stdout.strip()


def _windows_app() -> Optional[str]:
    squirrel = _local_app_data() / "AnthropicClaude" / "Update.exe"
    if squirrel.is_file():
        return subprocess.list2cmdline([str(squirrel), "--processStart", "claude.exe"])
    # Windows denies a packaged app's own .exe to other programs. WMI can't run its alias, cmd can.
    alias = _local_app_data() / "Microsoft/WindowsApps/Claude_pzs8sxrjxfjjc/claude-desktop.exe"
    if os.path.lexists(alias):
        return f'cmd.exe /d /c start "" "{alias}"'
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        executable = _powershell(
            """
            [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
            $pkg = Get-AppxPackage -Name Claude | Select-Object -First 1
            if ($pkg) {
                $apps = ($pkg | Get-AppxPackageManifest).Package.Applications.Application
                $app = $apps | Where-Object Id -eq 'Claude' | Select-Object -First 1
                if ($app.Executable) { Join-Path $pkg.InstallLocation $app.Executable }
            }
            """
        )
        if executable:
            return subprocess.list2cmdline([executable])
    return None


def _open_windows_app(settings: dict) -> None:
    command = _windows_app()
    if not command:
        raise OSError("Claude Desktop wasn't found.")
    # Win32_Process escapes Tauri's kill-on-close job; shell activation would drop the session env.
    script = """
        $ErrorActionPreference = 'Stop'
        $command = $env:UNSLOTH_DESKTOP_COMMAND
        Remove-Item Env:UNSLOTH_DESKTOP_COMMAND
        $startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{
            CreateFlags = [uint32]1032  # Unicode environment, no console
            EnvironmentVariables = [string[]](Get-ChildItem Env: | ForEach-Object {
                $_.Name + '=' + $_.Value
            })
        }
        $result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
            CommandLine = $command
            ProcessStartupInformation = $startup
        }
        if ($result.ReturnValue -ne 0) { exit 1 }
    """
    env = {**os.environ, **settings, "UNSLOTH_DESKTOP_COMMAND": command}
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            env = env,
            capture_output = True,
            creationflags = _NO_WINDOW,
            timeout = 15,
        )
    except subprocess.TimeoutExpired as exc:
        raise OSError("Timed out starting Claude Desktop.") from exc
    if result.returncode:
        raise OSError("Windows couldn't start Claude Desktop. Update it, then try again.")
    if command.startswith("cmd.exe "):
        _wait_for_windows_app()


def _wait_for_windows_app() -> None:
    # WMI confirms cmd.exe started, even when its alias fails. Allow cold starts
    # and require a matching desktop process to survive a second observation.
    deadline = time.monotonic() + 20
    previous = set()
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            running = set(pids(timeout = remaining))
        except OSError:
            if time.monotonic() >= deadline:
                break
            raise
        if previous & running:
            return
        previous = running
        time.sleep(min(1.0 if running else 0.5, max(0, deadline - time.monotonic())))
    raise OSError("Could not confirm Claude Desktop started within 20 seconds. Please retry.")


def installed() -> bool:
    if sys.platform == "darwin":
        return any(
            (d / "Claude.app").exists()
            for d in (Path("/Applications"), Path.home() / "Applications")
        )
    if os.name == "nt":
        return _windows_app() is not None
    display = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    return bool(display and shutil.which("claude-desktop"))


def pids(timeout: float = 15) -> list:
    if os.name == "nt":
        # claude.exe is also Claude Code, so match the desktop app's install folders.
        command = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-Process claude -ErrorAction SilentlyContinue | Where-Object { "
            "$_.SessionId -eq (Get-Process -Id $PID).SessionId -and ($_.Path -like "
            "'*\\AnthropicClaude\\*' -or $_.Path -like '*\\WindowsApps\\Claude_*') } | "
            "ForEach-Object Id",
        ]
    else:
        name = "Claude" if sys.platform == "darwin" else "claude-desktop"
        command = ["pgrep", "-u", str(os.getuid()), "-x", name]
    try:
        result = _run(command, timeout = timeout)
    except (OSError, subprocess.SubprocessError):
        result = None
    if result is None or result.returncode not in (0, 1):
        raise OSError("Couldn't check whether Claude Desktop is open.")
    return [int(pid) for pid in result.stdout.split() if pid.isdigit()]


def _linux_main_pid(running: list) -> Optional[int]:
    for pid in running:
        with contextlib.suppress(OSError):
            args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
            if not any(arg.startswith(b"--type=") for arg in args):
                return pid
    return None


_TRAY_GRACE_S = 5


def quit_app(timeout: float = 30) -> bool:
    """Call only after the user agrees to lose unsent work."""
    running = pids()
    if not running:
        return True
    if os.name == "nt":
        command = ["taskkill", *(arg for pid in running for arg in ("/PID", str(pid)))]
    else:
        # Not AppleScript on macOS: it needs an Automation permission Unsloth Desktop can't request.
        main = _linux_main_pid(running) if sys.platform != "darwin" else None
        command = ["kill", "-TERM", str(main or running[0])]
    started = time.monotonic()
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        _run(command, timeout)
    pending = set(running) if os.name == "nt" else set()
    while time.monotonic() < started + timeout:
        running = pids()
        if not running:
            return True
        pending.intersection_update(running)
        if pending and time.monotonic() >= started + min(_TRAY_GRACE_S, timeout / 2):
            command = ["taskkill", "/F", "/T", *(a for pid in pending for a in ("/PID", str(pid)))]
            pending.clear()
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                _run(command, timeout)
        time.sleep(0.3)
    return False


def claude_autocompact_pct(window: int) -> str:
    headroom = min(window // 10, 32_768)
    return str((window - headroom) * 100 // window)


def compacts_at(window: int) -> int:
    # Claude Code 2.1.307-2.1.309 compact one token past window - min(max output, 20k) - 3k, in the TUI and -p alike.
    return min(window * 9 // 10, window - min(window // 4, 20_000) - 3_000)


def context_env(window: int) -> dict:
    env = {
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(window),
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(window) if window >= 100_000 else "",
        "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": claude_autocompact_pct(window),
    }
    output = max(1, window // 4)
    if output < 20_000:
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(output)
    return env


def open_app(window: int) -> None:
    settings = {**CACHE_ENV, **context_env(window)}
    if sys.platform == "darwin":
        command = ["open", "-b", _BUNDLE]
        for key, value in settings.items():
            command.extend(["--env", f"{key}={value}"])
    elif os.name == "nt":
        return _open_windows_app(settings)
    else:
        command = ["claude-desktop"]
    subprocess.Popen(
        command,
        env = {**os.environ, **settings},
        stdin = subprocess.DEVNULL,
        stdout = subprocess.DEVNULL,
        stderr = subprocess.DEVNULL,
        start_new_session = True,
        creationflags = _NO_WINDOW,
    )


def _session_digest(record: dict) -> str:
    # Open can change the model within a session, and a waiting restore must still know it.
    session = {k: v for k, v in record.items() if k not in ("model", "window")}
    return hashlib.sha256(json.dumps(session, sort_keys = True).encode()).hexdigest()


def restore_when_closed(record: dict, keep_key: bool = False) -> bool:
    """The app saves its profile on exit. Never close it during automatic cleanup."""
    if not record or state() != record:
        return False
    if not pids():
        return bool(disconnect(_session_digest(record), keep_key))
    # A Windows job may reap the helper with Studio. Startup recovery retries in that case.
    subprocess.Popen(
        [
            sys.executable,
            "-I",
            __file__,
            *(["--keep-key"] if keep_key else []),
            _session_digest(record),
        ],
        stdin = subprocess.DEVNULL,
        stdout = subprocess.DEVNULL,
        stderr = subprocess.DEVNULL,
        start_new_session = True,
        creationflags = _NO_WINDOW,
    )
    return False


def _wait_for_close(digest: str, keep_key: bool = False) -> None:
    while _session_digest(state()) == digest:
        if not pids():
            disconnect(digest, keep_key)
            return
        time.sleep(2)


def _managed_keys() -> set:
    if os.name == "nt":
        import winreg
        for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                key = winreg.OpenKey(
                    hive, r"SOFTWARE\Policies\Claude", 0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY
                )
            except FileNotFoundError:
                continue
            with key:
                names = {winreg.EnumValue(key, i)[0] for i in range(winreg.QueryInfoKey(key)[1])}
            if names:
                return names
        return set()
    if sys.platform == "darwin":
        import plistlib
        import pwd

        folder = Path("/Library/Managed Preferences")
        for path in (folder, folder / pwd.getpwuid(os.getuid()).pw_name):
            try:
                profile = plistlib.loads((path / f"{_BUNDLE}.plist").read_bytes())
            except FileNotFoundError:
                continue
            if profile:
                return set(profile)
        return set()
    try:
        text = Path("/etc/claude-desktop/managed-settings.json").read_text(encoding = "utf-8")
    except FileNotFoundError:
        return set()
    return set(json.loads(text))


def policy_error() -> Optional[str]:
    try:
        managed = _managed_keys() - _APP_BEHAVIOR_KEYS
    except Exception:
        managed = {"unreadable"}
    if managed:
        return (
            "Claude Desktop is managed by your organization, so it ignores a local Unsloth "
            "profile. Check with your administrator."
        )
    return None


if __name__ == "__main__":
    _wait_for_close(sys.argv[-1], "--keep-key" in sys.argv)
