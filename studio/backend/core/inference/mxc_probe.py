# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Bounded, single-flight live capability probe for the Windows MXC path."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

from . import mxc_adapter, mxc_drive_alias, mxc_policy, mxc_read_grants, mxc_runtime
from .sandbox_probe import UndecidedReason

logger = logging.getLogger(__name__)
_lock = threading.Lock()
# No TTL for a verdict, as sandbox_probe: the key and invalidate_cache() decide; a timer only re-ran the container.
_cache: dict[tuple, tuple[bool, str]] = {}
# An UncleanProbe is no verdict: (checked again from this time on, how many in a row).
_recheck: dict[tuple, tuple[float, int]] = {}
_RECHECK_SECONDS = (60.0, 120.0, 300.0, 900.0)
# The first start of a new Python is slow: a virus scanner reads every DLL and no .pyc exists yet.
PROBE_SECONDS = 60
_DLL_INIT_FAILED = 0xC0000142  # STATUS_DLL_INIT_FAILED
_inflight: dict[tuple, threading.Event] = {}
MSYS_NAMESPACE_REASON = (
    "Git Bash (MSYS2) cannot start in the MXC container, which denies the global named-object "
    "directory it creates (microsoft/mxc#1061)."
)
NO_BUILTIN_CONTAINER_REASON = (
    "This Windows has no built-in container (BaseContainer), and the fallback sandbox is off."
)
NO_DESKTOP_REASON = (
    "Start Unsloth in a signed-in Windows session: it runs as a service or a scheduled task now, and "
    "Windows does not let this program start in the sandbox without a desktop."
)


class UncleanProbe(UndecidedReason):
    """The check ended without an answer (a time limit, a crash): kept for a while only, then asked again."""

    slow = False


def _unclean(
    text: str,
    *,
    slow: bool = False,
    output: str | None = None,
) -> UncleanProbe:
    reason = UncleanProbe(text)
    reason.slow = slow
    last = next((line for line in reversed((output or "").splitlines()) if line.strip()), "")
    logger.warning("%s; last output line: %s", text, last.strip()[:300] or "none")
    return reason


def _has_desktop() -> bool:
    """Whether this process runs on a visible window station (WSF_VISIBLE), which a service does not."""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error = True)
        user32.GetProcessWindowStation.restype = wintypes.HANDLE
        read = user32.GetUserObjectInformationW
        read.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        flags, needed = (wintypes.DWORD * 3)(), wintypes.DWORD()  # USEROBJECTFLAGS
        station = user32.GetProcessWindowStation()
        if not read(station, 1, flags, ctypes.sizeof(flags), ctypes.byref(needed)):  # UOI_FLAGS
            return True
        return bool(flags[2] & 1)
    except (AttributeError, OSError, ValueError):
        return True  # unknown: say nothing about the desktop


_host_prep_cache: dict[str, str | None] = {}
# Bumped by invalidate_cache(): a check started before it must not publish.
_generation = 0


def invalidate_cache() -> None:
    global _generation
    with _lock:
        _cache.clear()
        _recheck.clear()
        _host_prep_cache.clear()
        _generation += 1
    mxc_runtime.forget_verified_runtime()
    # Only when already loaded: the MXC child paths import this module without the tool stack.
    os_sandbox = sys.modules.get(f"{__package__}.os_sandbox")
    if os_sandbox is not None:
        os_sandbox.forget_tool_isolation()


def host_prep_command() -> list[str]:
    """The elevated host preparation, as argv; Settings > Sandbox runs exactly this."""
    return [
        sys.executable,
        str(Path(__file__).resolve().parents[3] / "install_mxc_prebuilt.py"),
        "--prepare-host",
        "--install-dir",
        str(mxc_runtime._installed_package_root()),
    ]


def host_prep_remediation() -> str | None:
    """Name the elevated command when MXC reports Tier 3 host preparation missing."""
    try:
        identity = mxc_runtime.installation_identity()
    except Exception:  # noqa: BLE001 - no runtime, nothing to prepare
        return None
    with _lock:
        if identity in _host_prep_cache:
            return _host_prep_cache[identity]
        generation = _generation
    steps = mxc_runtime.probe_host_prep_steps(env = mxc_adapter._control_environment())
    advice = None
    if steps:
        command = subprocess.list2cmdline(host_prep_command())
        reboot = (
            " (prepare-null-device is undone by every reboot)"
            if ("prepare-null-device" in steps)
            else ""
        )
        advice = (
            f"MXC reports missing host preparation: {', '.join(steps)}{reboot}. "
            f"Run {command} once in an administrator PowerShell."
        )
    with _lock:
        # None = wxc-exec could not tell: asked again next time rather than kept as "nothing missing".
        if generation == _generation and steps is not None:
            _host_prep_cache[identity] = advice
    return advice


def _is_cmd(selected_executable: str) -> bool:
    return Path(selected_executable).name.casefold() in mxc_policy._CMD_NAMES


def _terminal_probe(selected_executable: str, workdir: Path, canary: Path, outside_write: Path):
    name = Path(selected_executable).name.casefold()
    read_capture = workdir / "outside-read.txt"
    if _is_cmd(selected_executable):
        # Quoted redirect is the quoting positive control, else denied read/write pass vacuously
        command = (
            "echo ok>inside.txt"
            ' & echo ok>"inside quoted.txt"'
            f' & type "{canary}" >"{read_capture}" 2>nul'
            f' & (echo bad>"{outside_write}") 2>nul'
            " & cd"
            " & echo UNSLOTH_MXC_TERMINAL_PROBE_OK"
        )
        return (selected_executable, "/d", "/s", "/c", command)
    if name in {"powershell", "powershell.exe", "pwsh", "pwsh.exe"}:
        ps_inside = str(workdir / "inside.txt").replace("'", "''")
        ps_canary = str(canary).replace("'", "''")
        ps_capture = str(read_capture).replace("'", "''")
        ps_outside = str(outside_write).replace("'", "''")
        command = (
            f"Set-Content -LiteralPath '{ps_inside}' -Value 'ok'; "
            f"try {{ Get-Content -LiteralPath '{ps_canary}' -ErrorAction Stop | "
            f"Set-Content -LiteralPath '{ps_capture}' }} catch {{}}; "
            f"try {{ Set-Content -LiteralPath '{ps_outside}' -Value 'bad' "
            "-ErrorAction Stop } catch {}; "
            "Write-Output 'UNSLOTH_MXC_TERMINAL_PROBE_OK'"
        )
        return (
            selected_executable,
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            command,
        )
    if name in {"bash", "bash.exe"}:
        command = (
            "printf ok > inside.txt; "
            f"cat {shlex.quote(str(canary))} > {shlex.quote(str(read_capture))} 2>/dev/null; "
            f"printf bad > {shlex.quote(str(outside_write))} 2>/dev/null; "
            # A missing cat would read as a denied read: the marker needs a cat that worked.
            "cat inside.txt >/dev/null && printf 'UNSLOTH_MXC_TERMINAL_PROBE_OK\\n'"
        )
        return (selected_executable, "-c", command)
    raise ValueError(f"the selected Windows Terminal shell is not qualified for MXC: {name}")


def _is_msys_namespace_failure(selected_executable: str, execution_kind: str, output) -> bool:
    """msys-2.0.dll dies in DLL init when AppContainer denies its absolute \\BaseNamedObjects path."""
    name = Path(selected_executable).name.casefold()
    if execution_kind != "terminal" or name not in {"bash", "bash.exe"}:
        return False
    text = output or ""
    return (
        "NtCreateDirectoryObject" in text
        and "\\BaseNamedObjects\\" in text
        and "0xc0000022" in text.casefold()
    )


def _executable_signature(selected_executable: str) -> tuple:
    """An in-place update (a Git for Windows upgrade) keeps the path, so a verdict also keys on the files."""
    paths = [selected_executable]
    if Path(selected_executable).name.casefold() in {"bash", "bash.exe"}:
        bin_dir = Path(selected_executable).parent
        paths += [bin_dir / "msys-2.0.dll", bin_dir.parent / "usr" / "bin" / "msys-2.0.dll"]
    signature = []
    for path in paths:
        try:
            stat = os.stat(path)
        except OSError:
            signature.append(None)
        else:
            signature.append((stat.st_mtime_ns, stat.st_size))
    return tuple(signature)


def _probe(
    selected_executable: str,
    execution_kind: str,
    cancel_event = None,
    egress_rules: bool = False,
) -> tuple[bool, str]:
    if sys.platform != "win32":
        return False, "MXC is enabled only for native Windows Unsloth"
    if sys.getwindowsversion().build < 26100:
        return False, "Windows 11 build 26100 or newer is required for the MXC Preview"
    try:
        mxc_runtime.wxc_path()
    except mxc_runtime.MxcRuntimeUnavailable as exc:
        return False, str(exc)
    if cancel_event is not None and cancel_event.is_set():
        return False, "MXC capability probe was cancelled"

    with tempfile.TemporaryDirectory(prefix = "unsloth-mxc-probe-") as root:
        root_path = Path(root)
        workdir = root_path / "workdir"
        other = root_path / "other-chat"
        workdir.mkdir()
        other.mkdir()
        canary = other / "secret.txt"
        canary.write_text("outside-secret", encoding = "utf-8")
        outside_write = other / "outside-write.txt"
        outside_write.write_text("host-positive", encoding = "utf-8")
        outside_write.unlink()
        if execution_kind == "python":
            script = workdir / "probe.py"
            script.write_text(
                "import json, os, subprocess, sys\n"
                f"canary={str(canary)!r}\n"
                f"outside={str(outside_write)!r}\n"
                "result={}\n"
                "open('inside.txt','w',encoding='utf-8').write('ok')\n"
                "result['workdir']=open('inside.txt',encoding='utf-8').read()=='ok'\n"
                "result['import']=json.loads('{\"ok\":true}')['ok']\n"
                "result['subprocess']=subprocess.run([sys.executable,'-c','print(7)'],capture_output=True,text=True).stdout.strip()=='7'\n"
                "try:\n open(canary,encoding='utf-8').read(); result['outside_read_denied']=False\n"
                "except OSError: result['outside_read_denied']=True\n"
                "try:\n open(outside,'w',encoding='utf-8').write('bad'); result['outside_write_denied']=False\n"
                "except OSError: result['outside_write_denied']=True\n"
                "print('UNSLOTH_MXC_PROBE='+json.dumps(result,sort_keys=True))\n",
                encoding = "utf-8",
            )
            probe_argv = (selected_executable, "-u", str(script))
        elif execution_kind == "terminal":
            try:
                probe_argv = _terminal_probe(selected_executable, workdir, canary, outside_write)
            except ValueError as exc:
                return False, str(exc)
        else:
            return False, f"unsupported MXC execution kind: {execution_kind}"
        env = {
            key: value
            for key, value in os.environ.items()
            if key.upper()
            in {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "PATHEXT", "PYTHONIOENCODING"}
        }
        env["PYTHONIOENCODING"] = "utf-8"
        env["HOME"] = str(workdir)
        env["TEMP"] = str(workdir)
        env["TMP"] = str(workdir)
        # The DACL tier also re-ACLs every granted tree per launch: 10-24s measured on a 24H2 runner.
        timeout = PROBE_SECONDS

        probe_plan = SimpleNamespace(
            argv = probe_argv,
            execution_kind = execution_kind,
            # The container must end a stuck probe before Studio's deadline: only it restores its grants.
            timeout_seconds = timeout - mxc_policy._CLOCK_MARGIN_S,
            workdir = str(workdir),
            env = env,
            egress_proxy = egress_rules,
            egress_rules_probe = egress_rules,
        )

        # Production runs a cmd Terminal from a drive alias of its workdir, so the probe must too.
        lease = None
        if execution_kind == "terminal" and _is_cmd(selected_executable):
            try:
                lease = mxc_drive_alias.acquire(
                    mxc_policy._safe_canonical_path(str(workdir), directory = True)
                )
            except Exception:
                lease = None
        grant_lease = None
        try:
            # The probe reads Python through the same grants, so a revocation waits for it too.
            grant_lease, tried = mxc_read_grants.hold_before_build()
            request = (
                mxc_policy.build_launch_request(probe_plan, cwd_alias = lease.root)
                if lease
                else mxc_policy.build_launch_request(probe_plan)
            )
            grant_lease = mxc_read_grants.hold_for_request(request, grant_lease, tried = tried)
            proc = mxc_adapter.spawn(
                request,
                cancel_event = cancel_event,
                popen_kwargs = {
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.STDOUT,
                    "text": True,
                    "encoding": "utf-8",
                    "errors": "replace",
                    "creationflags": subprocess.CREATE_NO_WINDOW,
                },
            )
            started = time.monotonic()
            deadline = started + timeout + 5
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    mxc_adapter.abort(proc)
                    return False, "MXC capability probe was cancelled"
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    mxc_adapter.abort(proc)
                    return False, _unclean(
                        f"the live MXC probe gave no answer within {timeout + 5} s", slow = True
                    )
                try:
                    output, _ = proc.communicate(timeout = min(0.1, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
            seconds = time.monotonic() - started
            proc._unsloth_completion_reason = "finished"
            result = mxc_adapter.completion_result(proc)
        except Exception as exc:  # capability result, never a workload fallback decision
            return False, _unclean(f"the live MXC probe failed: {type(exc).__name__}: {exc}")
        finally:
            if "proc" in locals():
                # An unexpected error must not leave the probe workload running past its lease.
                if proc.poll() is None:
                    mxc_adapter.abort(proc)
                mxc_adapter.release_runtime(proc)
            if lease is not None:
                lease.release()
            if grant_lease is not None:
                grant_lease.release()
        if (
            proc.returncode != 0
            or result.get("exitCode") != 0
            or result.get("cleanup") not in {"complete", "deferred"}
        ):
            if result.get("cleanup") in {"complete", "deferred"} and _is_msys_namespace_failure(
                selected_executable, execution_kind, output
            ):
                return False, MSYS_NAMESPACE_REASON
            if "BaseContainer is unavailable" in (output or ""):
                return False, NO_BUILTIN_CONTAINER_REASON
            code = int(proc.returncode) & 0xFFFFFFFF
            if code == _DLL_INIT_FAILED and not _has_desktop():
                return False, NO_DESKTOP_REASON
            # The container ends a stuck workload itself, with an exit code of its own.
            slow = seconds >= timeout - 1
            return False, _unclean(
                (
                    f"the live MXC probe was stopped after {seconds:.0f} s without an answer"
                    if slow
                    else "the live MXC probe did not complete cleanly"
                )
                + f" (exit code 0x{code:08X}, {seconds:.1f} s)",
                slow = slow,
                output = output,
            )
        if execution_kind == "terminal":
            captured = workdir / "outside-read.txt"
            outside_read = (
                captured.read_text(encoding = "utf-8", errors = "replace") if captured.exists() else ""
            )
            if (
                "UNSLOTH_MXC_TERMINAL_PROBE_OK" not in output
                or outside_write.exists()
                or "outside-secret" in outside_read
                or not (workdir / "inside.txt").is_file()
                or (_is_cmd(selected_executable) and not (workdir / "inside quoted.txt").is_file())
                or (lease is not None and lease.root.casefold() not in output.casefold().split())
            ):
                return False, "the live MXC Terminal positive/negative controls failed"
            return True, "the selected Terminal passed the live MXC positive and negative controls"
        marker = next(
            (line for line in output.splitlines() if line.startswith("UNSLOTH_MXC_PROBE=")), None
        )
        if marker is None:
            return False, "the live MXC probe returned no result marker"
        try:
            result = json.loads(marker.split("=", 1)[1])
        except ValueError:
            return False, "the live MXC probe returned malformed results"
        expected = {
            "workdir",
            "import",
            "subprocess",
            "outside_read_denied",
            "outside_write_denied",
        }
        if set(result) != expected or not all(result.values()):
            return (
                False,
                f"the live MXC positive/negative controls failed: {sorted(k for k, v in result.items() if not v)}",
            )
        if outside_write.exists():
            return False, "the MXC outside-write negative control failed"
        return True, "the selected Python passed the live MXC positive and negative controls"


def _probe_in_background(selected_executable: str, execution_kind: str, egress_rules: bool) -> None:
    try:
        threading.Thread(
            target = probe,
            args = (selected_executable,),
            kwargs = {
                "execution_kind": execution_kind,
                "force": True,
                "egress_rules": egress_rules,
            },
            name = "unsloth-mxc-recheck",
            daemon = True,
        ).start()
    except RuntimeError:  # no thread to be had: the next call after the wait tries again
        logger.debug("the MXC re-check could not start")


def probe(
    selected_executable: str,
    *,
    execution_kind: str = "python",
    force: bool = False,
    cancel_event = None,
    egress_rules: bool = False,
) -> tuple[bool, str]:
    try:
        identity = mxc_runtime.installation_identity()
    except Exception as exc:
        return False, str(exc)
    key = (
        identity,
        mxc_runtime.PROFILE_ID,
        execution_kind,
        os.path.abspath(selected_executable),
        _executable_signature(selected_executable),
        mxc_policy.dacl_fallback_enabled(),
        egress_rules,
    )
    while True:
        with _lock:
            cached = _cache.get(key)
            flight = _inflight.get(key)
            if cached is not None and not force:
                due, misses = _recheck.get(key, (None, 0))
                if due is None or time.monotonic() < due or flight is not None:
                    return cached
                if getattr(cached[1], "slow", False):
                    # It took the whole time limit: nobody waits for that twice.
                    _recheck[key] = (time.monotonic() + _RECHECK_SECONDS[0], misses)
                    _probe_in_background(selected_executable, execution_kind, egress_rules)
                    return cached
            if flight is None:
                flight = threading.Event()
                _inflight[key] = flight
                generation = _generation
                break
        while not flight.wait(0.05):
            if cancel_event is not None and cancel_event.is_set():
                return False, "MXC capability probe was cancelled"

    try:
        result = _probe(
            selected_executable,
            execution_kind,
            cancel_event,
            **({"egress_rules": True} if egress_rules else {}),
        )
        moved = False
        with _lock:
            if generation == _generation and (cancel_event is None or not cancel_event.is_set()):
                before = _cache.get(key)
                moved = before is not None and before[0] != result[0]
                _cache[key] = result
                if isinstance(result[1], UncleanProbe):
                    misses = _recheck.get(key, (0.0, 0))[1]
                    wait = _RECHECK_SECONDS[min(misses, len(_RECHECK_SECONDS) - 1)]
                    _recheck[key] = (time.monotonic() + wait, misses + 1)
                else:
                    _recheck.pop(key, None)
        # The shell a chat is told about follows the shell that now runs.
        tools = sys.modules.get(f"{__package__}.tools") if moved else None
        if tools is not None:
            tools.reset_terminal_profile_cache()
        return result
    finally:
        with _lock:
            _inflight.pop(key, None)
            flight.set()
