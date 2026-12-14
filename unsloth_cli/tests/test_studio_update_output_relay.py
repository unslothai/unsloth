# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""The desktop waits for EOF on the update's pipes (#23086): a process setup or a PowerShell profile
leaves behind must not hold them open after the update exited."""

import io
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WINDOWS = sys.platform == "win32"


def _studio():
    from unsloth_cli.commands import studio as studio_mod
    return studio_mod


def _leftover_holder_argv(seconds: int) -> list:
    """A child that exits at once, leaving a process that inherited its stdout running."""
    if WINDOWS:
        return [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Write-Output started; Start-Process -NoNewWindow -FilePath ping.exe "
            f"-ArgumentList '-n','{seconds}','127.0.0.1'",
        ]
    return ["/bin/sh", "-c", f"echo started; sleep {seconds} & exit 0"]


class _Target:
    def __init__(self):
        self.buffer = io.BytesIO()


def test_relays_stop_waiting_when_a_leftover_process_holds_the_pipe():
    studio = _studio()
    process = subprocess.Popen(
        _leftover_holder_argv(30),
        stdin = subprocess.DEVNULL,
        stdout = subprocess.PIPE,
        stderr = subprocess.PIPE,
    )
    target = _Target()
    original = sys.stdout
    sys.stdout = target
    try:
        relays = studio._start_output_relays(process)
    finally:
        sys.stdout = original
    assert process.wait(timeout = 60) == 0
    started = time.monotonic()
    assert not studio._join_output_relays(relays, 0.5)
    assert time.monotonic() - started < 5
    assert b"started" in target.buffer.getvalue()


def test_relay_is_byte_exact():
    studio = _studio()
    payload = b"\xe2\x9c\x93 ok\r\n[TAURI:PROGRESS] 5\n\xff partial"
    process = subprocess.Popen(
        [sys.executable, "-c", f"import sys; sys.stdout.buffer.write({payload!r})"],
        stdout = subprocess.PIPE,
        stderr = subprocess.PIPE,
    )
    target = _Target()
    original = sys.stdout
    sys.stdout = target
    try:
        relays = studio._start_output_relays(process)
    finally:
        sys.stdout = original
    process.wait(timeout = 60)
    assert studio._join_output_relays(relays, 10)
    assert target.buffer.getvalue() == payload


def _setup_tree(tmp_path: Path, seconds: int) -> Path:
    repo_root = tmp_path / "repo"
    (repo_root / "studio").mkdir(parents = True)
    (repo_root / "studio" / "setup.sh").write_text(
        f"echo 'Unsloth Studio Updated'\nsleep {seconds} &\nexit 0\n",
        encoding = "utf-8",
    )
    (repo_root / "studio" / "setup.ps1").write_text(
        "Write-Output 'Unsloth Studio Updated'\n"
        "Start-Process -NoNewWindow -FilePath ping.exe "
        f"-ArgumentList '-n','{seconds}','127.0.0.1'\n",
        encoding = "utf-8",
    )
    return repo_root


@pytest.mark.parametrize("desktop", [True, False])
def test_a_desktop_update_closes_its_pipes_when_setup_leaves_a_process_behind(tmp_path, desktop):
    """Run setup the way update.rs does (piped, UNSLOTH_TAURI_UPDATE=1) and time EOF, not exit."""
    holder_seconds = 45
    repo_root = _setup_tree(tmp_path, holder_seconds)
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_TAURI_UPDATE"}
    if desktop:
        env["UNSLOTH_TAURI_UPDATE"] = "1"
    env["_UNSLOTH_PS_PROXY_DEFAULTS"] = "{}"
    env["PYTHONPATH"] = str(REPO_ROOT)
    code = textwrap.dedent(
        f"""
        from pathlib import Path
        from unsloth_cli.commands import studio
        studio._run_setup_script(repo_root = Path({str(repo_root)!r}))
        """
    )
    started = time.monotonic()
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        cwd = str(tmp_path),
        env = env,
        stdin = subprocess.DEVNULL,
        stdout = subprocess.PIPE,
        stderr = subprocess.PIPE,
    )
    try:
        out, err = process.communicate(timeout = holder_seconds * 3)
    except subprocess.TimeoutExpired:
        process.kill()
        raise
    elapsed = time.monotonic() - started
    assert process.returncode == 0, err.decode("utf-8", "replace")
    assert b"Unsloth Studio Updated" in out
    if desktop:
        assert elapsed < holder_seconds - 10, elapsed
        assert b"leftover process holds it" in err
    else:
        # Outside the desktop the setup still inherits the caller's streams.
        assert elapsed >= holder_seconds - 15, elapsed


def test_the_proxy_probe_reads_its_answer_from_a_file(monkeypatch):
    studio = _studio()
    framed = (
        studio._PROXY_PROBE_BEGIN
        + json.dumps({"Invoke-WebRequest:Proxy": "http://corp:8080"})
        + studio._PROXY_PROBE_END
    )
    seen = {}

    class _Result:
        stdout = None

    def _run(argv, **kwargs):
        seen.update(kwargs)
        kwargs["stdout"].write(framed.encode("utf-8"))
        kwargs["stdout"].flush()
        return _Result()

    monkeypatch.setattr(studio.subprocess, "run", _run)
    merged = studio._probe_profile_proxy_defaults(["pwsh.exe"])

    assert json.loads(merged) == {"Invoke-WebRequest:Proxy": "http://corp:8080"}
    assert "capture_output" not in seen
    assert seen["stdout"] is not subprocess.PIPE


@pytest.mark.skipif(not WINDOWS, reason = "run() waits for pipe EOF unbounded only on Windows")
def test_a_profile_that_leaves_a_process_running_does_not_hang_the_probe(monkeypatch):
    studio = _studio()
    frame = (
        f"Write-Output '{studio._PROXY_PROBE_BEGIN}'; "
        'Write-Output \'{"Invoke-WebRequest:Proxy": "http://corp:8080"}\'; '
        f"Write-Output '{studio._PROXY_PROBE_END}'"
    )
    monkeypatch.setattr(
        studio,
        "_PS_PROXY_PROBE",
        "Start-Process -NoNewWindow -FilePath ping.exe -ArgumentList '-n','60','127.0.0.1'; "
        + frame,
    )
    started = time.monotonic()
    merged = studio._probe_profile_proxy_defaults(["powershell.exe"])
    assert time.monotonic() - started < 30
    assert json.loads(merged) == {"Invoke-WebRequest:Proxy": "http://corp:8080"}
