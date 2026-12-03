# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A retry of retry-with-apt-lock.sh first finishes a dpkg its timed-out attempt left mid-configure.

The first attempt of a Chat UI Tests apt step ran past its 360s timeout inside an initramfs trigger; the
retry then stopped at "dpkg was interrupted, you must manually run 'dpkg --configure -a'", because the
helper had run that repair before the orphaned dpkg let go of its lock."""

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER = REPO_ROOT / ".github" / "scripts" / "retry-with-apt-lock.sh"

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "bash helper")


def _stub(bin_dir: Path, name: str, body: str) -> None:
    path = bin_dir / name
    path.write_text("#!/bin/bash\n" + body, encoding = "utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _run(
    tmp_path: Path,
    attempts: int,
    failures: int,
    repair_rc: int = 0,
) -> tuple:
    """The command fails `failures` times and, like apt after an interrupted dpkg, also fails while
    dpkg is still marked interrupted; dpkg --configure -a clears the mark."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.log"
    count = tmp_path / "count"
    interrupted = tmp_path / "interrupted"
    held = tmp_path / "held"  # the orphaned dpkg of a killed attempt, still holding the lock
    _stub(bin_dir, "sudo", 'case "$1" in tee) exec cat > /dev/null ;; esac\nexec "$@"\n')
    _stub(
        bin_dir,
        "dpkg",
        f'echo "dpkg $*" >> "{calls}"\n'
        f'[ -e "{held}" ] && {{ echo "dpkg: error: dpkg frontend lock is locked" >&2; exit 2; }}\n'
        f'[ "$*" = "--configure -a" ] && [ {repair_rc} -eq 0 ] && rm -f "{interrupted}"\n'
        f"exit {repair_rc}\n",
    )
    _stub(
        bin_dir,
        "attempt",
        f'echo attempt >> "{calls}"\n'
        f'[ -e "{interrupted}" ] && {{ echo "E: dpkg was interrupted" >&2; exit 100; }}\n'
        f'n=$(cat "{count}" 2>/dev/null || echo 0)\n'
        f'if [ "$n" -lt {failures} ]; then echo $((n + 1)) > "{count}"; : > "{interrupted}"; : > "{held}"; exit 124; fi\n'
        "exit 0\n",
    )
    # The lock reads as held once, then the orphan has finished and let go of it.
    _stub(bin_dir, "fuser", f'[ -e "{held}" ] && {{ rm -f "{held}"; exit 0; }}\nexit 1\n')
    for name in ("pkill", "sleep", "apt-config"):
        _stub(bin_dir, name, "exit 0\n")
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "APT_PREFER_FAST_MIRROR": "0",
        "APT_BASELINE_ARCH": "0",
        "RUNNER_TEMP": str(tmp_path),
        "RETRY_ATTEMPTS": str(attempts),
        "RETRY_ATTEMPT_TIMEOUT": "30",
    }
    proc = subprocess.run(
        ["bash", str(HELPER), "attempt"], env = env, capture_output = True, text = True, timeout = 60
    )
    log = calls.read_text(encoding = "utf-8").splitlines() if calls.exists() else []
    return proc, log


def test_a_retry_finishes_the_interrupted_dpkg_before_running_again(tmp_path):
    proc, log = _run(tmp_path, attempts = 2, failures = 1)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert log == ["attempt", "dpkg --configure -a", "attempt"]
    assert "succeeded on attempt 2" in proc.stdout


def test_the_first_attempt_runs_the_command_alone(tmp_path):
    proc, log = _run(tmp_path, attempts = 2, failures = 0)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert log == ["attempt"]


def test_a_failed_repair_is_reported_and_the_attempt_still_runs(tmp_path):
    proc, log = _run(tmp_path, attempts = 2, failures = 1, repair_rc = 2)
    assert proc.returncode == 1
    assert log == ["attempt", "dpkg --configure -a", "attempt"]
    assert "dpkg --configure -a failed" in proc.stdout + proc.stderr
