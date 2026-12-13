# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A root-owned uv Python directory fails every Python download with os error 13 (#22156): after
uv venv fails there, the installer retries with the Python inside the Studio home."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = (REPO_ROOT / "install.sh").read_text(encoding = "utf-8")

pytestmark = [
    pytest.mark.skipif(
        sys.platform == "win32" or not shutil.which("sh"), reason = "POSIX sh is unavailable"
    ),
    pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0, reason = "root ignores directory modes"
    ),
]


def _function(name: str) -> str:
    begin = INSTALL_SH.index(f"\n{name}() {{") + 1
    return INSTALL_SH[begin : INSTALL_SH.index("\n}\n", begin)] + "\n}\n"


def _run(
    tmp_path: Path,
    uv_dir: Path,
    *,
    attempts: str,
    env = None,
) -> list[str]:
    """attempts: one exit code per uv venv attempt, e.g. "2 0"."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok = True)
    uv = bin_dir / "uv"
    uv.write_text(f'#!/bin/sh\n[ "$1 $2" = "python dir" ] && echo "{uv_dir}" && exit 0\nexit 9\n')
    uv.chmod(0o755)
    functions = "".join(
        _function(name)
        for name in (
            "_uv_cache_root_is_writable",
            "_uv_python_dir_is_writable",
            "_uv_python_dir_fallback",
            "_run_uv_venv",
        )
    )
    script = f"""
set -e
STUDIO_HOME='{tmp_path / "studio"}'
C_WARN=
_ATTEMPTS='{attempts}'
step() {{ echo "step=$2"; }}
_run_uv_venv_once() {{
    echo "attempt=$1 pydir=${{UV_PYTHON_INSTALL_DIR:-}}"
    set -- $_ATTEMPTS
    _rc=$1
    shift
    _ATTEMPTS="$*"
    return "$_rc"
}}
{functions}
if _run_uv_venv "create venv" "$STUDIO_HOME/unsloth_studio"; then echo rc=0; else echo "rc=$?"; fi
echo "final=${{UV_PYTHON_INSTALL_DIR:-}}"
"""
    child_env = {"PATH": f"{bin_dir}:/usr/bin:/bin"}
    child_env.update(env or {})
    out = subprocess.run(
        ["sh", "-c", script], check = True, capture_output = True, text = True, env = child_env
    ).stdout
    return out.splitlines()


@pytest.fixture
def uv_dir(tmp_path):
    path = tmp_path / "home" / ".local" / "share" / "uv" / "python"
    path.mkdir(parents = True)
    yield path
    for p in (path, path / ".temp"):
        if p.exists():
            p.chmod(0o755)


def test_unwritable_temp_retries_in_studio_home(tmp_path, uv_dir):
    (uv_dir / ".temp").mkdir()
    (uv_dir / ".temp").chmod(0o555)
    out = _run(tmp_path, uv_dir, attempts = "2 0")
    studio_python = f"{tmp_path / 'studio'}/python"
    assert out[0] == "attempt=create venv pydir="
    assert out[1].startswith(f"step={uv_dir} is not writable")
    assert out[2:] == [
        f"attempt=create venv pydir={studio_python}",
        "rc=0",
        f"final={studio_python}",
    ]
    assert Path(studio_python).is_dir()


def test_unwritable_dir_and_lock_both_trigger_the_fallback(tmp_path, uv_dir):
    lock = uv_dir / ".lock"
    lock.write_text("")
    lock.chmod(0o444)
    assert _run(tmp_path, uv_dir, attempts = "2 0")[-2] == "rc=0"

    lock.unlink()
    uv_dir.chmod(0o555)
    assert _run(tmp_path, uv_dir, attempts = "2 3")[-2:] == [
        "rc=3",
        f"final={tmp_path / 'studio'}/python",
    ]


def test_writable_dir_keeps_the_failure_without_a_retry(tmp_path, uv_dir):
    (uv_dir / ".temp").mkdir()
    out = _run(tmp_path, uv_dir, attempts = "2 0")
    assert out == ["attempt=create venv pydir=", "rc=2", "final="]
    assert not (tmp_path / "studio").exists()


def test_missing_dir_is_probed_through_its_parent_and_not_created(tmp_path):
    missing = tmp_path / "home" / ".local" / "share" / "uv" / "python"
    (tmp_path / "home").mkdir()
    assert _run(tmp_path, missing, attempts = "2 0")[-2:] == ["rc=2", "final="]
    assert not missing.exists()


def test_success_and_caller_dir_are_untouched(tmp_path, uv_dir):
    uv_dir.chmod(0o555)
    assert _run(tmp_path, uv_dir, attempts = "0") == ["attempt=create venv pydir=", "rc=0", "final="]
    mine = {"UV_PYTHON_INSTALL_DIR": "/mine/python"}
    out = _run(tmp_path, uv_dir, attempts = "2 0", env = mine)
    assert out == ["attempt=create venv pydir=/mine/python", "rc=2", "final=/mine/python"]


def test_backend_uses_the_fallback_python_at_the_default_root(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO_ROOT / "studio" / "backend"))
    try:
        from utils.paths import storage_roots
    finally:
        sys.path.pop(0)

    home = tmp_path / "home"
    default = home / ".unsloth" / "studio"
    default.mkdir(parents = True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(storage_roots, "studio_root", lambda: default)
    # setenv first so the variable this sets is undone after the test.
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", "")
    monkeypatch.delenv("UV_PYTHON_INSTALL_DIR")
    storage_roots._use_studio_uv_tools()
    assert "UV_PYTHON_INSTALL_DIR" not in os.environ

    (default / "python").mkdir()
    storage_roots._use_studio_uv_tools()
    assert os.environ["UV_PYTHON_INSTALL_DIR"] == str(default / "python")
