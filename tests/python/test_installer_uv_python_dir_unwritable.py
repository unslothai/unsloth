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
    uv_dir_text: str | None = None,
) -> list[str]:
    """attempts: one exit code per uv venv attempt, e.g. "2 0"."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok = True)
    uv = bin_dir / "uv"
    uv.write_text(
        f'#!/bin/sh\n[ "$1 $2" = "python dir" ] && echo "{uv_dir_text or uv_dir}" && exit 0\n'
        f'[ "$1 $2 $3" = "python install --reinstall" ] && echo "uv $*" && exit "${{REINSTALL_RC:-0}}"\n'
        "exit 9\n"
    )
    uv.chmod(0o755)
    functions = "".join(
        _function(name)
        for name in (
            "_uv_cache_root_is_writable",
            "_uv_python_dir_is_writable",
            "_uv_python_dir_fallback",
            "_uv_repair_managed_python",
            "_python_request",
            "_python_skip_applies",
            "_python_is_skipped",
            "_run_uv_venv_repairing",
            "_run_uv_venv",
        )
    )
    script = f"""
set -e
STUDIO_HOME='{tmp_path / "studio"}'
C_WARN=
PYTHON_VERSION=3.13
PYTHON_SKIP=3.13.17
_ATTEMPTS='{attempts}'
step() {{ echo "step=$2"; }}
substep() {{ :; }}
# Stands in for a mirror retry that took the spare and switched to the mirror.
_run_uv_guarded() {{ shift; export _UNSLOTH_MIRROR_SPARE= UV_PYTHON_INSTALL_MIRROR=mirror; uv "$@"; }}
_run_uv_venv_once() {{
    echo "attempt=$1 pydir=${{UV_PYTHON_INSTALL_DIR:-}}"
    set -- $_ATTEMPTS
    _rc=$1
    shift
    _ATTEMPTS="$*"
    return "$_rc"
}}
{functions}
if _run_uv_venv "create venv" "$STUDIO_HOME/unsloth_studio" $VENV_FLAGS --python "${{REQUEST:-3.13}}"; then echo rc=0; else echo "rc=$?"; fi
echo "final=${{UV_PYTHON_INSTALL_DIR:-}}"
[ -z "${{SHOW_SPARE:-}}" ] || echo "spare=${{_UNSLOTH_MIRROR_SPARE:-}} mirror=${{UV_PYTHON_INSTALL_MIRROR:-}}"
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


def _build(store: Path, name: str, exe: str | None) -> Path:
    path = store / name
    (path / "bin").mkdir(parents = True)
    if exe:
        (path / "bin" / exe).write_text("")
    return path


def test_a_requested_managed_python_without_its_interpreter_is_reinstalled(tmp_path):
    # uv prints the store as given, trailing slash included.
    store = tmp_path / "my home" / "uv" / "python"
    broken = _build(store, "cpython-3.13.17-linux-x86_64-gnu", None)
    _build(store, "cpython-3.13.5-linux-x86_64-gnu", "python3.13")
    _build(store, "cpython-3.12.12-linux-x86_64-gnu", None)  # another minor
    _build(store, "cpython-3.13.17+freethreaded-linux-x86_64-gnu", "python3.13t")
    (store / "cpython-3.13-linux-x86_64-gnu").symlink_to(broken)
    out = _run(tmp_path, store, attempts = "2 0", uv_dir_text = f"{store}/")
    assert out == [
        "attempt=create venv pydir=",
        "uv python install --reinstall --no-bin cpython-3.13.17-linux-x86_64-gnu",
        "attempt=create venv pydir=",
        "rc=0",
        "final=",
    ]


def test_a_failed_reinstall_still_retries_the_venv(tmp_path, uv_dir):
    _build(uv_dir, "cpython-3.13.17-linux-x86_64-gnu", None)
    out = _run(tmp_path, uv_dir, attempts = "2 0", env = {"REINSTALL_RC": "1"})
    assert out[1:] == [
        "uv python install --reinstall --no-bin cpython-3.13.17-linux-x86_64-gnu",
        "attempt=create venv pydir=",
        "rc=0",
        "final=",
    ]


def test_the_fallback_store_is_repaired_too(tmp_path, uv_dir):
    uv_dir.chmod(0o555)
    studio_python = tmp_path / "studio" / "python"
    _build(studio_python, "cpython-3.13.17-linux-x86_64-gnu", None)
    # The fake uv reports UV_PYTHON_INSTALL_DIR once the fallback sets it.
    out = _run(
        tmp_path, uv_dir, attempts = "2 2 0", uv_dir_text = f"${{UV_PYTHON_INSTALL_DIR:-{uv_dir}}}"
    )
    assert out[2:] == [
        f"attempt=create venv pydir={studio_python}",
        "uv python install --reinstall --no-bin cpython-3.13.17-linux-x86_64-gnu",
        f"attempt=create venv pydir={studio_python}",
        "rc=0",
        f"final={studio_python}",
    ]


X64_1 = "cpython-3.13.1-linux-x86_64-gnu"
X64_17 = "cpython-3.13.17-linux-x86_64-gnu"
ARM_1 = "cpython-3.13.1-linux-aarch64-gnu"


@pytest.mark.parametrize(
    "request_, reinstalled",
    [
        # A bare version matches every platform's build: at worst one extra download.
        ("3.13", [ARM_1, X64_1, X64_17]),
        # _python_request's own range (PYTHON_SKIP=3.13.17): the patch it excludes is left.
        (">=3.13,<3.14,!=3.13.17", [ARM_1, X64_1]),
        ("3.13.17", [X64_17]),
        ("cpython-3.13-linux-x86_64-gnu", [X64_1, X64_17]),  # a key keeps its platform
        (X64_17, [X64_17]),
        ("/usr/bin/python3.13", []),  # a path is left to uv
        (">=3.13,<3.13.10", []),  # a range _python_request did not write is left to uv
        (">=3.13,<3.14, !=3.13.17", []),
        (">=3.13.0,<3.14", []),
        (">=3.13,<3.14,!=3.13.17.0", []),
        (">=3.09,<3.14", []),
    ],
)
def test_the_request_picks_the_builds_reinstalled_one_at_a_time(
    tmp_path, uv_dir, request_, reinstalled
):
    for name in (ARM_1, X64_1, X64_17):
        _build(uv_dir, name, None)
    _build(uv_dir, "cpython-3.13.5-linux-x86_64-gnu", "python3.13")
    # A failed reinstall moves on to the next build.
    out = _run(tmp_path, uv_dir, attempts = "2 0", env = {"REQUEST": request_, "REINSTALL_RC": "1"})
    calls = [line for line in out if line.startswith("uv ")]
    assert calls == [f"uv python install --reinstall --no-bin {key}" for key in reinstalled]
    assert out[-2] == ("rc=0" if reinstalled else "rc=2")


def test_the_request_is_read_after_the_other_venv_flags(tmp_path, uv_dir):
    _build(uv_dir, X64_17, None)
    _build(uv_dir, ARM_1, None)
    out = _run(
        tmp_path,
        uv_dir,
        attempts = "2 0",
        env = {
            "VENV_FLAGS": "--python-preference only-managed",
            "REQUEST": "cpython-3.13-linux-x86_64-gnu",
        },
    )
    assert [line for line in out if line.startswith("uv ")] == [
        f"uv python install --reinstall --no-bin {X64_17}"
    ]


@pytest.mark.parametrize("reinstall_rc", ["1", "0"])
def test_a_repair_leaves_the_mirror_state_as_it_found_it(tmp_path, uv_dir, reinstall_rc):
    _build(uv_dir, X64_17, None)
    env = {"REINSTALL_RC": reinstall_rc, "SHOW_SPARE": "1"}
    env |= {"_UNSLOTH_MIRROR_SPARE": "python|M=1", "UV_PYTHON_INSTALL_MIRROR": ""}
    assert _run(tmp_path, uv_dir, attempts = "2 0", env = env)[-1] == "spare=python|M=1 mirror="


def test_uv_s_interpreter_is_under_install_whenever_install_exists(tmp_path, uv_dir):
    _build(uv_dir / X64_17, "install", "python3.13")
    _build(uv_dir, X64_1, "python3.13")
    (uv_dir / X64_1 / "install").mkdir()
    out = _run(tmp_path, uv_dir, attempts = "2 0")
    assert [line for line in out if line.startswith("uv ")] == [
        f"uv python install --reinstall --no-bin {X64_1}"
    ]


@pytest.mark.parametrize("variable", ["UV_WORKING_DIR", "UV_WORKING_DIRECTORY"])
def test_a_relative_store_is_read_from_uvs_working_directory(tmp_path, uv_dir, variable):
    _build(uv_dir, "cpython-3.13.17-linux-x86_64-gnu", None)
    out = _run(
        tmp_path,
        uv_dir,
        attempts = "2 0",
        uv_dir_text = uv_dir.name,
        env = {variable: str(uv_dir.parent)},
    )
    assert "uv python install --reinstall --no-bin cpython-3.13.17-linux-x86_64-gnu" in out


def test_nothing_to_repair_keeps_the_original_failure(tmp_path, uv_dir):
    _build(uv_dir, "cpython-3.13.17-linux-x86_64-gnu", "python3.13")
    _build(uv_dir, "cpython-3.12.12-linux-x86_64-gnu", None)
    assert _run(tmp_path, uv_dir, attempts = "2 0") == [
        "attempt=create venv pydir=",
        "rc=2",
        "final=",
    ]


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
