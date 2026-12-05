# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Another program named uv on PATH (a cargo crate's binary, #21474) answers --version with
"uv 1.2.3", so the version check alone took it for astral's uv and `uv venv` then failed. The
installer and setup now ask it for --help, leave it alone, and use a pinned uv beside Studio."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = (REPO_ROOT / "install.sh").read_text(encoding = "utf-8")
SETUP_SH = (REPO_ROOT / "studio" / "setup.sh").read_text(encoding = "utf-8")
needs_sh = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("sh"), reason = "POSIX sh is unavailable"
)
needs_bash = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("bash"), reason = "bash is unavailable"
)
BASE_PATH = "/usr/bin:/bin"


def _between(source: str, start: str, end: str) -> str:
    begin = source.index(start)
    return source[begin : source.index(end, begin)]


def _function(source: str, name: str) -> str:
    return _between(source, f"{name}() {{", "\n}\n") + "\n}\n"


def _astral_uv(directory: Path, version: str = "0.13.5") -> Path:
    directory.mkdir(parents = True, exist_ok = True)
    uv = directory / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  --help) printf "Usage: uv [OPTIONS] <COMMAND>\\n\\nCommands:\\n'
        '  venv  Create a virtual environment\\n" ;;\n'
        f'  --version) echo "uv {version} (0123456 2026-10-21)" ;;\n'
        "esac\n"
        "exit 0\n"
    )
    uv.chmod(0o755)
    return uv


def _other_uv(directory: Path) -> Path:
    """The shape from the report: a clap program that bumps a version number."""
    directory.mkdir(parents = True, exist_ok = True)
    uv = directory / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  --version) echo "uv 1.4.2"; exit 0 ;;\n'
        '  --help) printf "Bump a version\\n\\nUsage: uv [OPTIONS] [NEW_VERSION]\\n"; exit 0 ;;\n'
        "esac\n"
        "echo \"error: unexpected argument '$2' found\" >&2\n"
        "exit 2\n"
    )
    uv.chmod(0o755)
    return uv


def _run(shell: str, script: str, env: dict[str, str]) -> dict[str, str]:
    out = subprocess.run(
        [shell, "-c", script], check = True, capture_output = True, text = True, env = env
    ).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


# ── install.sh ──


def _install_version_check() -> str:
    return "\n".join(
        [
            _function(INSTALL_SH, "version_ge"),
            re.search(r"^UV_MIN_VERSION=.*$", INSTALL_SH, re.M).group(0),
            _function(INSTALL_SH, "_uv_is_astral"),
            _function(INSTALL_SH, "_uv_version_ok"),
        ]
    )


@needs_sh
def test_version_check_refuses_another_program_named_uv(tmp_path):
    other = _other_uv(tmp_path / "cargo")
    astral = _astral_uv(tmp_path / "astral")
    old = _astral_uv(tmp_path / "old", "0.13.3")
    script = f"""
{_install_version_check()}
for uv in '{other}' '{astral}' '{old}'; do
    if _uv_version_ok "$uv"; then echo "$uv=ok"; else echo "$uv=refused"; fi
done
"""
    found = _run("sh", script, {"PATH": BASE_PATH})
    # "uv 1.4.2" clears the 0.13.4 floor; only the --help check stops it.
    assert found == {str(other): "refused", str(astral): "ok", str(old): "refused"}


def _install_uv_dir(
    home: Path,
    studio: Path,
    path: str,
    env = None,
) -> dict[str, str]:
    block = _between(INSTALL_SH, '_STUDIO_UV_DIR=""\n', "if ! command -v uv >/dev/null 2>&1 || ")
    script = f"""
set -e
{_install_version_check()}
_STUDIO_KEEPS_TOOLS=false
STUDIO_HOME='{studio}'
{block}
echo "uvdir=$_STUDIO_UV_DIR"
echo "foreign=$_UV_ON_PATH_FOREIGN"
echo "stale=$_STUDIO_UV_STALE"
echo "uv=$(command -v uv || true)"
"""
    child = {"HOME": str(home), "PATH": path}
    child.update(env or {})
    return _run("sh", script, child)


@needs_sh
def test_another_uv_on_path_sends_the_pinned_uv_beside_studio(tmp_path):
    home = tmp_path / "home"
    studio = home / ".unsloth" / "studio"
    other = _other_uv(tmp_path / "cargo bin")
    path = f"{other.parent}:{BASE_PATH}"

    found = _install_uv_dir(home, studio, path)
    # Not ~/.local/bin, where the pinned install could replace that program.
    assert found["uvdir"] == f"{studio}/uv"
    assert found["foreign"] == str(other)
    assert found["uv"] == str(other)

    # A later run finds the copy it placed and puts it first, so nothing is downloaded again.
    _astral_uv(studio / "uv")
    found = _install_uv_dir(home, studio, path)
    assert (found["uv"], found["stale"]) == (f"{studio}/uv/uv", "false")

    # An explicit destination still wins.
    found = _install_uv_dir(home, studio, path, {"UV_INSTALL_DIR": str(tmp_path / "mine")})
    assert (found["uvdir"], found["foreign"]) == ("", str(other))


@needs_sh
def test_astral_uv_on_path_keeps_the_default_layout(tmp_path):
    home = tmp_path / "home"
    studio = home / ".unsloth" / "studio"
    astral = _astral_uv(tmp_path / "local bin")
    found = _install_uv_dir(home, studio, f"{astral.parent}:{BASE_PATH}")
    assert (found["uvdir"], found["foreign"], found["uv"]) == ("", "", str(astral))
    found = _install_uv_dir(home, studio, BASE_PATH)
    assert (found["uvdir"], found["foreign"]) == ("", "")


def test_studio_uv_dir_is_never_written_to_a_shell_profile():
    # In the user's shells it would shadow their own program named uv; Studio finds it itself.
    persist = _between(
        INSTALL_SH,
        "# Persist uv's destination too, as astral's installer did",
        "_unsloth_conda_env_active",
    )
    assert '[ "$_UNSLOTH_UV_BIN_DIR" != "${_STUDIO_UV_DIR:-}" ]' in persist


def test_install_offline_error_names_the_other_program():
    failure = _between(
        INSTALL_SH,
        'if [ "$_uv_refreshed" = false ] && [ "$_uv_present_before" = false ]; then',
        "exit 1",
    )
    assert "$_UV_ON_PATH_FOREIGN is a different program named uv" in failure


# ── studio/setup.sh (what `unsloth studio update` runs) ──


def _setup_helpers() -> str:
    names = [
        "_setup_probe_signal_target",
        "_setup_probe_terminate",
        "_setup_probe_restore_trap",
        "_setup_probe_on_signal",
        "_setup_probe_version",
        "_setup_uv_is_astral",
        "_setup_uv_version_at_least",
    ]
    floor = re.search(r"^_SETUP_UV_MIN_VERSION=.*$", SETUP_SH, re.M).group(0)
    return "\n".join([floor, *(_function(SETUP_SH, name) for name in names)])


def _setup_path_probe(
    studio: Path,
    path: str,
    env = None,
) -> dict[str, str]:
    block = _between(
        SETUP_SH,
        '_SETUP_UV_PATH_OLD=""\n',
        'if command -v uv &>/dev/null && [ -z "$_SETUP_UV_PATH_OLD" ]; then',
    )
    script = f"""
set -euo pipefail
{_setup_helpers()}
STUDIO_HOME='{studio}'
_SETUP_UV_PATH_OLD=""
{block}
echo "foreign=$_SETUP_UV_PATH_FOREIGN"
echo "old=$_SETUP_UV_PATH_OLD"
echo "unmanaged=${{UV_UNMANAGED_INSTALL:-}}"
"""
    child = {"HOME": str(studio.parent), "PATH": path}
    child.update(env or {})
    return _run("bash", script, child)


@needs_bash
def test_setup_passes_over_another_uv_on_path(tmp_path):
    studio = tmp_path / "studio"
    other = _other_uv(tmp_path / "cargo bin")
    found = _setup_path_probe(studio, f"{other.parent}:{BASE_PATH}")
    assert found == {"foreign": str(other), "old": str(other), "unmanaged": f"{studio}/uv"}

    found = _setup_path_probe(
        studio, f"{other.parent}:{BASE_PATH}", {"UV_INSTALL_DIR": str(tmp_path / "mine")}
    )
    assert (found["foreign"], found["unmanaged"]) == (str(other), "")

    astral = _astral_uv(tmp_path / "local bin")
    found = _setup_path_probe(studio, f"{astral.parent}:{BASE_PATH}")
    assert found == {"foreign": "", "old": "", "unmanaged": ""}


def _setup_final_guard(path: str, foreign: str, unmanaged: str) -> dict[str, str]:
    guard = _between(
        SETUP_SH,
        "# Never hand the rest of setup that other program",
        "# Still on a uv below the floor",
    )
    script = f"""
set -euo pipefail
{_setup_helpers()}
step() {{ :; }}
USE_UV=true
_SETUP_UV_PATH_FOREIGN='{foreign}'
UV_UNMANAGED_INSTALL='{unmanaged}'
{guard}
echo "use_uv=$USE_UV"
echo "uv=$(command -v uv || true)"
"""
    return _run("bash", script, {"PATH": path})


@needs_bash
def test_setup_never_runs_the_other_program(tmp_path):
    other = _other_uv(tmp_path / "cargo bin")
    private = tmp_path / "studio" / "uv"
    path = f"{other.parent}:{BASE_PATH}"

    # No astral uv beside Studio (offline): pip, not the other program.
    found = _setup_final_guard(path, str(other), str(private))
    assert found == {"use_uv": "false", "uv": str(other)}

    _astral_uv(private)
    found = _setup_final_guard(path, str(other), str(private))
    assert found == {"use_uv": "true", "uv": f"{private}/uv"}


# ── Studio backend ──


def test_backend_prefers_the_uv_beside_a_default_install(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO_ROOT / "studio" / "backend"))
    try:
        from utils.paths import storage_roots
    finally:
        sys.path.pop(0)

    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    studio = home / ".unsloth" / "studio"
    monkeypatch.setattr(storage_roots, "studio_root", lambda: studio)
    cargo = tmp_path / "cargo"
    monkeypatch.setenv("PATH", str(cargo))
    monkeypatch.delenv("UV_PYTHON_INSTALL_DIR", raising = False)

    storage_roots._use_studio_uv_tools()
    assert os.environ["PATH"] == str(cargo)

    (studio / "uv").mkdir(parents = True)
    (studio / "uv" / ("uv.exe" if os.name == "nt" else "uv")).write_text("")
    storage_roots._use_studio_uv_tools()
    assert os.environ["PATH"] == str(studio / "uv") + os.pathsep + str(cargo)
    # The default layout's Python store is not moved.
    assert "UV_PYTHON_INSTALL_DIR" not in os.environ
