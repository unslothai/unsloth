# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A different program named uv on PATH (a cargo crate's binary, #21474) answers --version with
"uv 1.2.3", so the version check alone took it for astral's uv and `uv venv` then failed. The
installer and setup now ask it for --help, leave it alone, and use a pinned uv beside Studio."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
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
    """Answers --help as astral's uv does: CLICOLOR_FORCE colours the subcommand name unless
    NO_COLOR is set, and a narrow COLUMNS wraps its description onto the next line."""
    directory.mkdir(parents = True, exist_ok = True)
    uv = directory / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        "  --help)\n"
        "    name=venv\n"
        '    if [ -n "${CLICOLOR_FORCE:-}" ] && [ -z "${NO_COLOR:-}" ]; then\n'
        "      name=$(printf '\\033[1m\\033[36mvenv\\033[0m')\n"
        "    fi\n"
        '    printf "Usage: uv [OPTIONS] <COMMAND>\\n\\nCommands:\\n"\n'
        '    if [ "${COLUMNS:-100}" -lt 60 ]; then\n'
        '      printf "  %s       Create a virtual\\n             environment\\n" "$name"\n'
        "    else\n"
        '      printf "  %s       Create a virtual environment\\n" "$name"\n'
        "    fi ;;\n"
        f'  --version) echo "uv {version} (0123456 2026-10-21)" ;;\n'
        '  pip) echo "ran=astral" ;;\n'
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
            _function(INSTALL_SH, "_uv_signal_target"),
            _function(INSTALL_SH, "_uv_probe_terminate"),
            _function(INSTALL_SH, "_uv_probe_exec"),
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


@needs_bash
@pytest.mark.parametrize(
    "env",
    [{"COLUMNS": "40"}, {"CLICOLOR_FORCE": "1"}, {"COLUMNS": "40", "CLICOLOR_FORCE": "1"}],
    ids = ["narrow", "coloured", "narrow-coloured"],
)
def test_a_narrow_or_coloured_help_is_still_astrals(tmp_path, env):
    # uv wraps --help to COLUMNS and colours it under CLICOLOR_FORCE, so the description cannot be
    # matched; the venv subcommand's own line still can.
    other = _other_uv(tmp_path / "cargo")
    astral = _astral_uv(tmp_path / "astral")
    script = f"""
{_install_version_check()}
{_setup_helpers()}
for uv in '{other}' '{astral}'; do
    if _uv_version_ok "$uv"; then echo "install:$uv=ok"; else echo "install:$uv=refused"; fi
    if _setup_uv_is_astral "$uv"; then echo "setup:$uv=ok"; else echo "setup:$uv=refused"; fi
done
"""
    found = _run("bash", script, {"PATH": BASE_PATH, **env})
    assert found == {
        f"install:{other}": "refused",
        f"setup:{other}": "refused",
        f"install:{astral}": "ok",
        f"setup:{astral}": "ok",
    }


def _install_uv_dir(
    home: Path,
    studio: Path,
    path: str,
    env: dict[str, str] | None = None,
) -> dict[str, str]:
    block = _between(INSTALL_SH, '_STUDIO_UV_DIR=""\n', "if ! command -v uv >/dev/null 2>&1 || ")
    script = f"""
set -e
{_install_version_check()}
_STUDIO_KEEPS_TOOLS=false
STUDIO_HOME='{studio}'
{block}
echo "uvdir=$_STUDIO_UV_DIR"
echo "foreign=$_UV_PATH_FOREIGN"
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


@needs_sh
def test_a_copy_left_beside_studio_is_kept_fresh(tmp_path):
    # PATH has astral's uv again, but Studio still puts its own copy first at runtime.
    home = tmp_path / "home"
    studio = home / ".unsloth" / "studio"
    astral = _astral_uv(tmp_path / "local bin")
    path = f"{astral.parent}:{BASE_PATH}"
    _astral_uv(studio / "uv", "0.13.3")
    found = _install_uv_dir(home, studio, path)
    assert (found["uvdir"], found["stale"]) == (f"{studio}/uv", "true")
    _astral_uv(studio / "uv")
    found = _install_uv_dir(home, studio, path)
    assert (found["stale"], found["uv"]) == ("false", f"{studio}/uv/uv")


def _install_final_check(path: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    check = _between(
        INSTALL_SH, "# Whatever installed uv above, the one that runs next", "\n_configure_uv_cache"
    )
    script = f"""
set -e
{_install_version_check()}
tauri_log() {{ :; }}
step() {{ echo "step=$2"; }}
substep() {{ :; }}
{check}
echo "uv=$(command -v uv)"
"""
    return subprocess.run(
        ["sh", "-c", script], capture_output = True, text = True, env = {"PATH": path, **env}
    )


@needs_sh
def test_install_never_goes_on_with_the_other_program(tmp_path):
    other = _other_uv(tmp_path / "cargo bin")
    mine = _astral_uv(tmp_path / "mine")
    path = f"{other.parent}:{BASE_PATH}"
    # astral's script installed into a UV_INSTALL_DIR that is not on PATH.
    done = _install_final_check(
        path, {"_UV_PATH_FOREIGN": str(other), "UV_INSTALL_DIR": str(mine.parent)}
    )
    assert (done.returncode, done.stdout.strip().splitlines()[-1]) == (0, f"uv={mine}")
    # Nowhere to find astral's uv: stop with a clear message, not at `uv venv`.
    done = _install_final_check(path, {"_UV_PATH_FOREIGN": str(other)})
    assert done.returncode == 1
    assert f"step=the uv at {other} is a different program" in done.stdout


def _slow_help_uv(directory: Path, body: str) -> Path:
    directory.mkdir(parents = True, exist_ok = True)
    uv = directory / "uv"
    uv.write_text(
        f'#!/bin/sh\ncase "$1" in --help) {body} ;; *) echo "uv 0.13.5" ;; esac\nexit 0\n'
    )
    uv.chmod(0o755)
    return uv


@needs_bash
@pytest.mark.parametrize("script", ["install", "setup"])
def test_the_help_probe_is_bounded(tmp_path, script):
    hangs = _slow_help_uv(tmp_path / "hangs", "sleep 30")
    # A child that keeps stdout open: the hang a $() capture would wait on.
    lingers = _slow_help_uv(
        tmp_path / "lingers", 'echo "  venv  Create a virtual environment"; sleep 30 &'
    )
    helpers = _install_version_check() if script == "install" else _setup_helpers()
    check = "_uv_is_astral" if script == "install" else "_setup_uv_is_astral"
    body = f"""
{helpers}
for uv in '{hangs}' '{lingers}'; do
    if {check} "$uv"; then echo "$uv=astral"; else echo "$uv=other"; fi
done
"""
    env = {"PATH": BASE_PATH, "_UV_PROBE_SECONDS": "2", "_SETUP_PROBE_SECONDS": "2"}
    started = time.monotonic()
    found = _run("bash", body, env)
    assert time.monotonic() - started < 20
    assert found == {str(hangs): "other", str(lingers): "astral"}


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
    assert "the uv at $_UV_PATH_FOREIGN is a different program" in failure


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
    env: dict[str, str] | None = None,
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


def _setup_final_guard(
    path: str,
    foreign: str,
    unmanaged: str,
    venv: str = "",
) -> dict[str, str]:
    guard = _between(
        SETUP_SH,
        "# Never hand the rest of setup that other program",
        "# Still on a uv below the floor",
    )
    script = f"""
set -euo pipefail
{_setup_helpers()}
{_function(SETUP_SH, "fast_install")}
step() {{ :; }}
USE_UV=true
_SETUP_UV_DIR=""
_SETUP_UV_PATH_FOREIGN='{foreign}'
UV_UNMANAGED_INSTALL='{unmanaged}'
VIRTUAL_ENV='{venv}'
{guard}
echo "use_uv=$USE_UV"
echo "exe=$_SETUP_UV_EXE"
echo "uv=$(command -v uv || true)"
if [ "$USE_UV" = true ]; then fast_install some-package 2>/dev/null || echo "ran=other"; fi
"""
    return _run("bash", script, {"PATH": path})


@needs_bash
def test_setup_never_runs_the_other_program(tmp_path):
    other = _other_uv(tmp_path / "cargo bin")
    private = tmp_path / "studio" / "uv"
    path = f"{other.parent}:{BASE_PATH}"

    # No astral uv beside Studio (offline): pip, not the other program.
    found = _setup_final_guard(path, str(other), str(private))
    assert found == {"use_uv": "false", "exe": "", "uv": str(other)}

    _astral_uv(private)
    found = _setup_final_guard(path, str(other), str(private))
    assert found == {
        "use_uv": "true",
        "exe": f"{private}/uv",
        "uv": f"{private}/uv",
        "ran": "astral",
    }


@needs_bash
def test_setup_runs_astral_uv_even_behind_the_venvs_bin(tmp_path):
    # The venv's bin goes back in front of the uv setup chose, so a uv there wins by name; setup
    # runs astral's by its path instead.
    venv = tmp_path / "venv"
    other = _other_uv(venv / "bin")
    private = tmp_path / "studio" / "uv"
    _astral_uv(private)
    found = _setup_final_guard(f"{venv}/bin:{BASE_PATH}", str(other), str(private), str(venv))
    assert found == {"use_uv": "true", "exe": f"{private}/uv", "uv": str(other), "ran": "astral"}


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
