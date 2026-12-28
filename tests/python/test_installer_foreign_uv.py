# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A different program named uv (#21474) must not pass as astral's uv just because it answers --version."""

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


def _install_version_check() -> str:
    return "\n".join(
        [
            _function(INSTALL_SH, "version_ge"),
            re.search(r"^UV_MIN_VERSION=.*$", INSTALL_SH, re.M).group(0),
            re.search(r"^UV_CAP_VERSION=.*$", INSTALL_SH, re.M).group(0),
            _function(INSTALL_SH, "_uv_signal_target"),
            _function(INSTALL_SH, "_uv_probe_terminate"),
            _function(INSTALL_SH, "_uv_probe_exec"),
            _function(INSTALL_SH, "_uv_is_astral"),
            _function(INSTALL_SH, "_uv_version_ok"),
            _function(INSTALL_SH, "_uv_below_cap"),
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
    assert found["uvdir"] == f"{studio}/uv"
    assert found["foreign"] == str(other)
    assert found["uv"] == str(other)

    _astral_uv(studio / "uv")
    found = _install_uv_dir(home, studio, path)
    assert (found["uv"], found["stale"]) == (f"{studio}/uv/uv", "false")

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
        INSTALL_SH,
        'if [ -n "$_UV_PATH_FOREIGN" ] && ! _uv_is_astral uv; then',
        "\n_configure_uv_cache",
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
    done = _install_final_check(
        path, {"_UV_PATH_FOREIGN": str(other), "UV_INSTALL_DIR": str(mine.parent)}
    )
    assert (done.returncode, done.stdout.strip().splitlines()[-1]) == (0, f"uv={mine}")
    done = _install_final_check(path, {"_UV_PATH_FOREIGN": str(other)})
    assert done.returncode == 1
    assert f"step=the uv at {other} is a different program" in done.stdout


def _no_mktemp(directory: Path) -> Path:
    """A host where mktemp fails, for example a read-only or full TMPDIR."""
    directory.mkdir(parents = True, exist_ok = True)
    stub = directory / "mktemp"
    stub.write_text("#!/bin/sh\necho 'mktemp: cannot create temp file' >&2\nexit 1\n")
    stub.chmod(0o755)
    return directory


@needs_bash
def test_a_uv_that_cannot_be_checked_is_not_trusted(tmp_path):
    # With no temp file the --help probe cannot run, so neither script may take the uv on trust.
    other = _other_uv(tmp_path / "cargo")
    astral = _astral_uv(tmp_path / "astral")
    path = f"{_no_mktemp(tmp_path / 'broken')}:{BASE_PATH}"
    script = f"""
{_install_version_check()}
{_setup_helpers()}
for uv in '{other}' '{astral}'; do
    if _uv_version_ok "$uv"; then echo "install:$uv=ok"; else echo "install:$uv=refused"; fi
    if _setup_uv_is_astral "$uv"; then echo "setup:$uv=ok"; else echo "setup:$uv=refused"; fi
done
echo "install_unchecked=$_UV_ASTRAL_UNCHECKED"
echo "setup_unchecked=$_SETUP_UV_ASTRAL_UNCHECKED"
"""
    found = _run("bash", script, {"PATH": path})
    assert found == {
        f"install:{other}": "refused",
        f"setup:{other}": "refused",
        f"install:{astral}": "refused",
        f"setup:{astral}": "refused",
        "install_unchecked": "true",
        "setup_unchecked": "true",
    }


@needs_sh
def test_install_says_the_uv_went_unchecked_without_mktemp(tmp_path):
    other = _other_uv(tmp_path / "cargo bin")
    path = f"{_no_mktemp(tmp_path / 'broken')}:{other.parent}:{BASE_PATH}"
    done = _install_final_check(path, {"_UV_PATH_FOREIGN": str(other)})
    assert done.returncode == 1
    assert f"step=the uv at {other} could not be checked (mktemp failed)" in done.stdout


@needs_bash
def test_setup_falls_back_to_pip_without_mktemp(tmp_path):
    other = _other_uv(tmp_path / "cargo bin")
    private = tmp_path / "studio" / "uv"
    _astral_uv(private)
    path = f"{_no_mktemp(tmp_path / 'broken')}:{other.parent}:{BASE_PATH}"
    found = _setup_final_guard(path, str(other), str(private))
    assert (found["use_uv"], found["exe"]) == ("false", "")
    assert "ran" not in found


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
    persist = _between(
        INSTALL_SH,
        'if [ -n "${_UNSLOTH_UV_BIN_DIR:-}" ] \\\n',
        "_unsloth_conda_env_active",
    )
    assert '[ "$_UNSLOTH_UV_BIN_DIR" != "${_STUDIO_UV_DIR:-}" ]' in persist


def test_install_offline_error_names_the_other_program():
    failure = _between(
        INSTALL_SH,
        'if [ "$_uv_refreshed" = false ] && [ "$_uv_present_before" = false ]; then',
        "exit 1",
    )
    assert "could not download uv; the uv at $_UV_PATH_FOREIGN $_uv_foreign_why" in failure
    assert '_uv_foreign_why="is a different program"' in failure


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


@needs_bash
def test_setup_keeps_another_uv_found_off_path(tmp_path):
    studio = tmp_path / "studio"
    other = _other_uv(tmp_path / ".local" / "bin")
    script = f"""
set -euo pipefail
{_setup_helpers()}
{_function(SETUP_SH, "_setup_find_installed_uv")}
STUDIO_HOME='{studio}'
_SETUP_UV_PATH_FOREIGN=""
_setup_find_installed_uv && echo "found=$_SETUP_UV_DIR" || echo "found="
echo "foreign=$_SETUP_UV_PATH_FOREIGN"
echo "unmanaged=${{UV_UNMANAGED_INSTALL:-}}"
"""
    found = _run("bash", script, {"HOME": str(tmp_path), "PATH": BASE_PATH})
    assert found == {"found": "", "foreign": str(other), "unmanaged": f"{studio}/uv"}

    found = _run(
        "bash",
        script,
        {"HOME": str(tmp_path), "PATH": BASE_PATH, "UV_INSTALL_DIR": str(tmp_path / "mine")},
    )
    assert (found["foreign"], found["unmanaged"]) == (str(other), "")

    # A later run reuses the pinned uv the first one put beside Studio.
    _astral_uv(studio / "uv")
    found = _run("bash", script, {"HOME": str(tmp_path), "PATH": BASE_PATH})
    assert found == {"found": f"{studio}/uv", "foreign": str(other), "unmanaged": f"{studio}/uv"}


def _setup_final_guard(
    path: str,
    foreign: str,
    unmanaged: str,
    venv: str = "",
) -> dict[str, str]:
    guard = _between(
        SETUP_SH,
        '_SETUP_UV_EXE=""\n',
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
    venv = tmp_path / "venv"
    other = _other_uv(venv / "bin")
    private = tmp_path / "studio" / "uv"
    _astral_uv(private)
    found = _setup_final_guard(f"{venv}/bin:{BASE_PATH}", str(other), str(private), str(venv))
    assert found == {"use_uv": "true", "exe": f"{private}/uv", "uv": str(other), "ran": "astral"}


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
    assert "UV_PYTHON_INSTALL_DIR" not in os.environ
