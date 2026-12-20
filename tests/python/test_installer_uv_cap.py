# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""uv 0.14.0 refuses console-script names outside [A-Za-z0-9._-] (astral-sh/uv#23558, no opt-out),
and AMD's rocm-sdk-core ships "amdclang++", so ROCm torch cannot install with it (#24546). The
installers leave such a uv alone and run the pinned uv from Studio's own directory instead."""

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
INSTALL_PS1 = (REPO_ROOT / "install.ps1").read_text(encoding = "utf-8")
SETUP_PS1 = (REPO_ROOT / "studio" / "setup.ps1").read_text(encoding = "utf-8")
needs_sh = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("sh"), reason = "POSIX sh is unavailable"
)
needs_bash = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("bash"), reason = "bash is unavailable"
)
needs_pwsh = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("pwsh"),
    reason = "pwsh with POSIX stubs is unavailable",
)
BASE_PATH = "/usr/bin:/bin"


def _between(source: str, start: str, end: str) -> str:
    begin = source.index(start)
    return source[begin : source.index(end, begin)]


def _function(source: str, name: str) -> str:
    return _between(source, f"{name}() {{", "\n}\n") + "\n}\n"


def _ps_function(source: str, name: str) -> str:
    return _between(source, f"    function {name} {{", "\n    }\n") + "\n    }\n"


def _astral_uv(
    directory: Path,
    version: str,
    name: str = "uv",
) -> Path:
    directory.mkdir(parents = True, exist_ok = True)
    uv = directory / name
    uv.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  --help) printf "Usage: uv [OPTIONS] <COMMAND>\\n\\nCommands:\\n  venv  Create a virtual environment\\n" ;;\n'
        f'  --version) echo "uv {version} (0123456 2026-12-17)" ;;\n'
        "esac\n"
        "exit 0\n"
    )
    uv.chmod(0o755)
    return uv


def _sh(
    script: str,
    env: dict[str, str],
    shell: str = "sh",
) -> dict[str, str]:
    out = subprocess.run(
        [shell, "-c", script], check = True, capture_output = True, text = True, env = env
    ).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def test_both_shells_name_the_same_cap():
    caps = {
        re.search(r'^UV_CAP_VERSION="([^"]+)"$', INSTALL_SH, re.M).group(1),
        re.search(r'^_SETUP_UV_CAP_VERSION="([^"]+)"$', SETUP_SH, re.M).group(1),
        re.search(r'^    \$UvCapVersion = "([^"]+)"$', INSTALL_PS1, re.M).group(1),
        re.search(r'^\$SetupUvCapVersion = "([^"]+)"$', SETUP_PS1, re.M).group(1),
    }
    assert caps == {"0.14.0"}
    pinned = re.search(r'^UV_PINNED_VERSION="([^"]+)"$', INSTALL_SH, re.M).group(1)
    # The pinned uv has to be below the cap, or the fallback refuses the very uv it installs.
    assert tuple(map(int, pinned.split("."))) < (0, 14, 0)


# ── install.sh ──


def _install_checks() -> str:
    return "\n".join(
        [
            _function(INSTALL_SH, "version_ge"),
            re.search(r"^UV_MIN_VERSION=.*$", INSTALL_SH, re.M).group(0),
            re.search(r"^UV_PINNED_VERSION=.*$", INSTALL_SH, re.M).group(0),
            re.search(r"^UV_CAP_VERSION=.*$", INSTALL_SH, re.M).group(0),
            _function(INSTALL_SH, "_uv_signal_target"),
            _function(INSTALL_SH, "_uv_probe_terminate"),
            _function(INSTALL_SH, "_uv_probe_exec"),
            _function(INSTALL_SH, "_uv_is_astral"),
            _function(INSTALL_SH, "_uv_version_ok"),
            _function(INSTALL_SH, "_uv_below_cap"),
        ]
    )


def _install_selection(
    home: Path,
    studio: Path,
    path: str,
    env = None,
) -> dict[str, str]:
    # From the private-dir choice through the decision to install the pinned uv.
    block = _between(INSTALL_SH, '_STUDIO_UV_DIR=""\n', "    # Raising the floor pulled")
    script = f"""
set -e
{_install_checks()}
substep() {{ echo "substep=$1"; }}
_STUDIO_KEEPS_TOOLS=false
STUDIO_HOME='{studio}'
needs=no
{block}
needs=yes
fi
echo "uvdir=$_STUDIO_UV_DIR"
echo "toonew=$_UV_PATH_TOO_NEW"
echo "stale=$_STUDIO_UV_STALE"
echo "needs=$needs"
echo "uv=$(command -v uv || true)"
"""
    child = {"HOME": str(home), "PATH": path, **(env or {})}
    return _sh(script, child)


@needs_sh
def test_install_sh_below_cap():
    script = f"""
{_install_checks()}
for v in 0.13.4 0.13.5 0.13.17 0.14.0 0.14.0-rc.1 0.14.2 1.0.0; do
    printf '#!/bin/sh\\necho "uv %s"\\n' "$v" > "$WORK/uv"; chmod +x "$WORK/uv"
    if _uv_below_cap "$WORK/uv"; then echo "$v=below"; else echo "$v=capped"; fi
done
"""
    work = Path(os.environ.get("TMPDIR", "/tmp"))
    import tempfile

    with tempfile.TemporaryDirectory(dir = work) as tmp:
        found = _sh(script, {"PATH": BASE_PATH, "WORK": tmp})
    assert found == {
        "0.13.4": "below",
        "0.13.5": "below",
        "0.13.17": "below",
        "0.14.0": "capped",
        "0.14.0-rc.1": "capped",
        "0.14.2": "capped",
        "1.0.0": "capped",
    }


@needs_sh
def test_install_sh_sends_the_pinned_uv_beside_studio_behind_uv_014(tmp_path):
    home = tmp_path / "home"
    studio = home / ".unsloth" / "studio"
    mine = _astral_uv(tmp_path / "local bin", "0.14.0")
    path = f"{mine.parent}:{BASE_PATH}"

    found = _install_selection(home, studio, path)
    assert found["uvdir"] == f"{studio}/uv"
    assert found["toonew"] == str(mine)
    assert found["needs"] == "yes"
    assert "rejects AMD ROCm wheels" in found["substep"]

    # Even with UV_INSTALL_DIR set the user's dir is not the destination: it holds their uv.
    found = _install_selection(home, studio, path, {"UV_INSTALL_DIR": str(mine.parent)})
    assert (found["uvdir"], found["needs"]) == (f"{studio}/uv", "yes")

    # A pinned uv left beside Studio by an earlier run is used, with nothing to download.
    _astral_uv(studio / "uv", "0.13.5")
    found = _install_selection(home, studio, path)
    assert (found["uv"], found["needs"], found["stale"]) == (f"{studio}/uv/uv", "no", "false")

    # A copy there at the cap is stale and gets replaced.
    _astral_uv(studio / "uv", "0.14.1")
    found = _install_selection(home, studio, path)
    assert (found["stale"], found["needs"]) == ("true", "yes")


@needs_sh
def test_install_sh_keeps_a_uv_below_the_cap(tmp_path):
    home = tmp_path / "home"
    studio = home / ".unsloth" / "studio"
    mine = _astral_uv(tmp_path / "local bin", "0.13.17")
    found = _install_selection(home, studio, f"{mine.parent}:{BASE_PATH}")
    assert (found["uvdir"], found["toonew"], found["needs"], found["uv"]) == (
        "",
        "",
        "no",
        str(mine),
    )


def test_install_sh_pinned_uv_lands_in_studios_dir_first():
    body = _function(INSTALL_SH, "_uv_install_pinned")
    assert 'for _uip_candidate in "${_STUDIO_UV_DIR:-}" "${UV_INSTALL_DIR:-}"' in body
    # Never written to a profile: Studio's own dir is skipped by the PATH persistence.
    assert '&& [ "$_UNSLOTH_UV_BIN_DIR" != "${_STUDIO_UV_DIR:-}" ]; then' in INSTALL_SH


# ── setup.sh ──


def _setup_helpers() -> str:
    names = [
        "_setup_probe_signal_target",
        "_setup_probe_terminate",
        "_setup_probe_restore_trap",
        "_setup_probe_on_signal",
        "_setup_probe_version",
        "_setup_uv_is_astral",
        "_setup_uv_version_at_least",
        "_setup_uv_at_cap",
        "_setup_uv_mark_too_new",
        "_setup_find_installed_uv",
    ]
    consts = "\n".join(
        re.search(rf"^{name}=.*$", SETUP_SH, re.M).group(0)
        for name in (
            "_SETUP_UV_MIN_VERSION",
            "_SETUP_UV_CAP_VERSION",
            "_SETUP_UV_TOO_NEW",
            "_SETUP_UV_PRIVATE_DIR",
        )
    )
    return consts + "\n" + "\n".join(_function(SETUP_SH, name) for name in names)


def _setup_selection(
    home: Path,
    studio: Path,
    path: str,
    *,
    online = True,
    env = None,
) -> dict[str, str]:
    block = _between(SETUP_SH, "\nUSE_UV=false\n", "\nfast_install() {")
    # The download is stubbed: it lands the pinned uv where the real one computes its destination.
    dest = _between(SETUP_SH, '    _siup_dest="', "\n")[len('    _siup_dest="') :]
    install = (
        f'_setup_install_uv_pinned() {{ _siup_dest="{dest}\n'
        '    [ -n "$_siup_dest" ] || _siup_dest="$HOME/.local/bin"\n'
        '    echo "dest=$_siup_dest"\n'
        + (
            '    mkdir -p "$_siup_dest"; printf \'#!/bin/sh\\ncase "$1" in --help) echo "  venv  x" ;; '
            '--version) echo "uv 0.13.5" ;; esac\\n\' > "$_siup_dest/uv"; chmod +x "$_siup_dest/uv"\n'
            '    export PATH="$_siup_dest:$PATH"; return 0; }\n'
            if online
            else "    return 1; }\n"
        )
    )
    script = f"""
{_setup_helpers()}
step() {{ echo "step=$2"; }}
_mirror_switch() {{ return 1; }}
_setup_uv_fallback_run() {{ return 1; }}
_SIUP_UNFETCHED=false
STAGE_ROOT=""
STUDIO_HOME='{studio}'
{install}
{block}
echo "use=$USE_UV"
echo "uv=$(command -v uv || true)"
echo "unmanaged=${{UV_UNMANAGED_INSTALL:-}}"
"""
    child = {"HOME": str(home), "PATH": path, **(env or {})}
    # setup.sh is a bash script.
    return _sh(script, child, "bash")


@needs_bash
def test_setup_sh_installs_the_pinned_uv_beside_studio_behind_uv_014(tmp_path):
    home = tmp_path / "home"
    studio = home / ".unsloth" / "studio"
    mine = _astral_uv(home / ".local" / "bin", "0.14.0")
    path = f"{mine.parent}:{BASE_PATH}"

    found = _setup_selection(home, studio, path)
    assert found["dest"] == f"{studio}/uv"
    assert found["uv"] == f"{studio}/uv/uv"
    assert found["use"] == "true"
    assert found["unmanaged"] == f"{studio}/uv"
    assert "rejects AMD ROCm wheels" in found["step"]
    # The user's uv is untouched.
    assert "uv 0.14.0" in mine.read_text()

    # UV_INSTALL_DIR pointing at the user's uv does not make it the destination.
    shutil.rmtree(studio)
    found = _setup_selection(home, studio, path, env = {"UV_INSTALL_DIR": str(mine.parent)})
    assert found["dest"] == f"{studio}/uv"
    assert "uv 0.14.0" in mine.read_text()

    # A second run reuses the one beside Studio without downloading.
    found = _setup_selection(home, studio, path)
    assert "dest" not in found
    assert found["uv"] == f"{studio}/uv/uv"


@needs_bash
def test_setup_sh_offline_keeps_uv_014(tmp_path):
    home = tmp_path / "home"
    studio = home / ".unsloth" / "studio"
    mine = _astral_uv(tmp_path / "bin", "0.14.0")
    found = _setup_selection(home, studio, f"{mine.parent}:{BASE_PATH}", online = False)
    assert (found["use"], found["uv"]) == ("true", str(mine))


@needs_bash
def test_setup_sh_keeps_a_uv_below_the_cap(tmp_path):
    home = tmp_path / "home"
    studio = home / ".unsloth" / "studio"
    mine = _astral_uv(tmp_path / "bin", "0.13.17")
    found = _setup_selection(home, studio, f"{mine.parent}:{BASE_PATH}")
    assert (found["use"], found["uv"], found["unmanaged"]) == ("true", str(mine), "")
    assert "dest" not in found


# ── install.ps1 ──


def _ps1_selection(
    tmp_path: Path,
    path_uv_version: str,
    private_version: str | None = None,
):
    funcs = "\n".join(
        _ps_function(INSTALL_PS1, name)
        for name in ("Get-UvExecutableCandidates", "Test-UvVersionOk", "Test-UvCandidateVersion")
    )
    block = _between(
        INSTALL_PS1,
        "    $script:UvPathTooNew = $null\n",
        "    if ($script:StudioPrivateUvStale -or -not (Test-UvVersionOk)) {",
    )
    # install.ps1 joins PATH with ';', Windows' separator; this pwsh runs on POSIX.
    block = block.replace(';$env:PATH"', '$([IO.Path]::PathSeparator)$env:PATH"')
    consts = "\n".join(
        re.search(rf"^    \${name} = .*$", INSTALL_PS1, re.M).group(0)
        for name in ("UvMinVersion", "UvCapVersion", "UvPinnedVersion")
    )
    mine = _astral_uv(tmp_path / "bin", path_uv_version)
    studio = tmp_path / "studio"
    if private_version:
        # uv.exe is what install.ps1 checks by path; POSIX command lookup finds the bare name.
        _astral_uv(studio / "uv", private_version, name = "uv.exe")
        _astral_uv(studio / "uv", private_version)
    script = f"""
$ErrorActionPreference = "Stop"
{consts}
{funcs}
function substep {{ param($m, $c) "substep=$m" }}
$StudioHome = '{studio}'
$script:StudioPrivateUvDir = $null
$script:StudioPrivateUvStale = $false
{block}
"toonew=$($script:UvPathTooNew)"
"dir=$($script:StudioPrivateUvDir)"
"stale=$($script:StudioPrivateUvStale)"
"ok=$(Test-UvVersionOk)"
"exe=$($script:UvExe)"
"""
    env = {"HOME": str(tmp_path), "PATH": f"{mine.parent}:{BASE_PATH}"}
    out = subprocess.run(
        ["pwsh", "-NoProfile", "-NonInteractive", "-Command", script],
        check = True,
        capture_output = True,
        text = True,
        env = env,
        timeout = 120,
    ).stdout
    return mine, studio, dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


@needs_pwsh
def test_install_ps1_points_the_pinned_uv_at_studio_behind_uv_014(tmp_path):
    mine, studio, found = _ps1_selection(tmp_path, "0.14.0")
    assert found["toonew"] == str(mine)
    assert found["dir"] == str(studio / "uv")
    assert found["ok"] == "False"
    assert "rejects AMD ROCm wheels" in found["substep"]


@needs_pwsh
def test_install_ps1_uses_a_pinned_uv_already_beside_studio(tmp_path):
    _, studio, found = _ps1_selection(tmp_path, "0.14.0", private_version = "0.13.5")
    assert (found["ok"], found["stale"]) == ("True", "False")
    assert found["exe"] == str(studio / "uv" / "uv")
    assert "substep" not in found


@needs_pwsh
def test_install_ps1_keeps_a_uv_below_the_cap(tmp_path):
    mine, _, found = _ps1_selection(tmp_path, "0.13.17")
    assert (found["toonew"], found["dir"], found["ok"], found["exe"]) == ("", "", "True", str(mine))


def test_install_ps1_skips_winget_and_the_user_path_for_the_private_dir():
    # winget would upgrade the user's uv; Install-UvFromRelease edits the user PATH only without a private dir.
    assert "if ($script:WingetAvailable -and -not $script:StudioPrivateUvDir) {" in INSTALL_PS1
    assert "-not $env:UV_UNMANAGED_INSTALL -and -not $privateDir) {" in INSTALL_PS1
    # Offline, the too-new uv is still kept rather than failing the install.
    assert "$keptUv = Test-UvVersionOk $UvOfflineMinVersion -Below ''" in INSTALL_PS1


def test_setup_ps1_skips_winget_behind_a_too_new_uv():
    assert (
        "-not $script:UvPinnedInstalled -and -not $script:SetupUvPrivateDir -and (Get-Command winget"
        in SETUP_PS1
    )
