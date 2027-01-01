# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""#24367: `install.sh --version X` / `install.ps1 --version X` (or UNSLOTH_INSTALL_VERSION)
install unsloth X with the unsloth-zoo it shipped with: the floor X's own metadata declares."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from unsloth_pwsh_runner import run_pwsh

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = REPO_ROOT / "install.sh"
INSTALL_PS1 = REPO_ROOT / "install.ps1"
README = REPO_ROOT / "README.md"

needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason = "needs uv")
needs_sh = pytest.mark.skipif(shutil.which("sh") is None, reason = "POSIX shell unavailable")
PWSH = shutil.which("pwsh") or shutil.which("powershell")
needs_pwsh = pytest.mark.skipif(PWSH is None, reason = "PowerShell unavailable")


def _wheel(
    index: Path,
    name: str,
    version: str,
    requires = (),
) -> None:
    dist = f"{name.replace('-', '_')}-{version}.dist-info"
    meta = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    meta += "".join(f"Requires-Dist: {r}\n" for r in requires)
    path = index / f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(dist + "/METADATA", meta)
        z.writestr(
            dist + "/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        z.writestr(dist + "/RECORD", "")


@pytest.fixture
def release_index(tmp_path, monkeypatch):
    index = tmp_path / "index"
    index.mkdir()
    _wheel(index, "unsloth", "2026.10.6", ["unsloth_zoo>=2026.10.5", "torch>=999"])
    _wheel(index, "unsloth", "2026.10.7", ["unsloth-zoo<2027,>=2026.10.6"])  # floor not first
    _wheel(index, "unsloth", "2026.10.8", ["unsloth-zoo; extra == 'zoo'"])
    # This repo's pyproject.toml declares the floor only under extras.
    _wheel(
        index,
        "unsloth",
        "2026.10.9",
        [
            "unsloth_zoo>=2026.10.6; extra == 'huggingfacenotorch'",
            "unsloth_zoo>=2026.10.6; extra == 'huggingface'",
            "unsloth_zoo[intelgpu]; extra == 'intel-gpu'",
        ],
    )
    for zoo in ("2026.10.5", "2026.10.6", "2026.10.7"):
        _wheel(index, "unsloth-zoo", zoo)
    for key in ("UV_NO_DEPS", "UV_CONSTRAINT", "UV_OVERRIDE", "UV_RESOLUTION", "UV_EXCLUDE_NEWER"):
        monkeypatch.delenv(key, raising = False)
    config = tmp_path / "uv.toml"
    config.write_text(
        "[pip]\nno-index = true\nfind-links = [" + json.dumps(str(index)) + "]\n", encoding = "utf-8"
    )
    monkeypatch.delenv("UV_NO_CONFIG", raising = False)
    monkeypatch.setenv("UV_CONFIG_FILE", str(config))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    return index


def _sh_functions(*names: str) -> str:
    source = INSTALL_SH.read_text(encoding = "utf-8")
    found = [re.search(rf"(?ms)^{name}\(\) \{{.*?^\}}", source) for name in names]
    assert all(found), names
    return "\n".join(m.group(0) for m in found)


def _sh_pin(
    tmp_path: Path,
    version: str,
    wrapper: str = "",
) -> subprocess.CompletedProcess:
    functions = _sh_functions(
        "_pin_fetch_failed", "_pin_probe", "_pin_overridden", "_pin_unsloth_version"
    )
    values = {
        "_VENV_PY": Path(sys.executable).as_posix(),
        "_PIN_VERSION": version,
        "C_ERR": "",
        "_UNSLOTH_FEED_CEILING_MARKER": (tmp_path / "unsloth_feed_ceiling.json").as_posix(),
        "_UNSLOTH_VERSION_PIN_MARKER": (tmp_path / "unsloth_version_pin.json").as_posix(),
        "_unsloth_release_install_spec": "unsloth>=2026.10.7",
        "_unsloth_desktop_install_spec": "",
        "_unsloth_zoo_install_spec": "unsloth-zoo>=2026.10.6",
    }
    script = tmp_path / "pin.sh"
    script.write_text(
        "set -e\n"
        + functions
        + "\n"
        + "\n".join(f"{k}={shlex.quote(v)}" for k, v in values.items())
        + '\nsubstep() { printf "%s\\n" "$1" >&2; }\ntauri_log() { :; }\n'
        # install.sh's run_install_cmd_retry (cache repair + mirror recovery) stands in here; it must fetch.
        + (
            wrapper
            or 'run_install_cmd_retry() { printf "%s\\n" "$1" >&2; shift; "$@" > /dev/null 2>&1; }\n'
        )
        + "_pin_unsloth_version || exit 1\n"
        + 'printf "%s\\n" "$_unsloth_release_install_spec" "$_unsloth_desktop_install_spec" '
        + '"$_unsloth_zoo_install_spec"\n',
        encoding = "utf-8",
    )
    return subprocess.run(["sh", str(script)], capture_output = True, encoding = "utf-8", timeout = 300)


@needs_uv
@needs_sh
@pytest.mark.parametrize(
    "version, zoo",
    [
        ("2026.10.6", "unsloth-zoo==2026.10.5"),
        ("2026.10.7", "unsloth-zoo==2026.10.6"),
        ("2026.10.8", "unsloth-zoo"),
        ("2026.10.9", "unsloth-zoo==2026.10.6"),
    ],
)
def test_sh_pins_the_release_and_the_zoo_it_shipped_with(release_index, tmp_path, version, zoo):
    result = _sh_pin(tmp_path, version)

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == [f"unsloth=={version}", f"unsloth=={version}", zoo]
    assert f"fetch unsloth {version}" in result.stderr
    assert not (tmp_path / "unsloth_version_pin.json").exists()


both_shells = pytest.mark.parametrize(
    "shell", [pytest.param("sh", marks = needs_sh), pytest.param("powershell", marks = needs_pwsh)]
)


def _ps1_function(name: str) -> str:
    source = INSTALL_PS1.read_text(encoding = "utf-8")
    match = re.search(rf"(?ms)^    function {name} \{{.*?^    \}}", source)
    assert match is not None, name
    return match.group(0)


def _venv_with(tmp_path: Path, *packages: str) -> tuple[Path, Path]:
    venv = tmp_path / "venv"
    subprocess.run(["uv", "venv", "--python", sys.executable, str(venv)], check = True)
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if packages:
        subprocess.run(
            ["uv", "pip", "install", "--python", str(python), "--no-deps", *packages], check = True
        )
    return python, venv / "unsloth_version_pin.json"


def _record_version(
    shell: str,
    python: Path,
    marker: Path,
    pin: str = "",
    zoo: str = "unsloth-zoo",
) -> subprocess.CompletedProcess:
    """The installers' own code from reading the installed version up to the pin it leaves."""
    if shell == "sh":
        source = INSTALL_SH.read_text(encoding = "utf-8")
        start = source.index("_installed_package_version_exit=0")
        script = (
            'step() { :; }\nsubstep() { printf "%s\\n" "$1"; }\ntauri_log() { :; }\nC_ERR=\nC_WARN=\n'
            + "_warn_if_unsloth_stayed_behind() { :; }\nPACKAGE_NAME=unsloth\n"
            + _sh_functions("_pin_probe", "_pin_overridden")
            + "\n_VENV_PY=$1\n_PIN_VERSION=$2\n_UNSLOTH_VERSION_PIN_MARKER=$3\n"
            + "_unsloth_zoo_install_spec=$4\n"
            + source[start : source.index("\n\n", start)]
        )
        return subprocess.run(
            ["sh", "-c", script, "probe", python.as_posix(), pin, marker.as_posix(), zoo],
            capture_output = True,
            encoding = "utf-8",
            timeout = 60,
        )
    source = INSTALL_PS1.read_text(encoding = "utf-8")
    start = source.index("$installedPackageVersion = (& $VenvPython")
    script = (
        "function step {}\nfunction substep { param($Text) Write-Output $Text }\n"
        + "function Write-TauriLog {}\nfunction Write-UnslothStayedBehind {}\n"
        + "function Write-StudioLine { param($Text) Write-Output $Text }\n"
        + "function Exit-InstallFailure { exit 1 }\n"
        + _ps1_function("Invoke-PinProbe")
        + "\n"
        + _ps1_function("Exit-PinOverridden").replace("return (Exit-Ins", "(Exit-Ins")
        + "\n$PackageName = 'unsloth'\n$VenvPython = $env:TEST_PYTHON\n"
        + "$VenvDir = Split-Path -Parent $env:TEST_MARKER\n$PinVersion = $env:TEST_PIN\n"
        + "$_unslothZooInstallSpec = $env:TEST_ZOO\n"
        + source[start : source.index("\n\n", start)].replace(
            "return (Exit-PinOverridden $_pinFound.Text)", "Exit-PinOverridden $_pinFound.Text"
        )
        + "\nexit 0\n"
    )
    return run_pwsh(
        [PWSH, "-NoProfile", "-NonInteractive", "-Command", script],
        env = dict(
            os.environ,
            TEST_PYTHON = str(python),
            TEST_MARKER = str(marker),
            TEST_PIN = pin,
            TEST_ZOO = zoo,
        ),
        capture_output = True,
        text = True,
        timeout = 60,
    )


@needs_uv
@both_shells
@pytest.mark.parametrize("requested", ["2026.10.6", "2026.10.6.0"])
def test_marker_uses_installed_version(release_index, tmp_path, shell, requested):
    python, marker = _venv_with(tmp_path, f"unsloth=={requested}", "unsloth-zoo==2026.10.5")
    result = _record_version(shell, python, marker, requested, "unsloth-zoo==2026.10.5")
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(marker.read_text(encoding = "utf-8")) == {"version": "2026.10.6"}


@needs_uv
@both_shells
@pytest.mark.parametrize(
    "installed, found",
    [
        (("2026.10.7", "2026.10.5"), "unsloth 2026.10.7 instead of 2026.10.6"),
        (("2026.10.6", "2026.10.7"), "unsloth-zoo 2026.10.7 instead of 2026.10.5"),
    ],
)
def test_an_overridden_release_is_refused_and_not_pinned(
    release_index, tmp_path, shell, installed, found
):
    python, marker = _venv_with(
        tmp_path, f"unsloth=={installed[0]}", f"unsloth-zoo=={installed[1]}"
    )
    result = _record_version(shell, python, marker, "2026.10.6", "unsloth-zoo==2026.10.5")
    assert result.returncode == 1, result.stdout + result.stderr
    assert found in result.stdout
    assert "UV_OVERRIDE" in result.stdout
    assert not marker.exists()


@needs_uv
@both_shells
@pytest.mark.parametrize("packages", [("unsloth==2026.10.9",), ()])
def test_an_unpinned_install_drops_the_pin_only_once_it_is_there(
    release_index, tmp_path, shell, packages
):
    python, marker = _venv_with(tmp_path, *packages)
    marker.write_text('{"version": "2026.10.6"}', encoding = "utf-8")
    result = _record_version(shell, python, marker)
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.exists() == (not packages)


@needs_uv
@needs_sh
def test_sh_refuses_an_overridden_release_before_installing_it(
    release_index, tmp_path, monkeypatch
):
    override = tmp_path / "override.txt"
    override.write_text("unsloth==2026.10.7\n", encoding = "utf-8")
    monkeypatch.setenv("UV_OVERRIDE", str(override))
    result = _sh_pin(tmp_path, "2026.10.6")

    assert result.returncode == 1
    assert result.stdout == ""
    assert "uv took unsloth 2026.10.7 instead of 2026.10.6" in result.stderr
    assert not list(tmp_path.glob("unsloth-pin.*"))


@needs_uv
@needs_sh
def test_sh_refuses_a_release_the_index_lacks(release_index, tmp_path):
    result = _sh_pin(tmp_path, "2026.10.99")

    assert result.returncode == 1
    # An unreachable index fails the same way, so the message must not name a cause.
    assert "Could not fetch unsloth 2026.10.99; the error above says why" in result.stderr
    assert "not on your package index" not in result.stderr
    assert not list(tmp_path.glob("unsloth-pin.*"))


@needs_sh
def test_sh_interrupted_fetch_leaves_no_download_behind(tmp_path):
    """Ctrl-C ends the script inside the fetch, so only the exit cleanup can remove its directory."""
    init = re.search(
        r"(?ms)^# Clear inherited cleanup targets.*?^trap '_on_install_signal 143' TERM$",
        INSTALL_SH.read_text(encoding = "utf-8"),
    )
    assert init is not None
    marker = shlex.quote((tmp_path / "marker.json").as_posix())
    script = tmp_path / "interrupt.sh"
    script.write_text(
        "set -e\n"
        + _sh_functions(
            "_cleanup_install_temporaries",
            "_on_install_exit",
            "_on_install_signal",
            "_pin_unsloth_version",
        )
        + "\n_restore_studio_venv_replacement() { :; }\n_restore_uv_cache_marker() { :; }\n"
        + init.group(0)
        + f"\n_PIN_VERSION=2026.10.6\n_VENV_PY=python\n_UNSLOTH_FEED_CEILING_MARKER={marker}\n"
        + 'run_install_cmd_retry() { ls -d "$TMPDIR"/unsloth-pin.*; kill -TERM $$; }\n'
        + "_pin_unsloth_version\n",
        encoding = "utf-8",
    )
    result = subprocess.run(
        ["sh", str(script)],
        capture_output = True,
        encoding = "utf-8",
        timeout = 60,
        env = dict(os.environ, TMPDIR = tmp_path.as_posix()),
    )

    assert result.returncode == 143, result.stderr
    assert "unsloth-pin." in result.stdout
    assert not list(tmp_path.glob("unsloth-pin.*"))


@needs_uv
@needs_sh
def test_sh_pin_survives_a_mirror_without_the_release(release_index, tmp_path, monkeypatch):
    """The first fetch hits a stale mirror; only run_install_cmd_retry's PyPI fallback finds X."""
    stale = tmp_path / "stale-mirror"
    stale.mkdir()
    stale_config = tmp_path / "stale-uv.toml"
    stale_config.write_text(
        "[pip]\nno-index = true\nfind-links = [" + json.dumps(str(stale)) + "]\n", encoding = "utf-8"
    )
    real_config = os.environ["UV_CONFIG_FILE"]
    monkeypatch.setenv("UV_CONFIG_FILE", str(stale_config))
    wrapper = (
        'run_install_cmd_retry() { shift; "$@" > /dev/null 2>&1 '
        f'|| UV_CONFIG_FILE={shlex.quote(real_config)} "$@" > /dev/null 2>&1; }}\n'
    )

    result = _sh_pin(tmp_path, "2026.10.6", wrapper)

    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[-1] == "unsloth-zoo==2026.10.5"


def _ps1_floor(version: str, wrapper: str = "") -> str:
    quote = lambda value: "'" + str(value).replace("'", "''") + "'"
    script = (
        '$ErrorActionPreference = "Stop"\n'
        + _ps1_function("Invoke-PinProbe")
        + "\n"
        + _ps1_function("Get-PinnedRelease")
        + f"\n$VenvPython = {quote(sys.executable)}\n$script:UvExe = {quote(shutil.which('uv'))}\n"
        + (
            wrapper
            or "function Invoke-InstallCommandRetry { param([ScriptBlock]$Command, [string]$Label)\n"
            + "    $null = & $Command 2>&1; return $LASTEXITCODE }\n"
        )
        + f"$r = Get-PinnedRelease -Version {quote(version)}\n"
        + 'if ($null -eq $r) { "<null>" } else { "$($r.Exit)[$($r.Text)]" }\n'
    )
    result = run_pwsh(
        [PWSH, "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


@needs_uv
@needs_pwsh
def test_ps1_reads_the_same_zoo_floor(release_index):
    assert _ps1_floor("2026.10.6") == "0[2026.10.5]"
    assert _ps1_floor("2026.10.7") == "0[2026.10.6]"
    assert _ps1_floor("2026.10.8") == "0[]"
    assert _ps1_floor("2026.10.9") == "0[2026.10.6]"
    assert _ps1_floor("2026.10.99") == "<null>"


@needs_uv
@needs_pwsh
def test_ps1_sees_an_overridden_release_before_installing_it(release_index, tmp_path, monkeypatch):
    override = tmp_path / "override.txt"
    override.write_text("unsloth==2026.10.7\n", encoding = "utf-8")
    monkeypatch.setenv("UV_OVERRIDE", str(override))
    assert _ps1_floor("2026.10.6") == "3[unsloth 2026.10.7 instead of 2026.10.6]"


def test_both_installers_probe_a_release_with_the_same_code():
    sh = INSTALL_SH.read_text(encoding = "utf-8")
    probe = re.search(r"(?s)<<'UNSLOTH_PIN_PY'\n(.*?)UNSLOTH_PIN_PY\n", sh)
    assert probe is not None
    assert "$probeCode = @'\n" + probe.group(1) + "'@\n" in INSTALL_PS1.read_text(encoding = "utf-8")


@needs_uv
def test_the_pinned_pair_is_what_uv_installs(release_index, tmp_path):
    out = subprocess.run(
        [
            "uv",
            "pip",
            "compile",
            "--no-deps",
            "--no-header",
            "--no-annotate",
            "-",
        ],
        input = "unsloth==2026.10.6\nunsloth-zoo==2026.10.5\n",
        capture_output = True,
        encoding = "utf-8",
        check = True,
    ).stdout
    assert dict(re.findall(r"^(unsloth(?:-zoo)?)==(\S+)", out, re.MULTILINE)) == {
        "unsloth": "2026.10.6",
        "unsloth-zoo": "2026.10.5",
    }


def _run_install_sh(
    tmp_path: Path,
    *args: str,
    env_extra = None,
) -> subprocess.CompletedProcess:
    env = dict(os.environ, HOME = str(tmp_path / "home"), **(env_extra or {}))
    (tmp_path / "home").mkdir(exist_ok = True)
    return subprocess.run(
        ["sh", str(INSTALL_SH), *args],
        capture_output = True,
        encoding = "utf-8",
        timeout = 60,
        env = env,
        cwd = tmp_path,
    )


@needs_sh
@pytest.mark.parametrize(
    "args, env_extra, message",
    [
        (["--version"], None, "--version requires an unsloth version"),
        (["--version="], None, "--version requires an unsloth version"),
        (
            ["--version", ""],
            {"UNSLOTH_INSTALL_VERSION": "2026.12.8"},
            "--version requires an unsloth version",
        ),
        (["--version", "v0.1.939-beta"], None, "not a Desktop release tag"),
        (["--version=2026.12.8;rm"], None, "must be an unsloth package version"),
        ([], {"UNSLOTH_INSTALL_VERSION": "latest"}, "must be an unsloth package version"),
        (
            ["--version", "2026.12.8", "--package", "roland-sloth"],
            None,
            "cannot be combined with --package",
        ),
        (["--local", "--version", "2026.12.8"], None, "cannot be combined with --local"),
    ],
)
def test_sh_rejects_bad_version_requests_before_installing(tmp_path, args, env_extra, message):
    result = _run_install_sh(tmp_path, *args, env_extra = env_extra)

    assert result.returncode == 1
    assert message in result.stderr
    assert not (tmp_path / "home" / ".unsloth").exists()


@needs_pwsh
@pytest.mark.parametrize(
    "args, message",
    [
        (["--version"], "--version requires an unsloth version"),
        (["--version="], "--version requires an unsloth version"),
        (["--version", "v0.1.939-beta"], "not a Desktop release tag"),
        (["--version=2026.12.8;rm"], "must be an unsloth package version"),
        (
            ["--version", "2026.12.8", "--package", "roland-sloth"],
            "cannot be combined with --package",
        ),
    ],
)
def test_ps1_rejects_bad_version_requests(args, message):
    result = run_pwsh(
        [PWSH, "-NoProfile", "-NonInteractive", "-File", str(INSTALL_PS1), *args],
        capture_output = True,
        text = True,
        timeout = 60,
    )

    assert result.returncode != 0
    assert message in result.stdout + result.stderr


def test_every_with_deps_install_carries_the_pinned_zoo():
    """Those installs name only unsloth; without the zoo spec they would take the newest zoo."""
    sh = INSTALL_SH.read_text(encoding = "utf-8")
    ps1 = INSTALL_PS1.read_text(encoding = "utf-8")
    assert sh.count('-- "$_unsloth_install_pkg" ${_PIN_VERSION:+"$_unsloth_zoo_install_spec"}') == 3
    assert '-- "$_unsloth_install_pkg"\n' not in sh
    assert ps1.count('-- "$_unslothPkg" @_pinnedZooArgs "$_typerCapSpec"') == 4
    assert '-- "$_unslothPkg" "$_typerCapSpec"' not in ps1
    assert re.search(
        r'if \[ -n "\$_PIN_VERSION" \]; then\n    _pin_unsloth_version \|\| exit 1\nelse\n'
        r"    _read_newest_unsloth\n    _relax_unsloth_floors_to_index\nfi",
        sh,
    )


@needs_pwsh
@pytest.mark.parametrize(
    "pin, expected",
    [
        ("2026.12.8", ["unsloth==2026.12.8", "unsloth-zoo==2026.12.6", "typer<1"]),
        ("", ["unsloth", "typer<1"]),
    ],
)
def test_ps1_passes_the_pinned_zoo_as_one_argument(tmp_path, pin, expected):
    """PowerShell unrolls a one-item array to a string, and splatting a string passes each character."""
    source = INSTALL_PS1.read_text(encoding = "utf-8")
    assignment = re.search(r"(?m)^ +(\S*\$_pinnedZooArgs = .+)$", source)
    calls = re.findall(r"\{ & \$script:UvExe (pip install [^\n]*@_pinnedZooArgs[^\n]*?) \}", source)
    assert assignment is not None
    assert len(calls) == 4
    dump = tmp_path / "dump.py"
    dump.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding = "utf-8")
    quote = lambda value: "'" + str(value).replace("'", "''") + "'"
    script = (
        '$ErrorActionPreference = "Stop"\n'
        + f"$PinVersion = {quote(pin)}\n$_unslothPkg = {quote(expected[0])}\n"
        + "$_unslothZooInstallSpec = 'unsloth-zoo==2026.12.6'\n$_typerCapSpec = 'typer<1'\n"
        + "$VenvPython = 'python'\n$script:TorchOverridesFile = 'overrides.txt'\n"
        + assignment.group(1)
        + "\n"
        + "".join(f"& {quote(sys.executable)} {quote(dump)} {call}\n" for call in calls)
    )
    result = run_pwsh(
        [PWSH, "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output = True,
        text = True,
        timeout = 60,
    )

    assert result.returncode == 0, result.stderr
    argvs = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("[")]
    assert [argv[argv.index("--") + 1 :] for argv in argvs] == [expected] * 4


def test_the_version_pin_is_documented():
    readme = README.read_text(encoding = "utf-8")
    assert "UNSLOTH_INSTALL_VERSION=" in readme
    assert "--version 2026.12.8" in readme


def test_desktop_gate_and_installers_agree_on_the_pin_marker():
    """managed.rs spares a pinned backend only by this file name and its "version" key."""
    managed = (REPO_ROOT / "studio" / "src-tauri" / "src" / "preflight" / "managed.rs").read_text(
        encoding = "utf-8"
    )
    sh = INSTALL_SH.read_text(encoding = "utf-8")
    ps1 = INSTALL_PS1.read_text(encoding = "utf-8")
    assert 'const VERSION_PIN_MARKER: &str = "unsloth_version_pin.json";' in managed
    assert '_UNSLOTH_VERSION_PIN_MARKER="$VENV_DIR/unsloth_version_pin.json"' in sh
    assert ps1.count('(Join-Path $VenvDir "unsloth_version_pin.json")') == 2


@needs_sh
@pytest.mark.parametrize("pin, expected", [("2026.12.8", "unsloth==2026.12.8"), ("", "unsloth")])
def test_apple_silicon_overrides_come_from_the_pinned_release(tmp_path, pin, expected):
    """Overrides from the newest release would impose its dependency pins on the older one."""
    args_file = tmp_path / "args.txt"
    script = tmp_path / "bootstrap.sh"
    script.write_text(
        "set -e\n"
        + _sh_functions("_bootstrap_packaged_mlx_override")
        + "\nOS=macos\n_ARCH=arm64\nSKIP_TORCH=false\nPACKAGE_NAME=unsloth\n"
        + f"_PIN_VERSION={shlex.quote(pin)}\n_VENV_PY={shlex.quote(Path(sys.executable).as_posix())}\n"
        + "unset UV_OVERRIDE _OVERRIDES_FILE\nC_WARN=\n"
        + "substep() { :; }\n"
        + f'run_install_cmd_retry() {{ shift; printf "%s\\n" "$@" > {shlex.quote(args_file.as_posix())}; }}\n'
        + "_bootstrap_packaged_mlx_override\n",
        encoding = "utf-8",
    )
    result = subprocess.run(["sh", str(script)], capture_output = True, encoding = "utf-8", timeout = 60)

    assert result.returncode == 0, result.stderr
    args = args_file.read_text(encoding = "utf-8").split()
    assert args[args.index("--") + 1 :] == [expected]


@needs_sh
@pytest.mark.parametrize("pin", ["2026.10.99", ""])
def test_apple_silicon_names_the_pinned_release_it_could_not_fetch(tmp_path, pin):
    script = tmp_path / "bootstrap.sh"
    script.write_text(
        "set -e\n"
        + _sh_functions("_pin_fetch_failed", "_bootstrap_packaged_mlx_override")
        + "\nOS=macos\n_ARCH=arm64\nSKIP_TORCH=false\nPACKAGE_NAME=unsloth\nC_ERR=\n"
        + f"_PIN_VERSION={shlex.quote(pin)}\n_VENV_PY=python\nunset UV_OVERRIDE _OVERRIDES_FILE\n"
        + 'substep() { printf "%s\\n" "$1" >&2; }\ntauri_log() { :; }\n'
        + "run_install_cmd_retry() { return 2; }\n"
        + "_bootstrap_packaged_mlx_override\necho continued\n",
        encoding = "utf-8",
    )
    result = subprocess.run(["sh", str(script)], capture_output = True, encoding = "utf-8", timeout = 60)

    assert result.returncode == 2
    assert "continued" not in result.stdout
    assert ("Could not fetch unsloth 2026.10.99" in result.stderr) == bool(pin)
    assert ("Could not fetch" in result.stderr) == bool(pin)


def test_ps1_reports_a_failed_fetch_without_naming_a_cause():
    ps1 = INSTALL_PS1.read_text(encoding = "utf-8")
    assert "Could not fetch unsloth $PinVersion; the error above says why" in ps1
    assert "not on your package index" not in ps1


@needs_uv
@needs_pwsh
def test_ps1_pin_survives_a_mirror_without_the_release(release_index, tmp_path, monkeypatch):
    stale = tmp_path / "stale-mirror"
    stale.mkdir()
    stale_config = tmp_path / "stale-uv.toml"
    stale_config.write_text(
        "[pip]\nno-index = true\nfind-links = [" + json.dumps(str(stale)) + "]\n", encoding = "utf-8"
    )
    real_config = os.environ["UV_CONFIG_FILE"].replace("'", "''")
    monkeypatch.setenv("UV_CONFIG_FILE", str(stale_config))
    wrapper = (
        "function Invoke-InstallCommandRetry { param([ScriptBlock]$Command, [string]$Label)\n"
        + "    $null = & $Command 2>&1; if ($LASTEXITCODE -eq 0) { return 0 }\n"
        + f"    $env:UV_CONFIG_FILE = '{real_config}'; $null = & $Command 2>&1; return $LASTEXITCODE }}\n"
    )

    assert _ps1_floor("2026.10.6", wrapper) == "0[2026.10.5]"
