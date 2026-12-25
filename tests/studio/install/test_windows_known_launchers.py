# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Smart App Control refuses the pip.exe and hf.exe that uv makes, so an install swaps them."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "launchers_install_python_stack", REPO_ROOT / "studio" / "install_python_stack.py"
)
stack = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = stack
_spec.loader.exec_module(stack)

KNOWN = b"MZ known"
UV = b"MZ made by uv for this environment only"
PIPS = ("pip", "pip3", f"pip3.{sys.version_info.minor}")


def _package(
    prefix: Path,
    name: str,
    scripts: str,
    commands: tuple,
    data: bytes = UV,
) -> Path:
    info = prefix / "Lib" / "site-packages" / f"{name}-1.0.dist-info"
    info.mkdir(parents = True, exist_ok = True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(f"[console_scripts]\n{scripts}\n")
    rows = [f"{info.name}/METADATA,,\n", f"{info.name}/RECORD,,\n"]
    for command in commands:
        (prefix / "Scripts" / f"{command}.exe").write_bytes(data)
        rows.append(f"../../Scripts/{command}.exe,sha256=x,{len(data)}\n")
    (info / "RECORD").write_text("".join(rows))
    return info / "RECORD"


@pytest.fixture
def venv(tmp_path, monkeypatch):
    """An environment with pip, hf and setuptools; `started` lists the launchers tried."""
    (tmp_path / "Scripts").mkdir()
    _package(tmp_path, "pip", "pip = pip._internal.cli.main:main", PIPS)
    _package(tmp_path, "huggingface_hub", "hf = huggingface_hub.cli.hf:main", ("hf",))
    _package(tmp_path, "uvicorn", "uvicorn = uvicorn.main:main", ("uvicorn",))
    setuptools = tmp_path / "Lib" / "site-packages" / "setuptools"
    setuptools.mkdir()
    (setuptools / "cli-64.exe").write_bytes(KNOWN)
    started = []

    def starts(command, **_kwargs):
        started.append(command[0])
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(stack.subprocess, "run", starts)
    return tmp_path, started


def _commands(prefix: Path) -> dict:
    return {p.stem: p.read_bytes() for p in (prefix / "Scripts").glob("*.exe")}


def test_only_what_people_type_is_swapped_and_record_follows(venv):
    prefix, started = venv
    other = prefix / "Lib/site-packages/uvicorn-1.0.dist-info/RECORD"
    before = other.read_bytes()
    assert stack._use_known_launchers(prefix) == 4
    assert _commands(prefix) == {**dict.fromkeys((*PIPS, "hf"), KNOWN), "uvicorn": UV}
    assert other.read_bytes() == before
    script = (prefix / "Scripts" / f"{PIPS[2]}-script.py").read_text()
    assert "from pip._internal.cli.main import main\n" in script
    # Python gets the long form of the path from the launcher.
    assert repr("\\\\?\\")[1:-1] in script
    compile(script, "script", "exec")
    # `unsloth studio update` ends with a check of every size in RECORD.
    rows = [
        file
        for dist in distributions(path = [str(prefix / "Lib/site-packages")])
        for file in dist.files
    ]
    assert sum(str(file).endswith("-script.py") for file in rows) == 4
    for file in rows:
        assert file.size is None or file.locate().stat().st_size == file.size


def test_an_update_starts_nothing_and_writes_nothing(venv):
    prefix, started = venv
    stack._use_known_launchers(prefix)
    assert len(started) == 1
    before = {p: p.stat().st_mtime_ns for p in prefix.rglob("*")}
    assert stack._use_known_launchers(prefix) == 0
    assert {p: p.stat().st_mtime_ns for p in prefix.rglob("*")} == before
    # A new pip takes the launcher that hf already uses, without another trial.
    record = _package(prefix, "pip", "pip = pip._internal.cli.main:main", PIPS)
    assert stack._use_known_launchers(prefix) == 3
    assert record.read_text().count("pip-script.py") == 1
    assert len(started) == 1


def test_chat_only_gets_setuptools_first(venv, monkeypatch):
    prefix, _ = venv
    launcher = prefix / "Lib/site-packages/setuptools/cli-64.exe"
    launcher.unlink()
    asked = []
    monkeypatch.setattr(stack, "pip_install_try", lambda *a, **k: asked.append(a[1]) or False)
    assert stack._use_known_launchers(prefix) == 0  # offline
    assert set(_commands(prefix).values()) == {UV}
    monkeypatch.setattr(
        stack, "pip_install_try", lambda *a, **k: asked.append(a[1]) or launcher.write_bytes(KNOWN)
    )
    assert stack._use_known_launchers(prefix) == 4
    assert stack._use_known_launchers(prefix) == 0
    assert asked == ["setuptools"] * 2


def test_a_launcher_that_does_not_start_changes_nothing(venv, monkeypatch):
    prefix, _ = venv

    def refused(command, **_kwargs):
        raise OSError(4551, "refused")

    monkeypatch.setattr(stack.subprocess, "run", refused)
    assert stack._use_known_launchers(prefix) == 0
    assert set(_commands(prefix).values()) == {UV}
    assert not list(prefix.rglob("*-script.py"))
    assert not list(prefix.glob("launcher-*"))


def test_a_launcher_that_started_counts_when_its_folder_cannot_go(venv, monkeypatch):
    prefix, started = venv

    class Held(stack.tempfile.TemporaryDirectory):
        def __exit__(self, *args):
            self._finalizer.detach()
            raise PermissionError(13, "in use")

    monkeypatch.setattr(stack.tempfile, "TemporaryDirectory", Held)
    assert stack._use_known_launchers(prefix) == 4
    assert len(started) == len(list(prefix.glob("launcher-*"))) == 1
    assert stack._use_known_launchers(prefix) == 0
    assert not list(prefix.glob("launcher-*"))


def test_a_running_pip_waits_for_the_next_update(venv, monkeypatch):
    prefix, _ = venv
    real = os.replace

    def refuse(source, target):
        if Path(target).name == "pip.exe":
            raise PermissionError(13, "in use")
        real(source, target)

    monkeypatch.setattr(stack.os, "replace", refuse)
    assert stack._use_known_launchers(prefix) == 3
    assert not list(prefix.rglob("*.part"))
    monkeypatch.setattr(stack.os, "replace", real)
    assert stack._use_known_launchers(prefix) == 1


def test_the_script_names_python_in_ascii():
    assert (
        stack._launcher_python(Path("C:/a b/Scripts")) == f'"{Path("C:/a b/Scripts/python.exe")}"'
    )
    assert stack._launcher_python(Path("C:/J\u00fcrgen/Scripts")) == "Scripts\\python.exe"


@pytest.mark.skipif(sys.platform != "win32", reason = "starts Windows programs")
@pytest.mark.parametrize("folder", ["with a space", "J\u00fcrgen M\u00fcller", "long "])
def test_real_launcher_starts_pip(tmp_path, folder):
    setuptools = Path(pytest.importorskip("setuptools").__file__).parent
    prefix = tmp_path / folder
    if folder == "long ":  # the launcher has room for 255 characters, its script's name included
        prefix = tmp_path / folder.ljust(198 - len(str(tmp_path)), "x")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(prefix)], check = True)
    site = prefix / "Lib" / "site-packages"
    (site / "setuptools").mkdir()
    for name in stack._KNOWN_LAUNCHERS:
        (site / "setuptools" / name).write_bytes((setuptools / name).read_bytes())
    (site / "demo.py").write_text(
        "import sys\ndef main():\n    print(ascii(sys.argv))\n    return 3\n"
    )
    _package(prefix, "pip", "pip = demo:main", PIPS, UV * 1000)
    assert stack._use_known_launchers(prefix) == 3
    for command in PIPS:
        program = prefix / "Scripts" / command
        ran = subprocess.run([f"{program}.exe", "a b", 'c"d'], capture_output = True, text = True)
        want = ascii([str(program), "a b", 'c"d'])
        assert (ran.returncode, ran.stdout.strip()) == (3, want), ran.stderr
    assert not list(prefix.glob("launcher-*"))
