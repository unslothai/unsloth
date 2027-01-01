# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name

REPO_ROOT = Path(__file__).resolve().parents[3]
REQUIREMENTS = REPO_ROOT / "studio" / "backend" / "requirements"


def _pins(file, name, platform, machine, python):
    if file == "pyproject.toml":
        text = (REPO_ROOT / file).read_text(encoding = "utf-8")
        found = re.findall(rf'^\s*"({name}\b[^"]*)"', text, re.MULTILINE)
    else:
        lines = (REQUIREMENTS / file).read_text(encoding = "utf-8").splitlines()
        found = [line for line in lines if re.match(rf"{name}\b", line)]
    env = {"sys_platform": platform, "platform_machine": machine, "python_version": python}
    pins = [Requirement(line) for line in found]
    return [str(pin.specifier) for pin in pins if not pin.marker or pin.marker.evaluate(env)]


@pytest.mark.parametrize("file", ["studio.txt", "pyproject.toml"])
@pytest.mark.parametrize(
    "platform, machine, python, pins",
    [
        ("win32", "AMD64", "3.13", ["==2.0.2"]),
        ("win32", "AMD64", "3.10", ["==2.0.2"]),
        ("win32", "ARM64", "3.13", ["==2.0.2"]),
        # primp 2 needs Python 3.10; Smart App Control is Windows-only.
        ("win32", "AMD64", "3.9", []),
        ("linux", "x86_64", "3.13", []),
        ("darwin", "arm64", "3.13", []),
    ],
)
def test_web_search_on_windows_gets_a_primp_that_loads(file, platform, machine, python, pins):
    assert _pins(file, "primp", platform, machine, python) == pins


@pytest.mark.parametrize("python", ["3.12", "3.13", "3.14"])
def test_chat_only_numpy_loads_on_windows_arm64(python):
    assert _pins("no-torch-runtime.txt", "numpy", "win32", "ARM64", python) == ["==2.5.5"]


@pytest.mark.parametrize(
    "machine, python, pins",
    [
        ("ARM64", "3.13", ["!=19.2.0,>=17.0.0", "==19.1.0"]),
        ("ARM64", "3.11", ["!=19.2.0,>=17.0.0"]),  # 19.1.0 needs Python 3.12
        ("AMD64", "3.13", ["<16"]),
    ],
)
def test_pyav_on_windows_arm64_is_one_that_loads(machine, python, pins):
    assert _pins("single-env/constraints.txt", "av", "win32", machine, python) == pins


WINDOWS = [
    {
        "sys_platform": "win32",
        "platform_system": "Windows",
        "platform_machine": machine,
        "python_version": python,
        "extra": "",
    }
    for machine in ("AMD64", "ARM64")
    for python in ("3.12", "3.13", "3.14")
]


def _file_rows(path):
    for line in path.read_text(encoding = "utf-8").splitlines():
        line = re.split(r"(?:^|\s)#", line)[0].strip()
        if line and not line.startswith("-") and "git+" not in line:
            yield Requirement(line)


def _live(rows, env):
    for row in rows:
        if row.marker is None or row.marker.evaluate(env):
            yield canonicalize_name(row.name), row.specifier


def _exact(specifier):
    return [part.version for part in specifier if part.operator == "=="]


@pytest.mark.parametrize(
    "env", WINDOWS, ids = lambda env: env["platform_machine"] + env["python_version"]
)
def test_no_requirement_file_fights_the_windows_versions(env):
    """Versions differing from constraints.txt fail the install."""
    fixed = dict(_live(_file_rows(REQUIREMENTS / "single-env" / "constraints.txt"), env))
    clashes = []
    for path in sorted(REQUIREMENTS.rglob("*.txt")):
        if "engines" in path.parts or path.name == "constraints.txt":
            continue
        for name, wanted in _live(_file_rows(path), env):
            allowed = fixed.get(name)
            if allowed is not None and not all(
                [allowed.contains(v) for v in _exact(wanted)]
                + [wanted.contains(v) for v in _exact(allowed)]
            ):
                clashes.append(f"{path.name}: {name}{wanted} against {allowed}")
    assert not clashes


@pytest.mark.parametrize(
    "env", WINDOWS, ids = lambda env: env["platform_machine"] + env["python_version"]
)
def test_pip_limits_are_the_versions_of_studio(env):
    fixed = dict(_live(_file_rows(REQUIREMENTS / "single-env" / "constraints.txt"), env))
    tomllib = pytest.importorskip("tomllib")
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding = "utf-8"))["project"]
    extras = project["optional-dependencies"]
    rows = extras["windows-limits"] + extras["studio-windows-limits"]
    rows += [
        row for row in project["dependencies"] if "<=" in row and "sys_platform == 'win32'" in row
    ]
    limits = dict(_live(map(Requirement, rows), env))
    assert len(limits) > 25
    for name, limit in limits.items():
        (top,) = [part.version for part in limit if part.operator == "<="]
        studio = [part.version for part in fixed[name] if part.operator in ("==", "<=")]
        assert studio == [top], f"{name}: pip up to {top}, Studio {studio}"


@pytest.mark.parametrize(
    "env", WINDOWS, ids = lambda env: env["platform_machine"] + env["python_version"]
)
@pytest.mark.parametrize("file", ["single-env/constraints.txt", "no-torch-runtime.txt"])
def test_an_update_leaves_the_pyyaml_of_an_older_installation(file, env):
    """Up to 2026.8.22, `unsloth.exe` loads PyYAML, which can block an update."""
    allowed = dict(_live(_file_rows(REQUIREMENTS / file), env))["pyyaml"]
    assert allowed.contains("6.0.3")
    assert allowed.contains("6.0.5")


@pytest.mark.parametrize("python", ["3.10", "3.11", "3.12", "3.13", "3.14"])
def test_an_update_leaves_the_pydantic_of_an_older_installation(python):
    """`unsloth.exe` loads pydantic-core; pydantic pins it exactly."""
    (allowed,) = _pins("studio.txt", "pydantic", "win32", "AMD64", python)
    allowed = SpecifierSet(allowed)
    assert [v for v in ("2.12.5", "2.13.3", "2.13.4", "2.13.5", "2.14.4") if v in allowed] == [
        "2.12.5",
        "2.13.3",
        "2.13.4",
    ]
    assert _pins("studio.txt", "pydantic", "linux", "x86_64", python) == ["==2.13.4"]
