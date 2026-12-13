# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""torchvision 0.26 dropped torchvision.io.VideoReader, and datasets <= 4.8.3 imports it unguarded.
The ROCm 7.1 / 7.2 torch 2.11 routes land torchvision 0.26, so those installs must carry datasets
4.8.4+ through studio.txt and every constrained step; the default plan keeps datasets==4.3.0."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

_STACK = Path(__file__).resolve().parents[2] / "install_python_stack.py"
_FIRST_SAFE_DATASETS = Version("4.8.4")


@pytest.fixture(scope = "module")
def stack():
    spec = importlib.util.spec_from_file_location("_unsloth_install_python_stack_ds", _STACK)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _torchvision_spec(stack, plan: str) -> str:
    if plan.startswith("windows:"):
        return stack._WINDOWS_ROCM_TORCH_PKG_SPECS[plan.split(":", 1)[1]][1]
    return stack._ROCM_TORCH_PKG_SPECS[plan][1]


def _torchvision_for(stack, plan: str, version: str) -> str:
    """A torchvision the plan can land; asserted so a spec change cannot silently void the case."""
    spec = SpecifierSet(str(Requirement(_torchvision_spec(stack, plan)).specifier))
    assert Version(version) in spec, f"{plan} cannot land torchvision {version} ({spec})"
    return version + "+rocm7.2"


def _fake_installed(
    stack,
    monkeypatch,
    torchvision: "str | None",
    datasets: str = "4.3.0",
):
    real = stack._installed_distribution_version
    versions = {"torchvision": torchvision, "datasets": datasets}

    def fake(name: str):
        return versions[name] if name in versions else real(name)

    monkeypatch.setattr(stack, "_installed_distribution_version", fake)


def _datasets_pins(path: Path) -> list[Version]:
    pins = []
    for line in path.read_text(encoding = "utf-8").splitlines():
        text = line.split("#", 1)[0].strip()
        if not text or text.startswith("-"):
            continue
        req = Requirement(text)
        if req.name.lower() == "datasets":
            pins += [Version(s.version) for s in req.specifier if s.operator == "=="]
    return pins


def _capture_install(stack, monkeypatch) -> dict[str, list[Version]]:
    """Run pip_install_try on studio.txt and read the -r / -c files the command was given."""
    seen: dict[str, list[Version]] = {}

    def fake_run(cmd, *args, **kwargs):
        cmd = [str(part) for part in cmd]
        for flag, key in (("-r", "requirements"), ("-c", "constraints")):
            if flag in cmd:
                seen[key] = _datasets_pins(Path(cmd[cmd.index(flag) + 1]))
        return subprocess.CompletedProcess(cmd, 0, stdout = b"", stderr = b"")

    monkeypatch.setattr(stack.subprocess, "run", fake_run)
    assert stack.pip_install_try("studio deps", "--no-cache-dir", req = stack.REQ_ROOT / "studio.txt")
    assert "requirements" in seen and "constraints" in seen, seen
    return seen


@pytest.mark.parametrize(
    "plan",
    ["rocm7.2", "rocm7.1", "windows:gfx1201", "windows:gfx1151", "windows:gfx1100"],
)
def test_torchvision_026_plans_install_datasets_that_tolerates_it(stack, monkeypatch, plan):
    _fake_installed(stack, monkeypatch, _torchvision_for(stack, plan, "0.26.0"))
    seen = _capture_install(stack, monkeypatch)
    for key, pins in seen.items():
        assert pins and all(pin >= _FIRST_SAFE_DATASETS for pin in pins), (
            f"{plan}: {key} pins datasets {pins}; datasets <4.8.4 imports "
            "torchvision.io.VideoReader, which torchvision 0.26 removed"
        )


@pytest.mark.parametrize("torchvision", ["0.25.0", None])
def test_default_plan_keeps_datasets_430(stack, monkeypatch, torchvision):
    if torchvision is not None:
        _torchvision_for(stack, "_default", torchvision)
    _fake_installed(stack, monkeypatch, torchvision)
    seen = _capture_install(stack, monkeypatch)
    assert seen == {"requirements": [Version("4.3.0")], "constraints": [Version("4.3.0")]}


def test_effective_studio_requirements_for_torchvision_026(stack, monkeypatch):
    _fake_installed(stack, monkeypatch, "0.26.0+rocm7.2")
    actual, temps = stack._effective_requirements(stack.REQ_ROOT / "studio.txt")
    try:
        assert _datasets_pins(actual) == [_FIRST_SAFE_DATASETS]
    finally:
        for temp in temps:
            temp.unlink(missing_ok = True)
    assert not any(temp.exists() for temp in temps)


@pytest.mark.parametrize(
    "torchvision, datasets, installs",
    [
        ("0.26.0+rocm7.2", "4.3.0", True),
        ("0.26.0+rocm7.2", "4.8.4", False),
        ("0.25.0+rocm7.1", "4.3.0", False),
        (None, "4.3.0", False),
    ],
)
def test_repair_after_studio_txt_lifts_datasets(
    stack, monkeypatch, torchvision, datasets, installs
):
    _fake_installed(stack, monkeypatch, torchvision, datasets)
    calls = []
    monkeypatch.setattr(stack, "pip_install", lambda *args, **kwargs: calls.append(args))
    stack._ensure_datasets_tolerates_torchvision()
    assert bool(calls) == installs
    if installs:
        assert "datasets==4.8.4" in calls[0]


@pytest.mark.parametrize(
    "torchvision, datasets, missing",
    [
        ("0.26.0+rocm7.2", "4.8.4", False),
        ("0.26.0+rocm7.2", "4.3.0", True),
        ("0.25.0", "4.3.0", False),
        ("0.25.0", "4.8.4", True),
        (None, "4.3.0", False),
    ],
)
def test_boot_check_accepts_the_datasets_the_installer_chose(torchvision, datasets, missing):
    """verify_install reads studio.txt; a datasets 4.8.4 the installer put down for torchvision
    0.26 must not read as studio_deps_missing, or Desktop and reruns repair forever."""
    import install_manifest

    installed = {"datasets": datasets}
    if torchvision is not None:
        installed["torchvision"] = torchvision
    req = Path(__file__).resolve().parents[1] / "requirements" / "studio.txt"
    found = install_manifest.missing_requirements(req, installed = installed)
    assert ("datasets" in found) is missing
