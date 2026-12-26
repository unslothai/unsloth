# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An update raises packages with a known serious flaw that an old installation came with."""

from __future__ import annotations

import pathlib
import re
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "studio"))
import install_python_stack as ips  # noqa: E402

OLD = {
    "pillow": "12.3.0",
    "brotli": "1.2.0",
    "aiohttp": "3.14.3",
    "starlette": "1.1.0",
    "python-multipart": "0.0.29",
}


@pytest.fixture
def venv(monkeypatch):
    """A pretended installation in which pip_install_try installs the lowest version a spec allows."""
    installed: dict[str, str] = {}
    calls: list[str] = []

    def install(label, spec, **kwargs):
        calls.append(spec)
        name, version = spec.split(">=")
        installed[name] = version
        return True

    monkeypatch.setattr(ips, "_installed_distribution_version", installed.get)
    monkeypatch.setattr(ips, "pip_install_try", install)
    monkeypatch.setattr(ips.sys, "version_info", (3, 13))
    monkeypatch.setattr(ips.sys, "prefix", "/studio/unsloth_studio")
    monkeypatch.setattr(ips.sys, "base_prefix", "/usr")
    return installed, calls


def test_an_old_installation_is_raised_once(venv) -> None:
    installed, calls = venv
    installed.update(OLD)
    ips._ensure_security_floors()
    assert calls == list(ips._SECURITY_FLOORS)
    calls.clear()
    ips._ensure_security_floors()
    assert calls == []


def test_newer_and_missing_packages_stay_as_they_are(venv) -> None:
    installed, calls = venv
    installed.update({"pillow": "14.0.0", "starlette": "1.11.2"})
    ips._ensure_security_floors()
    assert calls == []


def test_a_colab_notebook_keeps_its_packages(venv, monkeypatch) -> None:
    """Colab has no environment of its own: the notebook runs in this Python and may have imported Pillow."""
    installed, calls = venv
    installed.update(OLD)
    monkeypatch.setattr(ips.sys, "prefix", "/usr")
    ips._ensure_security_floors()
    assert calls == []
    assert installed == OLD


@pytest.mark.parametrize(
    "python, pillow, others",
    [((3, 11), True, True), ((3, 10), False, True), ((3, 9), False, False)],
)
def test_only_what_the_python_can_take(venv, monkeypatch, python, pillow, others) -> None:
    installed, calls = venv
    installed.update(OLD)
    monkeypatch.setattr(ips.sys, "version_info", python)
    ips._ensure_security_floors()
    assert ("pillow>=13.0.0" in calls) is pillow
    assert ("brotli>=1.2.1" in calls) is others


def test_a_failed_install_warns_and_the_update_goes_on(venv, monkeypatch) -> None:
    installed, _ = venv
    installed.update(OLD)
    notes: list[str] = []
    monkeypatch.setattr(ips, "pip_install_try", lambda *a, **k: False)
    monkeypatch.setattr(ips, "_note", lambda message, *a: notes.append(message))
    ips._ensure_security_floors()
    assert len(notes) == len(ips._SECURITY_FLOORS)


def test_an_update_that_skips_the_pass_tries_again(venv, monkeypatch, tmp_path) -> None:
    installed, calls = venv
    installed.update(OLD)
    started: list[bool] = []
    monkeypatch.setattr(ips, "_bootstrap_uv", lambda: bool(started.append(True)))
    monkeypatch.setattr(ips.install_manifest, "venv_root", lambda: tmp_path)
    monkeypatch.setenv("UV_OFFLINE", "1")
    ips._retry_security_floors()
    assert calls == started == []
    monkeypatch.delenv("UV_OFFLINE")
    ips._retry_security_floors()
    ips._retry_security_floors()
    assert calls == list(ips._SECURITY_FLOORS)
    assert started == [True]


@pytest.mark.parametrize("script", ["setup.sh", "setup.ps1"])
def test_both_scripts_try_again_when_they_skip_the_pass(script) -> None:
    text = (REPO_ROOT / "studio" / script).read_text(encoding = "utf-8")
    skipped = text[text.index('step "python" "dependencies up to date"') :]
    assert (
        "--retry-security-floors"
        in skipped[: skipped.index("\nfi\n" if script == "setup.sh" else "\n}\n")]
    )


def test_the_limits_agree_with_the_versions_windows_gets() -> None:
    """Windows installs only versions that Smart App Control accepted: a higher limit could never be met."""
    text = (ips.SINGLE_ENV / "constraints.txt").read_text(encoding = "utf-8")
    for spec in ips._SECURITY_FLOORS:
        name, floor = spec.split(">=")
        for pin in re.findall(rf"^{re.escape(name)}==([^\s;]+)", text, re.MULTILINE):
            assert ips._version_satisfies(pin, f">={floor}") is True


def test_every_pass_asks_after_the_studio_requirements() -> None:
    source = pathlib.Path(ips.__file__).read_text(encoding = "utf-8")
    assert source.index('REQ_ROOT / "studio.txt", "Unsloth Studio deps"') < source.index(
        "\n    _ensure_security_floors()\n"
    )
