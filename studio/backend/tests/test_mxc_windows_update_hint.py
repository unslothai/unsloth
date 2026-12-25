# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Windows 11 that only misses an update must be told so first, by setup, tool calls and the popup."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

import pytest

from core.inference import mxc_policy, mxc_probe, sandbox_setup_plan, sandbox_windows_mxc

_STUDIO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_STUDIO))
import install_mxc_prebuilt as installer  # noqa: E402

UPDATE = ("26200.9168", "26200.9278")


@pytest.fixture
def update(monkeypatch):
    def set_update(value):
        monkeypatch.setattr(sandbox_setup_plan, "windows_builtin_container_update", lambda: value)

    set_update(UPDATE)
    monkeypatch.setattr(mxc_policy, "dacl_fallback_enabled", lambda: False)
    return set_update


def _remediation(monkeypatch, tmp_path, reason):
    monkeypatch.setattr(sandbox_windows_mxc.sys, "platform", "win32")
    monkeypatch.setattr(sandbox_windows_mxc.mxc_probe, "probe", lambda *_a, **_k: (False, reason))
    monkeypatch.setattr(sandbox_windows_mxc.mxc_read_grants, "revoke_recorded", lambda: None)
    return sandbox_windows_mxc.capability_snapshot(
        execution_kind = "python", selected_executable = str(tmp_path / "python.exe")
    ).remediation


def test_the_remediation_starts_with_the_windows_update(monkeypatch, tmp_path, update):
    text = _remediation(monkeypatch, tmp_path, mxc_probe.NO_BUILTIN_CONTAINER_REASON)
    assert text.startswith("A Windows update brings the sandbox")
    assert UPDATE[0] in text and UPDATE[1] in text and "Settings > Windows Update" in text
    assert text.index("Windows Update") < text.index("fallback sandbox")


def test_the_update_is_not_named_when_it_would_not_help(monkeypatch, tmp_path, update):
    other = _remediation(monkeypatch, tmp_path, "the live MXC probe did not complete cleanly")
    assert "Windows Update" not in other
    update(None)  # Windows Server, or a build with no such update
    server = _remediation(monkeypatch, tmp_path, mxc_probe.NO_BUILTIN_CONTAINER_REASON)
    assert "Windows Update" not in server


def _install(monkeypatch, tmp_path, capsys, pin):
    monkeypatch.setattr(installer, "_align_studio_home", lambda _p: None)
    monkeypatch.setattr(installer, "_usable_install_dir", lambda p: p)
    monkeypatch.setattr(installer, "_too_old_for_mxc", lambda: None)
    monkeypatch.setattr(installer, "_drop_the_spare", lambda _p: None)
    monkeypatch.setattr(installer.mxc_runtime, "selection", lambda: (pin, "test"))
    monkeypatch.setattr(installer.mxc_runtime, "forced_pin", lambda: None)
    monkeypatch.setattr(installer, "_install_selected", lambda _d, p: (True, p))
    monkeypatch.setattr(installer, "install_mxc_release", lambda _d, _p: True)
    assert installer.main(["--install-dir", str(tmp_path / "mxc")]) == 0
    return capsys.readouterr().out


def test_setup_says_that_windows_must_be_updated(monkeypatch, tmp_path, capsys, update):
    legacy, primary = installer.mxc_runtime.LEGACY_PIN, installer.mxc_runtime.PRIMARY_PIN
    out = _install(monkeypatch, tmp_path, capsys, legacy)
    line = next(l for l in out.splitlines() if l.startswith("[mxc-prebuilt] windows update: "))
    assert UPDATE[0] in line and UPDATE[1] in line
    setup = (_STUDIO / "setup.ps1").read_text(encoding = "utf-8")
    assert "\\[mxc-prebuilt\\] windows update: " in setup

    assert "windows update:" not in _install(monkeypatch, tmp_path, capsys, primary)
    monkeypatch.setattr(mxc_policy, "dacl_fallback_enabled", lambda: True)
    assert "windows update:" not in _install(monkeypatch, tmp_path, capsys, legacy)


@pytest.mark.parametrize("isolated, fallback", [(False, False), (True, False), (False, True)])
def test_the_popup_gets_the_builds(monkeypatch, update, isolated, fallback):
    from routes import sandbox_capability as route

    monkeypatch.setattr(mxc_policy, "dacl_fallback_enabled", lambda: fallback)
    monkeypatch.setattr(route, "_refresh", lambda _force: None)
    monkeypatch.setattr(route, "_setup_fields_for", lambda _request, _isolated: {})
    monkeypatch.setattr(
        route,
        "_capability",
        lambda: {
            "platform": "win32",
            "python_os_isolated": isolated,
            "terminal_os_isolated": isolated,
            "backend": "mxc-processcontainer",
            "reason": "",
        },
    )
    body = asyncio.run(route.sandbox_capability(None, False, "someone"))
    expected = (None, None) if isolated or fallback else UPDATE
    assert (body.windows_build, body.builtin_container_build) == expected
