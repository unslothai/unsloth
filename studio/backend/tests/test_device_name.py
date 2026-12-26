# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import SimpleNamespace

import pytest

from core import device_name as dn


@pytest.mark.parametrize(
    "setting, platform, node, expected",
    [
        (" Lab\x07 box ", "linux", "host", "Lab box"),
        ("x" * 100, "linux", "host", "x" * 64),
        ("", "darwin", "mac.local", "Mia\u2019s MacBook Pro"),
        ("", "win32", "Michaels-Workstation", "Michaels-Workstation"),
        ("", "linux", "3f9a1c0b7de2", None),
    ],
)
def test_the_setting_wins_then_each_systems_best_name(
    monkeypatch, setting, platform, node, expected
):
    monkeypatch.setenv("UNSLOTH_STUDIO_DEVICE_NAME", setting)
    monkeypatch.setenv("COMPUTERNAME", "MICHAELS-WORKST" if platform == "win32" else "")
    scutil = SimpleNamespace(returncode = 0, stdout = "Mia\u2019s MacBook Pro\n")
    for owner, name, value in (
        (dn.sys, "platform", platform),
        (dn.os, "name", "nt" if platform == "win32" else "posix"),
        (dn.subprocess, "run", lambda *a, **k: scutil),
        (dn, "_linux_pretty_name", lambda: None),
        (dn.platform, "node", lambda: node),
        (dn.socket, "gethostname", lambda: ""),
    ):
        monkeypatch.setattr(owner, name, value)
    assert dn.device_name.__wrapped__() == expected


def test_only_the_owner_is_told_the_hosts_name(monkeypatch):
    from routes import chat_history
    monkeypatch.setattr(dn, "device_name", lambda: "Lab box")
    for owner, expected in ((True, "Lab box"), (False, None)):
        monkeypatch.setattr(chat_history, "is_owner_context", lambda owner = owner: owner)
        assert chat_history.get_studio_device("tester").name == expected
