# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import subprocess

import pytest

from core import device_name as dn


@pytest.fixture(autouse = True)
def fresh(monkeypatch):
    monkeypatch.delenv("UNSLOTH_STUDIO_DEVICE_NAME", raising = False)
    dn.device_name.cache_clear()
    yield
    dn.device_name.cache_clear()


def test_the_setting_wins_and_is_cleaned(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_DEVICE_NAME", "  Lab box\x07 " + "x" * 100)
    name = dn.device_name()
    assert name.startswith("Lab box") and "\x07" not in name and len(name) == 64


def test_linux_uses_its_pretty_hostname(tmp_path):
    info = tmp_path / "machine-info"
    info.write_text('ICON_NAME=computer\nPRETTY_HOSTNAME="Mia\u2019s Lab"\n', encoding = "utf-8")
    assert dn._linux_pretty_name(str(info)) == "Mia\u2019s Lab"
    assert dn._linux_pretty_name(str(tmp_path / "missing")) is None


@pytest.mark.parametrize(
    "platform, node, expected",
    [
        ("darwin", "mac.local", "Mia\u2019s MacBook Pro"),
        # COMPUTERNAME is cut to 15 characters.
        ("win32", "Michaels-Workstation", "Michaels-Workstation"),
        ("win32", "", "MICHAELS-WORKST"),
        ("linux", "studio-box.local", "studio-box"),
        ("linux", "", None),
        # A container's generated id says nothing to a person.
        ("linux", "3f9a1c0b7de2", None),
    ],
)
def test_each_system_gives_its_best_name(monkeypatch, platform, node, expected):
    scutil = subprocess.CompletedProcess([], 0, stdout = "Mia\u2019s MacBook Pro\n")
    monkeypatch.setattr(dn.sys, "platform", platform)
    monkeypatch.setattr(dn.os, "name", "nt" if platform == "win32" else "posix")
    monkeypatch.setattr(dn.subprocess, "run", lambda *a, **k: scutil)
    monkeypatch.setattr(dn, "_linux_pretty_name", lambda: None)
    monkeypatch.setattr(dn.platform, "node", lambda: node)
    monkeypatch.setattr(dn.socket, "gethostname", lambda: "")
    monkeypatch.delenv("COMPUTERNAME", raising = False)
    if platform == "win32":
        monkeypatch.setenv("COMPUTERNAME", "MICHAELS-WORKST")
    assert dn.device_name() == expected


def test_route_names_the_host_only_to_its_owner(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from routes import chat_history

    app = FastAPI()
    app.include_router(chat_history.router, prefix = "/api/chat")
    app.dependency_overrides[chat_history.get_current_subject] = lambda: "owner-test"
    monkeypatch.setenv("UNSLOTH_STUDIO_DEVICE_NAME", "Lab box")
    for owner, expected in ((True, "Lab box"), (False, None)):
        monkeypatch.setattr(chat_history, "is_owner_context", lambda owner = owner: owner)
        dn.device_name.cache_clear()
        with TestClient(app) as client:
            body = client.get("/api/chat/device").json()
        assert body["name"] == expected
        assert body["platform"] in ("mac", "windows", "linux")
