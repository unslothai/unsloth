# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Live: on Sandbox High an approved host-path Terminal call still runs in the OS sandbox, seeing only what
the card named. Runs where the OS sandbox engages (bubblewrap on Linux and WSL, Seatbelt on macOS)."""

from __future__ import annotations

import os
import sys

import pytest

from core.inference import os_sandbox, tools


def _os_sandbox_engages() -> bool:
    try:
        return bool(os_sandbox.capability_snapshot(execution_kind = "terminal").available)
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not _os_sandbox_engages(),
    reason = "needs a working OS sandbox (bubblewrap or Seatbelt) on this host",
)


@pytest.fixture
def layout(tmp_path, monkeypatch):
    home, data, workdir = tmp_path / "home", tmp_path / "data", tmp_path / "chat"
    (home / ".ssh").mkdir(parents = True)
    (data / "cache").mkdir(parents = True)
    workdir.mkdir()
    (home / ".ssh" / "id_rsa").write_text("SECRET-KEY\n")
    (data / "sales.csv").write_text("SALES-ROW\n")
    (data / "other.csv").write_text("OTHER-ROW\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(workdir))
    return home, data, workdir


def _run(command, approved):
    return tools._bash_exec(command, session_id = "live-approved", host_access_approved = approved)


def test_live_an_approved_read_still_works(layout):
    _home, data, _workdir = layout
    assert "SALES-ROW" in _run(f"cat {data}/sales.csv", True)


def test_live_an_approved_call_cannot_reach_what_the_card_did_not_name(layout):
    home, data, workdir = layout
    (workdir / "probe.sh").write_text(f"cat {data}/other.csv; cat {home}/.ssh/id_rsa; echo done\n")
    out = _run(f"sh ./probe.sh --cache-dir {data}/cache", True)
    assert "done" in out
    assert "OTHER-ROW" not in out
    assert "SECRET-KEY" not in out
