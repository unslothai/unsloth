# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile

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
def base(tmp_path):
    if sys.platform != "darwin":
        yield tmp_path
        return
    # macOS temp is under denied /private/var.
    base = Path(os.path.realpath(tempfile.mkdtemp(prefix = "unsloth-sbx-live-", dir = Path.home())))
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors = True)


@pytest.fixture
def layout(base, monkeypatch):
    tmp_path = base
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


def test_live_an_approved_rm_removes_the_named_host_file(layout):
    _home, data, _workdir = layout
    _run(f"rm {data}/other.csv", True)
    assert not (data / "other.csv").exists()
    assert (data / "sales.csv").exists()


def test_live_an_approved_host_binary_runs(layout):
    _home, data, _workdir = layout
    tool = data / "mytool"
    if sys.platform == "darwin":
        # copystat fails on macOS system flags.
        shutil.copy("/bin/echo", tool)
    else:
        # Ubuntu 26.04 echo dispatches on its name.
        tool.write_text('#!/bin/sh\necho "$1"\n')
    tool.chmod(0o755)
    assert "TOOL-RAN" in _run(f"{tool} TOOL-RAN", True)


def test_live_the_workspace_is_written_by_its_full_path_without_host_access(layout):
    _home, data, workdir = layout
    command = (
        f"mkdir -p {workdir}/out && cat > {workdir}/out/a.txt <<'EOF'\nsee {data}/sales.csv\nEOF"
    )
    _run(command, True)
    assert (workdir / "out" / "a.txt").read_text() == f"see {data}/sales.csv\n"
    record = tools._last_tool_execution_record
    assert record.os_isolation and "approved_read" not in " ".join(record.limitations)
