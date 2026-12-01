# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Host paths approved on a call's card reach the bwrap jail for that launch only."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile

import pytest

if sys.platform != "linux":
    pytest.skip("the bubblewrap backend is Linux only", allow_module_level = True)

from core.inference import sandbox_linux  # noqa: E402
from core.inference.os_sandbox import ToolLaunchPlan  # noqa: E402


@pytest.fixture(autouse = True)
def _needs_bwrap():
    if sandbox_linux.shutil.which("bwrap") is None:
        pytest.skip("bubblewrap is not installed on this host")


def _argv(workdir, **kwargs):
    plan = ToolLaunchPlan(
        argv = ("/bin/true",), workdir = str(workdir), env = {"PATH": "/usr/bin"}, **kwargs
    )
    launch = sandbox_linux.prepare(plan)
    try:
        return list(launch.argv)
    finally:
        launch.cleanup()


def _binds(argv, flag):
    return [
        argv[i + 1]
        for i, token in enumerate(argv)
        if token == flag and i + 2 < len(argv) and argv[i + 1] == argv[i + 2]
    ]


def _strip_volatile(argv):
    # The seccomp fd and the synthesised identity files differ per launch.
    out = []
    for i, token in enumerate(argv):
        prev = argv[i - 1] if i else ""
        nxt = argv[i + 1] if i + 1 < len(argv) else ""
        if prev == "--seccomp" or (prev == "--ro-bind" and nxt in ("/etc/passwd", "/etc/group")):
            out.append("<volatile>")
        else:
            out.append(token)
    return out


@pytest.fixture
def outside():
    # Outside /tmp so the pre-remount branch is the one exercised.
    path = os.path.realpath(tempfile.mkdtemp(prefix = ".approved_", dir = os.path.dirname(__file__)))
    yield path
    shutil.rmtree(path, ignore_errors = True)


def test_empty_grants_change_nothing(tmp_path):
    workdir = tmp_path / "w"
    workdir.mkdir()
    base = _argv(workdir)
    again = _argv(workdir, approved_read_paths = (), approved_write_paths = ())
    assert len(base) == len(again)
    assert _strip_volatile(base) == _strip_volatile(again)


def test_read_and_write_grants_appear_exactly_once_with_their_mode(tmp_path, outside):
    workdir = tmp_path / "w"
    workdir.mkdir()
    read_file = os.path.join(outside, "sales.csv")
    read_dir = os.path.join(outside, "reports")
    write_file = os.path.join(outside, "out.txt")
    open(read_file, "w").close()
    os.makedirs(read_dir, exist_ok = True)
    open(write_file, "w").close()
    base = _argv(workdir)
    argv = _argv(
        workdir,
        approved_read_paths = (read_file, read_dir),
        approved_write_paths = (write_file,),
    )
    added_ro = [p for p in _binds(argv, "--ro-bind-try") if p not in _binds(base, "--ro-bind-try")]
    added_rw = [p for p in _binds(argv, "--bind-try") if p not in _binds(base, "--bind-try")]
    # The write target also gets a read-only bind first: that is its mount point.
    assert sorted(added_ro) == sorted([read_file, read_dir, write_file])
    assert added_rw == [write_file]
    assert _binds(argv, "--bind") == _binds(base, "--bind")
    assert _binds(argv, "--ro-bind") == _binds(base, "--ro-bind")
    remount = argv.index("--remount-ro")
    for path in (read_file, read_dir, write_file):
        assert argv.index(path) < remount
    # The writable bind lands after the remount and before the workdir binds and their protections.
    write_at = max(i for i, t in enumerate(argv) if t == "--bind-try" and argv[i + 1] == write_file)
    assert remount < write_at < argv.index("--bind")
    assert len(argv) == len(base) + 3 * 4


def test_grants_under_tmp_are_bound_after_the_private_tmpfs(tmp_path):
    workdir = tmp_path / "w"
    workdir.mkdir()
    scratch = os.path.realpath(tempfile.mkdtemp(dir = "/tmp"))
    if not scratch.startswith("/tmp/"):
        pytest.skip("/tmp is a link on this host")
    try:
        read_file = os.path.join(scratch, "data.csv")
        write_file = os.path.join(scratch, "result.txt")
        for path in (read_file, write_file):
            open(path, "w").close()
        argv = _argv(workdir, approved_read_paths = (read_file,), approved_write_paths = (write_file,))
    finally:
        shutil.rmtree(scratch, ignore_errors = True)
    tmpfs_at = max(i for i, t in enumerate(argv) if t == "--tmpfs" and argv[i + 1] == "/tmp")
    assert argv.index(read_file) > tmpfs_at
    assert argv.index(write_file) > tmpfs_at
    assert _binds(argv, "--ro-bind-try").count(read_file) == 1
    assert write_file not in _binds(argv, "--ro-bind-try")
    assert _binds(argv, "--bind-try") == [write_file]


def test_missing_moved_relative_and_root_paths_are_dropped(tmp_path):
    workdir = tmp_path / "w"
    workdir.mkdir()
    real = tmp_path / "real.txt"
    real.write_text("x")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    inside = workdir / "inside.txt"
    inside.write_text("x")
    base = _argv(workdir)
    argv = _argv(
        workdir,
        approved_read_paths = (str(tmp_path / "gone.txt"), str(link), "relative.txt", "/"),
        approved_write_paths = (str(tmp_path / "gone_dir"), str(inside)),
    )
    assert _strip_volatile(argv) == _strip_volatile(base)


def test_a_path_granted_both_ways_is_bound_writable_once(tmp_path, outside):
    workdir = tmp_path / "w"
    workdir.mkdir()
    target = os.path.join(outside, "both.txt")
    open(target, "w").close()
    argv = _argv(workdir, approved_read_paths = (target,), approved_write_paths = (target,))
    assert _binds(argv, "--ro-bind-try").count(target) == 1
    assert _binds(argv, "--bind-try").count(target) == 1
