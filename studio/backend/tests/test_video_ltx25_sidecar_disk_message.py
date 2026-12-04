# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5's missing transformers 5.10 sidecar names a read-only or full disk as the cause when it is one, instead of
sending the user to the installer or the network (a Kaggle host whose /tmp overlay had turned read-only)."""

import os
import shutil
from collections import namedtuple

import pytest

import core.inference.video_ltx25 as lx
import utils.transformers_version as tv


@pytest.fixture
def home(tmp_path):
    studio = tmp_path / "studio"
    studio.mkdir()
    yield studio
    os.chmod(studio, 0o755)


def test_read_only_home_is_named(home):
    os.chmod(home, 0o555)
    if os.access(home, os.W_OK):
        pytest.skip(
            reason = "root ignores permission bits, so a read-only folder cannot be simulated"
        )
    msg = lx.sidecar_missing_message(str(home / ".venv_t5_510"))
    assert "missing and could not be installed" in msg
    assert f"'{home}' is not writable" in msg and "UNSLOTH_STUDIO_HOME" in msg
    assert "check the network" not in msg


def test_full_disk_is_named(home, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(100 << 30, 100 << 30, 200 << 20))
    msg = lx.sidecar_missing_message(str(home / ".venv_t5_510"))
    assert "is full (0.2 GB free)" in msg and "free disk space" in msg


def test_a_writable_home_keeps_the_installer_advice(home):
    msg = lx.sidecar_missing_message(str(home / ".venv_t5_510"))
    assert "Re-run the Unsloth installer" in msg and "not writable" not in msg


def test_lock_file_writable_tells_read_only_from_contention(home):
    assert tv._lock_file_writable(str(home / ".lock"))
    os.chmod(home, 0o555)
    if os.access(home, os.W_OK):
        pytest.skip(
            reason = "root ignores permission bits, so a read-only folder cannot be simulated"
        )
    assert not tv._lock_file_writable(str(home / ".lock2"))
