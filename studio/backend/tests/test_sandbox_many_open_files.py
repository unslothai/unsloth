# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A server with over 1,024 open files keeps its sandbox and its screen capture."""

import os
import sys
import time

import pytest

if not sys.platform.startswith("linux"):
    pytest.skip("Linux only", allow_module_level = True)

import resource

from core.inference import sandbox_landlock
from core.inference.computer_use.backends import _pipewire


@pytest.fixture
def many_open_files():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if hard != resource.RLIM_INFINITY and hard < 1200:
        pytest.skip("this account may not open 1,200 files")
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 1200), hard))
    held = []
    try:
        while not held or held[-1] < 1050:
            held.append(os.open(os.devnull, os.O_RDONLY))
        yield
    finally:
        for fd in held:
            os.close(fd)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_the_abstract_socket_probe_answers(many_open_files, monkeypatch):
    # Needs no Landlock: the child reports that nothing kept it from the socket.
    monkeypatch.setattr(sandbox_landlock, "_abi_reports_scope", lambda: True)
    monkeypatch.setattr(sandbox_landlock, "apply_abstract_scope", lambda: None)
    sandbox_landlock.abstract_scope_supported.cache_clear()
    try:
        assert sandbox_landlock.abstract_scope_supported() is False
    finally:
        sandbox_landlock.abstract_scope_supported.cache_clear()


def test_the_screen_capture_helper_is_read(many_open_files):
    read_fd, write_fd = os.pipe()
    try:
        assert read_fd >= 1024
        assert _pipewire._readable(read_fd, time.monotonic() + 0.05) is False
        os.write(write_fd, b"x")
        assert _pipewire._readable(read_fd, time.monotonic() + 5) is True
        os.close(write_fd)
        write_fd = -1
        os.read(read_fd, 1)
        assert _pipewire._readable(read_fd, time.monotonic() + 5) is True  # the end of the file
    finally:
        os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)
