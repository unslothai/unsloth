# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LAUNCH_PLAN_REAL_LIBS links a release's libraries over the stubs: a second run in the same folder leaves them whole."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _launch_plan_harness as H  # noqa: E402


@pytest.mark.skipif(sys.platform == "win32", reason = "the harness links the libraries with symlinks")
def test_a_second_run_does_not_write_through_the_links(tmp_path, monkeypatch):
    release = tmp_path / "release"
    release.mkdir()
    names = ("libggml-cuda.so", "libllama.so", "llama-server")
    for name in names:
        (release / name).write_bytes(b"real " + name.encode())
    monkeypatch.setenv("LAUNCH_PLAN_REAL_LIBS", str(release))
    # Stands in for readelf, which macOS lacks.
    monkeypatch.setattr(H.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout = ""))
    for _ in range(2):
        H.make_tools(str(tmp_path / "tools"), "cuda")
    for name in names:
        assert (release / name).read_bytes() == b"real " + name.encode()
    assert os.path.islink(tmp_path / "tools" / "bin" / "libggml-cuda.so")
