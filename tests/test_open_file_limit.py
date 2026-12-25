# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""import_fixes.raise_open_file_limit: Radeon on Linux only."""

import os
import subprocess
import sys

import pytest

import unsloth  # noqa: F401
from unsloth import import_fixes as F

resource = pytest.importorskip("resource")


@pytest.fixture
def limits(monkeypatch):
    now = {"limit": (1024, 4096), "set": []}

    def setrlimit(kind, value):
        now["set"].append(value)
        now["limit"] = value

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(F, "_torch_is_rocm", lambda: True)
    monkeypatch.delenv("UNSLOTH_RAISE_FILE_LIMIT", raising = False)
    monkeypatch.setattr(resource, "getrlimit", lambda kind: now["limit"])
    monkeypatch.setattr(resource, "setrlimit", setrlimit)
    return now


@pytest.mark.parametrize(
    "limit,want",
    [
        ((1024, 4096), (4096, 4096)),
        ((1024, 524288), (65536, 524288)),
        ((1024, resource.RLIM_INFINITY), (65536, resource.RLIM_INFINITY)),
        ((100000, 524288), None),  # never lowered
        ((resource.RLIM_INFINITY, resource.RLIM_INFINITY), None),
        ((1024, 1024), None),
    ],
)
def test_only_the_soft_limit_rises(limits, limit, want):
    limits["limit"] = limit
    F.raise_open_file_limit()
    assert limits["set"] == ([] if want is None else [want])


def test_other_systems_and_the_switch(limits, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(F, "_torch_is_rocm", lambda: False)  # NVIDIA, CPU
        F.raise_open_file_limit()
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "win32")
        F.raise_open_file_limit()
    monkeypatch.setenv("UNSLOTH_RAISE_FILE_LIMIT", "0")
    F.raise_open_file_limit()
    assert limits["set"] == []


def test_a_refusal_is_no_error(limits, monkeypatch):
    def refuse(kind, value):
        raise ValueError("not allowed to raise maximum limit")

    monkeypatch.setattr(resource, "setrlimit", refuse)
    F.raise_open_file_limit()


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "the limit is only raised on Linux"
)
def test_more_files_can_be_open_afterwards():
    code = (
        "import resource as r, tempfile\n"
        "import unsloth\n"
        "from unsloth import import_fixes as F\n"
        "hard = r.getrlimit(r.RLIMIT_NOFILE)[1]\n"
        "r.setrlimit(r.RLIMIT_NOFILE, (200, hard))\n"
        "F._torch_is_rocm = lambda: True\n"
        "F.raise_open_file_limit()\n"
        "kept = [tempfile.TemporaryFile() for _ in range(400)] if hard < 0 or hard > 800 else []\n"
        "print('OPEN', len(kept))\n"
    )
    # conftest makes `import unsloth` refuse on a machine without a GPU.
    drop = ("UNSLOTH_DISABLE_CPU_FALLBACK", "UNSLOTH_RAISE_FILE_LIMIT")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    out = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, env = env)
    assert "OPEN" in out.stdout, out.stderr[-2000:]
