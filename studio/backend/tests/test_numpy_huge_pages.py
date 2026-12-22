# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""numpy stops asking for huge pages while little RAM is available: each request made the kernel compact locked memory."""

import ast
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from core.inference import numpy_huge_pages as nhp
from utils import host_memory

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "numpy requests huge pages on Linux only"
)
INFERENCE = Path(nhp.__file__).parent


def _numpy_setting() -> bool:
    setter = nhp._setter()
    value = bool(setter(True))
    setter(value)
    return value


@pytest.fixture
def ram(monkeypatch):
    """Sets the available RAM (GiB of 52); numpy starts with huge pages on and gets its own setting back."""
    monkeypatch.delenv(nhp._NUMPY_ENV, raising = False)
    monkeypatch.delenv(nhp.NUMPY_HUGE_PAGES_ENV, raising = False)
    monkeypatch.setattr(nhp, "_previous", None)
    setter = nhp._setter()
    before = setter(True)

    def available(gib):
        monkeypatch.setattr(host_memory, "system_total_mib", lambda: 52 * 1024)
        monkeypatch.setattr(
            host_memory, "system_available_mib", lambda: None if gib is None else int(gib * 1024)
        )

    yield available
    setter(before)


def test_numpy_still_has_the_switch():
    assert callable(nhp._setter()), f"numpy {np.__version__} lost _set_madvise_hugepage"


def test_off_while_the_ram_is_full_and_back_after(ram):
    ram(7)
    assert nhp.refresh() and nhp.refresh()
    assert _numpy_setting() is False
    ram(45)
    assert nhp.refresh() is False
    assert _numpy_setting() is True


def test_free_host_keeps_huge_pages(ram):
    ram(45)
    assert nhp.refresh() is False
    assert _numpy_setting() is True


def test_no_flapping_between_the_two_limits(ram):
    between = 52 * (nhp._OFF_BELOW + nhp._ON_ABOVE) / 2
    ram(between)
    assert nhp.refresh() is False
    ram(1)
    assert nhp.refresh() is True
    ram(between)
    assert nhp.refresh() is True


def test_kill_switch_restores_numpys_setting(ram, monkeypatch):
    ram(7)
    assert nhp.refresh() is True
    monkeypatch.setenv(nhp.NUMPY_HUGE_PAGES_ENV, "0")
    assert nhp.refresh() is False
    assert _numpy_setting() is True


def test_users_numpy_env_wins(ram, monkeypatch):
    ram(7)
    monkeypatch.setenv(nhp._NUMPY_ENV, "1")
    assert nhp.refresh() is False
    assert _numpy_setting() is True


def test_huge_pages_the_user_turned_off_stay_off(ram):
    nhp._setter()(False)
    ram(7)
    nhp.refresh()
    ram(45)
    nhp.refresh()
    assert _numpy_setting() is False


def test_unreadable_ram_or_missing_switch_changes_nothing(ram, monkeypatch):
    ram(None)
    assert nhp.refresh() is False
    ram(7)
    monkeypatch.setattr(nhp, "_setter", lambda: None)
    assert nhp.refresh() is False
    monkeypatch.undo()
    assert _numpy_setting() is True


@pytest.mark.parametrize("system", ["win32", "darwin"])
def test_windows_and_mac_do_nothing(ram, monkeypatch, system):
    ram(7)
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(nhp, "_setter", lambda: pytest.fail("numpy was touched"))
    monkeypatch.setattr(nhp, "_available_share", lambda: pytest.fail("the RAM was read"))
    assert nhp.refresh() is False


def test_a_later_pin_turns_it_off_and_the_unload_back_on(ram):
    seen = []
    for free in (
        45,
        20,
        6,
        3,
        6,
        20,
        45,
        6,
    ):  # load, second model, its pins, render, unloads, next load
        ram(free)
        seen.append((nhp.refresh(), _numpy_setting()))
    held = [False, False, True, True, True, True, False, True]
    assert seen == [(h, not h) for h in held]


def test_flips_during_a_render_never_change_a_byte(ram):
    source = np.random.default_rng(0).integers(0, 256, 6 << 20, dtype = np.uint8)
    want = source.astype(np.float32) / 255.0
    stop, wrong, errors = threading.Event(), [], []

    def render():
        try:
            while not stop.is_set():
                if not np.array_equal(source.astype(np.float32) / 255.0, want):
                    wrong.append(1)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    worker = threading.Thread(target = render)
    worker.start()
    try:
        flips = 0
        for i in range(400):
            ram(6 if i % 2 else 45)
            flips += nhp.refresh() == bool(i % 2)
    finally:
        stop.set()
        worker.join()
    assert flips == 400 and not wrong and not errors


def test_two_renders_refreshing_at_once_keep_numpys_own_setting(ram):
    ram(6)
    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(lambda _: nhp.refresh(), range(64)))
        ram(45)
        assert not any(pool.map(lambda _: nhp.refresh(), range(64)))
    assert _numpy_setting() is True


def test_only_this_process_changes(ram):
    """A second server keeps its own setting, and the kernel's system-wide one is not written."""
    kernel = Path("/sys/kernel/mm/transparent_hugepage/enabled")
    before = kernel.read_text(encoding = "utf-8") if kernel.exists() else None
    ask = (
        "import sys\nimport numpy\nm = (getattr(numpy, '_core', None) or numpy.core).multiarray\n"
        "for _ in range(2):\n v = m._set_madvise_hugepage(True); m._set_madvise_hugepage(v)\n"
        " print(int(v), flush=True); sys.stdin.readline()\n"
    )
    env = {k: v for k, v in os.environ.items() if k != nhp._NUMPY_ENV}
    with subprocess.Popen(
        [sys.executable, "-c", ask],
        stdin = subprocess.PIPE,
        stdout = subprocess.PIPE,
        text = True,
        env = env,
    ) as other:
        first = other.stdout.readline()
        ram(6)
        assert nhp.refresh() is True
        other.stdin.write("\n")
        other.stdin.flush()
        assert first.strip() and other.stdout.readline() == first
        other.stdin.write("\n")
    assert _numpy_setting() is False
    assert (kernel.read_text(encoding = "utf-8") if kernel.exists() else None) == before


@pytest.mark.parametrize("name", ["diffusion.py", "video.py"])
def test_every_render_and_every_unload_refreshes(name):
    tree = ast.parse((INFERENCE / name).read_text(encoding = "utf-8"))
    callers = {
        f.name
        for f in ast.walk(tree)
        if isinstance(f, ast.FunctionDef)
        for n in ast.walk(f)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "numpy_huge_pages.refresh"
    }
    assert "generate" in callers
    assert len(callers) >= 2
