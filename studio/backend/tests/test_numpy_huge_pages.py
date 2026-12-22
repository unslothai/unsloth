# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""numpy stops asking for huge pages while little RAM is available: each request made the kernel compact locked memory."""

import ast
import sys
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
    before = nhp._setter()(True)

    def available(gib):
        monkeypatch.setattr(host_memory, "system_total_mib", lambda: 52 * 1024)
        monkeypatch.setattr(
            host_memory, "system_available_mib", lambda: None if gib is None else int(gib * 1024)
        )

    yield available
    nhp._setter()(before)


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


def test_other_systems_keep_todays_path(ram, monkeypatch):
    ram(7)
    monkeypatch.setattr(sys, "platform", "win32")
    assert nhp.refresh() is False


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
