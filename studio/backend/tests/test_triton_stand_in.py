# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""On Apple Silicon unsloth_zoo puts a stand-in for Triton into the process that runs the tests."""

import importlib.machinery
import sys
import types

import pytest


def _module(name):
    module = types.ModuleType(name)
    module.__path__ = []
    module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package = True)
    return module


@pytest.mark.parametrize("wanted", ["triton", "triton.language"])
def test_a_test_that_needs_triton_is_skipped_on_the_stand_in(monkeypatch, wanted):
    monkeypatch.setitem(sys.modules, "triton", _module("unsloth_zoo.stubs.triton_stub"))
    monkeypatch.setitem(sys.modules, "triton.language", _module("triton.language"))
    with pytest.raises(pytest.skip.Exception, match = "stand-in"):
        pytest.importorskip(wanted)


def test_a_real_triton_and_other_modules_are_returned(monkeypatch):
    real = _module("triton")
    monkeypatch.setitem(sys.modules, "triton", real)
    assert pytest.importorskip("triton") is real
    monkeypatch.setitem(sys.modules, "triton", _module("unsloth_zoo.stubs.triton_stub"))
    assert pytest.importorskip("json").loads("1") == 1


def test_the_stand_in_still_has_the_name_the_check_asks_for():
    """In a process of its own: the import puts the stand-in into sys.modules for good."""
    import importlib.util
    import subprocess

    spec = importlib.util.find_spec("unsloth_zoo")
    folder = next(iter(getattr(spec, "submodule_search_locations", None) or ()), None)
    if folder is None:
        pytest.skip("unsloth_zoo is not installed")
    code = (
        "import sys, types\n"
        "zoo = types.ModuleType('unsloth_zoo'); zoo.__path__ = [sys.argv[1]]\n"
        "sys.modules['unsloth_zoo'] = zoo\n"  # its own __init__ starts torch
        "from unsloth_zoo.stubs.triton_stub import inject_into_sys_modules\n"
        "inject_into_sys_modules()\n"
        "import triton\n"
        "print(triton.__name__)\n"
    )
    out = subprocess.run([sys.executable, "-c", code, folder], capture_output = True, text = True)
    assert out.stdout.strip() == "unsloth_zoo.stubs.triton_stub", out.stderr[-2000:]
