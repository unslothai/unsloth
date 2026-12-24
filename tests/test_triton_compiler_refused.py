# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Smart App Control blocks the file only a first Triton kernel needs (ptxas.exe, triton_amd_codegen.dll): Triton goes
off at import instead of stopping the training that starts it. Simulated here: no Windows."""

import importlib
import sys
import types

import pytest
import torch

from unsloth import _triton_off as off
from unsloth import _windows_refused_libraries as refused

TEXT = "An Application Control policy has blocked this file"


def _error(code = 4551):
    error = OSError(22, TEXT if code == 4551 else "The system cannot find the file specified")
    error.winerror = code
    return error


@pytest.fixture(params = ["nvidia", "amd"])
def compiler(request, monkeypatch):
    pytest.importorskip("triton")
    module = importlib.import_module(f"triton.backends.{request.param}.compiler")
    state = types.SimpleNamespace(errors = [], asked = 0, now = 0.0, vendor = request.param)

    def ask(*_):
        state.asked += 1
        if state.errors:
            raise state.errors.pop(0)

    def library(
        path,
    ):  # _load_amd_codegen loads it with ctypes.CDLL, where a refused library is tried again
        try:
            ask()
        except OSError as error:
            if not refused.is_refusal(error):
                raise
            refused._try_again(ask, error, "triton", path)

    def sleep(seconds):
        state.now += seconds

    if request.param == "nvidia":
        monkeypatch.setattr(module, "get_ptxas_version", ask)
        monkeypatch.setattr(
            module, "get_ptxas", lambda arch: types.SimpleNamespace(path = "ptxas.exe")
        )
    else:
        monkeypatch.setattr(module, "get_amd_codegen_path", lambda: "codegen.dll", raising = False)
        monkeypatch.setattr(module, "_load_amd_codegen", library, raising = False)
    monkeypatch.setattr(torch.version, "cuda", "13.0" if request.param == "nvidia" else None)
    monkeypatch.setattr(off, "sys", types.SimpleNamespace(platform = "win32", modules = sys.modules))
    clock = types.SimpleNamespace(monotonic = lambda: state.now, sleep = sleep)
    monkeypatch.setattr(refused, "time", clock)
    monkeypatch.setattr(refused, "_spent", 0.0)
    monkeypatch.setattr(refused, "_still_refused", [])
    return state


@pytest.mark.parametrize("times", [0, 1, 3])
def test_a_file_allowed_on_a_later_try_keeps_triton(compiler, times):
    compiler.errors = [_error() for _ in range(times)]
    assert off._compiler_refused() is None
    assert compiler.asked == times + 1 and compiler.now == sum(refused.WAITS[:times])


def test_another_error_is_left_to_triton(compiler):
    compiler.errors = [_error(code = 2)]
    assert off._compiler_refused() is None
    assert compiler.asked == 1 and compiler.now == 0


def test_a_refused_file_turns_triton_off(compiler, monkeypatch):
    compiler.errors = [_error() for _ in range(99)]
    said = []
    # The whole switch, with everything it changes put back afterwards.
    monkeypatch.setattr(
        off, "logger", types.SimpleNamespace(warning = lambda *a: said.append(a[0] % a[1:]))
    )
    monkeypatch.setattr(off, "IS_OFF", False)
    monkeypatch.setitem(off._DRIVER, "ready", True)
    monkeypatch.setattr(off, "_real_card", lambda: True)
    monkeypatch.setattr(off, "_driver_ready", lambda: True)
    monkeypatch.setattr(off, "_libcuda_is_linked_later", lambda: False)
    monkeypatch.setattr(off, "atexit", types.SimpleNamespace(register = lambda *_: None))
    monkeypatch.setattr(off, "os", types.SimpleNamespace(environ = {}))
    modules = {k: v for k, v in sys.modules.items() if k != "torch._dynamo"}
    monkeypatch.setattr(off, "sys", types.SimpleNamespace(platform = "win32", modules = modules))
    assert off.switch_off() and off.IS_OFF
    assert modules["triton"] is None and off.os.environ["UNSLOTH_BNB_SHIM_TRITON"] == "0"
    # One waiting time for all files of a process, and the file is named.
    assert off._DRIVER["ready"] is False
    assert compiler.asked == len(refused.WAITS) + 1 and compiler.now <= refused.SECONDS_PER_PROCESS
    assert len(said) == 1 and TEXT in said[0]
    assert ("ptxas.exe" if compiler.vendor == "nvidia" else "codegen.dll") in said[0]


def test_other_systems_and_older_releases_are_not_asked(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setattr(off, "_load_compiler", lambda: pytest.fail("only Windows is asked"))
    monkeypatch.setattr(off, "sys", types.SimpleNamespace(platform = "linux"))
    assert off._compiler_refused() is None
    monkeypatch.undo()
    from triton.backends.amd import compiler

    monkeypatch.delattr(compiler, "get_amd_codegen_path", raising = False)
    monkeypatch.setattr(torch.version, "cuda", None)
    off._load_compiler()
