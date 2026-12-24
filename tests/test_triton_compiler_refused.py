# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Smart App Control blocks the file only a first Triton kernel needs (a ptxas, triton_amd_codegen.dll): Triton goes
off at import instead of stopping the training that starts it. Simulated here: no Windows."""

import importlib
import os
import subprocess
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


def _forget(module):
    module.get_ptxas_version.cache_clear()
    try:
        from triton.knobs import NvidiaTool
    except ImportError:  # older Tritons
        return
    getattr(NvidiaTool.from_path, "cache_clear", int)()  # 3.4 does not cache it


@pytest.fixture(params = ["ptxas", "ptxas-blackwell", "codegen"])
def compiler(request, monkeypatch):
    pytest.importorskip("triton")
    amd = request.param == "codegen"
    module = importlib.import_module(f"triton.backends.{'amd' if amd else 'nvidia'}.compiler")
    state = types.SimpleNamespace(errors = [], asked = 0, now = 0.0, file = request.param)

    def ask():
        state.asked += 1
        if state.errors:
            raise state.errors.pop(0)

    def library(path):  # ctypes.CDLL, where a refused library is tried again
        try:
            ask()
        except OSError as error:
            if not refused.is_refusal(error):
                raise
            refused._try_again(ask, error, "triton", path)

    def run(command, **_):
        # Triton's own lookup runs: only the wanted program is refused.
        if os.path.basename(command[0]).removesuffix(".exe") == state.file:
            ask()
        return b"Cuda compilation tools, release 13.0, V13.0.48"

    def sleep(seconds):
        state.now += seconds

    if amd:
        monkeypatch.setattr(module, "get_amd_codegen_path", lambda: "codegen.dll", raising = False)
        monkeypatch.setattr(module, "_load_amd_codegen", library, raising = False)
    else:
        programs = os.listdir(os.path.join(os.path.dirname(module.__file__), "bin"))
        if not any(p.removesuffix(".exe") == state.file for p in programs):
            pytest.skip(f"this Triton has no {state.file}")
        monkeypatch.setattr(subprocess, "check_output", run)
        _forget(module)
        request.addfinalizer(lambda: _forget(module))
        capability = (12, 0) if state.file == "ptxas-blackwell" else (8, 9)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    monkeypatch.setattr(torch.version, "cuda", None if amd else "13.0")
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
    # Newer Tritons run a program twice to learn its version.
    assert compiler.asked in (times + 1, times + 2) and compiler.now == sum(refused.WAITS[:times])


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
    monkeypatch.setattr(off, "os", types.SimpleNamespace(environ = {}, path = os.path))
    modules = {k: v for k, v in sys.modules.items() if k != "torch._dynamo"}
    monkeypatch.setattr(off, "sys", types.SimpleNamespace(platform = "win32", modules = modules))
    assert off.switch_off() and off.IS_OFF
    assert modules["triton"] is None and off.os.environ["UNSLOTH_BNB_SHIM_TRITON"] == "0"
    # One waiting time for all files of a process, and the file is named.
    assert off._DRIVER["ready"] is False
    assert compiler.asked == len(refused.WAITS) + 1 and compiler.now <= refused.SECONDS_PER_PROCESS
    assert len(said) == 1 and TEXT in said[0]
    assert compiler.file + (".dll" if compiler.file == "codegen" else "") in said[0]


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


def test_every_kind_of_card_is_asked(monkeypatch):
    asked, cards = [], [(8, 9), (12, 0), (8, 9)]
    monkeypatch.setattr(off, "_load_ptxas", asked.append)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(cards))
    monkeypatch.setattr(torch.cuda, "get_device_capability", cards.__getitem__)
    off._load_compiler()
    assert asked == [89, 120]


@pytest.mark.parametrize("known", [True, False])
def test_a_refused_helper_keeps_triton_for_training(monkeypatch, known):
    pytest.importorskip("triton")
    from triton.runtime import build

    from unsloth import _triton_ctypes_helper as helper
    from unsloth import torch_native_fallback as fallback

    amd = torch.version.cuda is None and getattr(torch.version, "hip", None) is not None
    driver = importlib.import_module(f"triton.backends.{'amd' if amd else 'nvidia'}.driver")
    utils = driver.HIPUtils if amd else driver.CudaUtils
    now, warned = [0.0], []

    def refuse(name, path):
        error = ImportError(f"DLL load failed while importing {name}: {TEXT}.")

        def again():
            raise ImportError(str(error))

        refused._try_again(again, error, name, path)

    monkeypatch.setattr(
        build, "_compile_so", lambda *a, **k: refuse("cuda_utils", __file__), raising = False
    )
    if hasattr(driver, "library_dirs"):
        monkeypatch.setattr(driver, "library_dirs", lambda: [])
    if amd:
        monkeypatch.setattr(driver, "_get_path_to_hip_runtime_dylib", lambda: None)
    for name in ("compile_module_from_file", "compile_module_from_src"):
        if hasattr(driver, name):  # put back after the test
            monkeypatch.setattr(driver, name, getattr(driver, name))
    if not known:
        monkeypatch.setattr(helper, "install", lambda name: False)
    runtime = types.ModuleType("triton.runtime")

    class Driver:
        @property
        def active(self):
            return object.__new__(utils).__init__()

    runtime.driver = Driver()
    monkeypatch.setitem(sys.modules, "triton.runtime", runtime)
    clock = types.SimpleNamespace(
        monotonic = lambda: now[0], time = lambda: 0.0, sleep = lambda s: now.__setitem__(0, now[0] + s)
    )
    monkeypatch.setattr(refused, "time", clock)
    monkeypatch.setattr(refused, "_spent", 0.0)
    monkeypatch.setattr(refused, "_still_refused", [])
    monkeypatch.setitem(fallback._DRIVER, "ready", None)
    monkeypatch.setenv(fallback.REFUSED_ENV, "")
    monkeypatch.setitem(
        fallback._DRIVER,
        "log",
        types.SimpleNamespace(warning = lambda *a: warned.append(a[0] % a[1:])),
    )
    monkeypatch.setattr(off, "sys", types.SimpleNamespace(platform = "win32", modules = sys.modules))
    off._go_around_refused_helper()
    assert off._driver_ready() is known
    assert os.environ[fallback.REFUSED_ENV] == ("" if known else "1")
    if known:
        assert now[0] == 0 and warned == []
    else:
        assert len(warned) == 1 and "Smart App Control blocked" in warned[0]


@pytest.mark.parametrize(
    "enforced, version, stays_off",
    [
        (True, "3.6.0.post26", True),
        (True, "3.7.0.post26", False),
        (True, "3.10.0", False),
        (True, "?", False),
        (True, None, False),
        (False, "3.6.0.post26", False),
    ],
)
def test_triton_that_compiles_per_kernel_is_off_under_smart_app_control(
    monkeypatch, enforced, version, stays_off
):
    from unsloth import import_fixes

    def installed(name):
        assert name == "triton-windows"
        if version is None:
            raise off.importlib.metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(import_fixes, "_smart_app_control_is_on", lambda: enforced)
    monkeypatch.setattr(off.importlib.metadata, "version", installed)
    assert bool(off._too_old_for_smart_app_control()) is stays_off


def test_such_a_triton_compiles_nothing(monkeypatch):
    said = []
    monkeypatch.setattr(
        off, "logger", types.SimpleNamespace(warning = lambda *a: said.append(a[0] % a[1:]))
    )
    monkeypatch.setattr(off, "IS_OFF", False)
    monkeypatch.setitem(off._DRIVER, "ready", True)
    monkeypatch.setattr(off, "_real_card", lambda: True)
    monkeypatch.setattr(off, "_too_old_for_smart_app_control", lambda: "Triton 3.6 is too old.")
    monkeypatch.setattr(
        off, "_driver_ready", lambda: pytest.fail("that compiles the first library")
    )
    monkeypatch.setattr(off, "atexit", types.SimpleNamespace(register = lambda *_: None))
    monkeypatch.setattr(off, "os", types.SimpleNamespace(environ = {}))
    modules = {k: v for k, v in sys.modules.items() if k != "torch._dynamo"}
    monkeypatch.setattr(off, "sys", types.SimpleNamespace(platform = "win32", modules = modules))
    assert off.switch_off() and modules["triton"] is None and off._DRIVER["ready"] is False
    assert len(said) == 1 and "Triton 3.6 is too old." in said[0]
    assert off.REFUSED_ENV not in off.os.environ
