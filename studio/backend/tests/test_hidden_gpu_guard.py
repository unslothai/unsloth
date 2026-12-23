# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""A run started with every GPU hidden opens none, whatever its tests do to the mask (tests/_shared/hidden_gpu_guard.py).

A fake torch with the driver's own rule (the first count of a process is kept) stands in for a host with 8 cards."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import hidden_gpu_guard
import pytest

SHARED = Path(hidden_gpu_guard.__file__).resolve().parent
INNER = "UNSLOTH_HIDDEN_GPU_GUARD_INNER"

FAKE_TORCH_C = """
import os
OPENED = []
_cards = None

def _cuda_getDeviceCount():
    global _cards
    if _cards is None:
        mask = os.environ.get("CUDA_VISIBLE_DEVICES")
        _cards = 8 if mask is None else 0 if mask in ("", "-1") else len(mask.split(","))
    return _cards

driver_count = _cuda_getDeviceCount  # what torch's C++ code calls

def _cuda_init():
    if _cuda_getDeviceCount() == 0:
        raise RuntimeError("No CUDA GPUs are available")
    OPENED.extend(range(_cards))
"""


def _child(
    tmp_path,
    body,
    guard = True,
):
    package = tmp_path / "torch"
    package.mkdir(exist_ok = True)
    (package / "__init__.py").write_text("from . import _C\n")
    (package / "_C.py").write_text(FAKE_TORCH_C)
    code = f"import os, sys\nsys.path[:0] = [{str(tmp_path)!r}, {str(SHARED)!r}]\n"
    if guard:
        code += "import hidden_gpu_guard as guard\nassert guard.install()\n"
    out = subprocess.run(
        [sys.executable, "-c", code + textwrap.dedent(body)],
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output = True,
        text = True,
        timeout = 300,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout.strip()


_COUNT_UNHIDDEN_THEN_INIT_HIDDEN = """
    del os.environ["CUDA_VISIBLE_DEVICES"]
    import torch
    torch._C._cuda_getDeviceCount()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        torch._C._cuda_init()
    except RuntimeError as e:
        print(e)
    print(len(torch._C.OPENED), torch._C.driver_count())
"""


def test_a_count_made_while_unhidden_opens_no_card_later(tmp_path):
    # The fault itself: the mask is back in place when CUDA starts, and all 8 cards open.
    assert _child(tmp_path, _COUNT_UNHIDDEN_THEN_INIT_HIDDEN, guard = False) == "8 8"
    assert _child(tmp_path, _COUNT_UNHIDDEN_THEN_INIT_HIDDEN) == "No CUDA GPUs are available\n0 0"


def test_an_unhidden_init_is_refused_and_recorded_also_after_a_second_import(tmp_path):
    out = _child(
        tmp_path,
        """
        for _ in range(2):
            for name in [n for n in sys.modules if n.split(".")[0] == "torch"]:
                del sys.modules[name]
            import torch
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
            try:
                torch._C._cuda_init()
            except RuntimeError as e:
                print(e)
            print(torch._C.OPENED, torch._C.driver_count(), len(guard.attempts), guard.attempts[-1][0])
        """,
    )
    refused = "a CPU test initialised CUDA after unhiding the GPUs (refused)"
    assert out.splitlines() == [refused, "[] 0 1 0,1", refused, "[] 0 2 0,1"]


# What a child sees: the mask it was given, whether the driver library loads, and why not.
SHOW = """
import ctypes, os
try:
    ctypes.CDLL("libcuda.so.1")
    why = "loaded"
except OSError as e:
    why = "closed" if "file too short" in str(e) else "absent"
print(repr(os.environ.get("CUDA_VISIBLE_DEVICES")), why)
"""
needs_linux = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "the Linux loader path"
)


def test_the_driver_libraries_do_not_load(tmp_path):
    out = _child(
        tmp_path,
        """
        import ctypes
        for name in ("libcuda.so.1", "/usr/lib/libnvidia-ml.so.1", "nvcuda.dll", "nvml.dll"):
            try:
                ctypes.CDLL(name)
            except OSError as e:
                print("this test run hides every GPU" in str(e))
        """,
    )
    assert out.split() == ["True"] * 4


@needs_linux
def test_a_child_keeps_its_mask_and_reaches_no_driver(tmp_path):
    out = _child(
        tmp_path,
        f"""
        import multiprocessing.util, subprocess
        show = [sys.executable, "-c", {SHOW!r}]
        unhidden = {{k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}}
        for mask in ("3", None):
            env = dict(unhidden) if mask is None else {{**unhidden, "CUDA_VISIBLE_DEVICES": mask}}
            print(subprocess.check_output(show, env = env, text = True).strip())
        assert guard._hidden_env({{"CUDA_VISIBLE_DEVICES": "-1"}}) == {{"CUDA_VISIBLE_DEVICES": "-1"}}
        del os.environ["CUDA_VISIBLE_DEVICES"]
        before = dict(os.environ)
        print(subprocess.check_output(show, text = True).strip(), flush = True)
        pid = multiprocessing.util.spawnv_passfds(os.fsencode(sys.executable), show, [1, 2])
        assert os.waitpid(pid, 0)[1] == 0
        assert dict(os.environ) == before
        """,
    )
    assert out.splitlines() == ["'3' closed", "None closed", "None closed", "None closed"]


@pytest.mark.skipif(os.name != "nt", reason = "Windows has no loader path to put first")
def test_a_windows_child_gets_the_empty_mask(tmp_path):
    out = _child(
        tmp_path,
        """
        import subprocess
        os.environ["CUDA_VISIBLE_DEVICES"] = "3"
        show = [sys.executable, "-c", "import os; print(repr(os.environ.get('CUDA_VISIBLE_DEVICES')))"]
        print(subprocess.check_output(show, text = True).strip(), os.environ["CUDA_VISIBLE_DEVICES"])
        """,
    )
    assert out == "'' 3"


@needs_linux
def test_only_the_nvidia_smi_of_the_host_is_absent(tmp_path):
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho fake\n")
    smi.chmod(0o755)
    out = _child(
        tmp_path,
        f"""
        import subprocess
        print(subprocess.check_output([{str(smi)!r}], text = True).strip())
        guard._host_smi = frozenset([os.path.realpath({str(smi)!r})])
        try:
            subprocess.Popen([{str(smi)!r}])
        except FileNotFoundError:
            print("absent")
        """,
    )
    assert out.split() == ["fake", "absent"]


def test_the_import_hook_keeps_its_place_and_a_reload_is_guarded_again(tmp_path):
    out = _child(
        tmp_path,
        """
        import importlib
        class Other:
            asked = 0
            def find_spec(self, name, path = None, target = None):
                Other.asked += name == "torch"
        sys.meta_path.insert(0, Other())
        import torch
        importlib.reload(torch)
        print(Other.asked, type(sys.meta_path[0]).__name__, torch._C._cuda_getDeviceCount())
        """,
    )
    assert out == "2 Other 0"


@pytest.mark.skipif(os.environ.get(INNER) != "1", reason = "run by the test below")
def test_inner_the_conftest_guards_a_hidden_run(monkeypatch):
    import ctypes

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising = False)
    for library in ("libcuda.so.1", "libnvidia-ml.so.1"):
        with pytest.raises(OSError, match = "this test run hides every GPU"):
            ctypes.CDLL(library)
    torch = pytest.importorskip("torch")
    assert torch.cuda.device_count() == 0
    assert not torch.cuda.is_available()


@pytest.mark.parametrize("mask", ["", "-1"])
def test_the_suite_is_guarded_when_it_starts_hidden(mask):
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:xdist"]
        + [f"{Path(__file__).resolve()}::test_inner_the_conftest_guards_a_hidden_run"],
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": mask, INNER: "1"},
        cwd = Path(__file__).resolve().parents[1],
        capture_output = True,
        text = True,
        timeout = 600,
    )
    assert out.returncode == 0 and "1 passed" in out.stdout, out.stdout[-3000:]
