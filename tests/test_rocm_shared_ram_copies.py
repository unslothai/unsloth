# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ryzen AI under Linux: HIP is told not to pin ordinary memory for copies, before torch loads. CPU only."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "unsloth" / "_rocm_shared_ram_copies.py"
ENV = "GPU_PINNED_MIN_XFER_SIZE"


def _module():
    spec = importlib.util.spec_from_file_location("_rocm_shared_ram_copies_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _nodes(tmp_path, *chips):
    for i, chip in enumerate((0, *chips)):  # node 0 is the processor
        node = tmp_path / str(i)
        node.mkdir()
        (node / "properties").write_text(
            f"simd_count 80\ngfx_target_version {chip}\nvendor_id 4098\n"
        )
    return str(tmp_path)


@pytest.mark.parametrize(
    "platform, chips, torch_version, expected",
    [
        ("linux", [110501], "2.11.0+rocm7.13.0", True),
        ("linux", [110500], "2.11.0+rocm7.2", True),
        ("linux", [110501], "2.13.0+rocm10.1.0", True),
        ("linux", [110501], "2.14.0+rocm10.2.0", False),  # HIP does it by itself
        ("linux", [110500], "2.14.0+rocm10.3.0", True),  # there HIP does it for gfx1151 only
        ("linux", [110501], "2.11.0+cu130", False),
        ("linux", [110001], "2.11.0+rocm7.13.0", False),  # a Radeon card
        ("linux", [110501, 120001], "2.11.0+rocm7.13.0", False),  # beside a Radeon card
        ("linux", [], "2.11.0+rocm7.13.0", False),
        ("win32", [110501], "2.11.0+rocm7.13.0", False),
    ],
)
def test_only_where_hip_pins_on_a_chip_that_shares_the_ram(
    tmp_path, platform, chips, torch_version, expected
):
    env = {}
    done = _module().install(env, platform, _nodes(tmp_path, *chips), lambda: torch_version)
    assert done is expected
    assert env == ({ENV: "4194304"} if expected else {})


@pytest.mark.parametrize("env", [{ENV: "1"}, {ENV: ""}, {"UNSLOTH_ROCM_PIN_COPIES": "1"}])
def test_the_users_choice_wins(tmp_path, env):
    before = dict(env)
    assert not _module().install(
        env, "linux", _nodes(tmp_path, 110501), lambda: "2.11.0+rocm7.13.0"
    )
    assert env == before


def test_a_machine_without_the_kernel_list_is_left_alone(tmp_path):
    env = {}
    assert not _module().install(env, "linux", str(tmp_path / "none"), lambda: "2.11.0+rocm7.13.0")
    assert env == {}


def test_import_unsloth_runs_it_before_torch():
    body = (ROOT / "unsloth" / "__init__.py").read_text(encoding = "utf-8")
    call = body.index("_do_not_pin_copies_on_shared_ram()")
    assert call < body.index("import_fixes")  # the first module that imports torch


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux default")
@pytest.mark.parametrize("entry", ["main.py", "core/inference/__init__.py"])
def test_studio_runs_it_before_torch(tmp_path, entry):
    """Runs the entry's own first lines with the kernel's list and torch's version replaced."""
    backend = ROOT / "studio" / "backend"
    code = f"""
import builtins, importlib.metadata as m, os, re, sys
nodes = {_nodes(tmp_path, 110501)!r}; real_open, real_list, real_version = builtins.open, os.listdir, m.version
KFD = "/sys/class/kfd/kfd/topology/nodes"
os.listdir = lambda p = ".": real_list(nodes if p == KFD else p)
builtins.open = lambda f, *a, **k: real_open(f.replace(KFD, nodes) if isinstance(f, str) else f, *a, **k)
m.version = lambda n: "2.11.0+rocm7.13.0" if n == "torch" else real_version(n)
sys.path[:0] = [{str(backend)!r}, {str(ROOT)!r}]
text = real_open({str(backend / entry)!r}, encoding = "utf-8").read()
text = text[: re.search(r"# normalize allocator booleans|__all__ = ", text).start()]
exec(compile(text, {str(backend / entry)!r}, "exec"), {{"__name__": "entry", "__file__": {str(backend / entry)!r}}})
print(os.environ.get({ENV!r}), "torch" in sys.modules)
"""
    env = {k: v for k, v in os.environ.items() if k not in (ENV, "UNSLOTH_ROCM_PIN_COPIES")}
    out = subprocess.run([sys.executable, "-c", code], env = env, capture_output = True, text = True)
    assert out.stdout.split()[-2:] == ["4194304", "False"], out.stderr[-2000:]
    assert out.stderr.count(f"{ENV}=4194304") == (entry == "main.py")  # said once, by the server
