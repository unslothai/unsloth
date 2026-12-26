# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CUDA_VISIBLE_DEVICES = "" hides the GPUs on Windows too: "-1" is set before anything asks for a GPU."""

import importlib.util
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE = ROOT / "unsloth" / "_windows_empty_cuda_mask.py"


@pytest.mark.parametrize(
    "platform, value, after",
    [
        ("win32", "", "-1"),
        ("win32", None, None),
        ("win32", "0", "0"),
        ("win32", "-1", "-1"),
        ("linux", "", ""),
        ("darwin", "", ""),
    ],
)
def test_only_an_empty_mask_on_windows_changes(platform, value, after):
    spec = importlib.util.spec_from_file_location("_mask", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    environ = {} if value is None else {"CUDA_VISIBLE_DEVICES": value}
    module.install(environ, platform)
    assert environ.get("CUDA_VISIBLE_DEVICES") == after


FIRST_QUESTION = """
import os, sys
sys.path.insert(0, sys.argv[1])
import torch
seen = []
def record(module, name):
    original = getattr(module, name, None)
    if original is not None:
        def ask(*args, **kwargs):
            seen.append(os.environ.get("CUDA_VISIBLE_DEVICES"))
            return original(*args, **kwargs)
        setattr(module, name, ask)
for name in ("is_available", "device_count", "_lazy_init"):
    record(torch.cuda, name)
for name in ("_cuda_getDeviceCount", "_cuda_init"):
    record(torch._C, name)
try:
    import unsloth
finally:
    print("SEEN", sorted(set(map(repr, seen))), flush = True)
"""


@pytest.mark.skipif(sys.platform != "win32", reason = "Windows only")
def test_the_first_question_for_a_gpu_already_reads_minus_one():
    """The driver reads the variable once, at the first question. unsloth/bnb_shim asks while `import unsloth` runs."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "UNSLOTH_ALLOW_CPU": "1"}
    run = subprocess.run(
        [sys.executable, "-c", FIRST_QUESTION, str(ROOT)],
        env = env,
        capture_output = True,
        text = True,
        encoding = "utf-8",
        errors = "replace",
        timeout = 600,
    )
    assert "SEEN [\"'-1'\"]" in run.stdout, run.stdout[-1500:] + run.stderr[-3000:]


def test_the_check_of_the_test_suite_accepts_it_on_windows(pytestconfig):
    """tests/conftest.py stops a test file whose import changes the device settings."""
    plugins = pytestconfig.pluginmanager.get_plugins()
    device_route_changes = next(
        p.device_route_changes for p in plugins if hasattr(p, "device_route_changes")
    )
    empty, none = {"CUDA_VISIBLE_DEVICES": ""}, {"CUDA_VISIBLE_DEVICES": "-1"}
    assert device_route_changes(empty, none, "win32") == []
    assert device_route_changes(empty, none, "linux") and device_route_changes(
        {"CUDA_VISIBLE_DEVICES": "0"}, none, "win32"
    )
