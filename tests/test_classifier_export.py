# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import re
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def test_an_exported_classifier_keeps_its_head():
    for name in ("torch", "trl"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(reason = f"needs {name}")
    # A real load patches Trainer process-wide, so run it in a subprocess.
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rs",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
    ]
    done = subprocess.run(
        command + [os.path.join(HERE, "_classifier_export_worker.py")],
        cwd = os.path.dirname(HERE),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0, output[-6000:]
    if not re.search(r"\b[1-9]\d* passed", output):
        pytest.skip(reason = output[-500:])
