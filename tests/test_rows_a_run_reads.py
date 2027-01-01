# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import platform
import re
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def test_sft_trainer_prepares_the_rows_it_reads():
    mac = sys.platform == "darwin" and platform.machine() == "arm64"
    if mac and importlib.util.find_spec("mlx") is not None:
        pytest.skip(reason = "Unsloth trains with MLX here, not with the SFTTrainer of this test")
    for name in ("torch", "torchvision", "trl", "unsloth_zoo"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(reason = f"needs {name}")
    # A pretended card patches the whole process, so it gets its own.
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
        command + [os.path.join(HERE, "_rows_a_run_reads_worker.py")],
        cwd = os.path.dirname(HERE),
        capture_output = True,
        text = True,
        timeout = 1800,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0, output[-6000:]
    if not re.search(r"\b[1-9]\d* passed", output):
        pytest.skip(reason = output[-500:])
