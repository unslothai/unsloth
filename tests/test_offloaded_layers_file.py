# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers reads the offloaded layers from the weight file that transformers takes for the others."""

import importlib.util
import json
import os
import re
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def test_offloaded_layers_come_from_the_file_of_the_others():
    for name in ("torch", "trl"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(reason = f"needs {name}")
    # A real load patches Trainer for the whole process, so it gets its own.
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
        command + [os.path.join(HERE, "_offloaded_layers_file_worker.py")],
        cwd = os.path.dirname(HERE),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0, output[-6000:]
    if not re.search(r"\b[1-9]\d* passed", output):
        pytest.skip(reason = output[-500:])


def test_tensor_parallel_reads_the_same_file(tmp_path):
    torch, safetensors = pytest.importorskip("torch"), pytest.importorskip("safetensors.torch")
    tp_native = pytest.importorskip("unsloth.models.tp_native", exc_type = ImportError)
    safetensors.save_file({"w": torch.ones(1)}, tmp_path / "model-00001-of-00001.safetensors")
    index = {"weight_map": {"w": "model-00001-of-00001.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    of = lambda: os.path.basename(tp_native._checkpoint_index(str(tmp_path), {})["w"])
    assert of() == "model-00001-of-00001.safetensors"
    safetensors.save_file({"w": torch.zeros(1)}, tmp_path / "model.safetensors")
    assert of() == "model.safetensors"
