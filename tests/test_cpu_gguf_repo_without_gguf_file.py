# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend: a GGUF-only repo loaded without `gguf_file` names the argument and the files, as on GPU."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys
import unsloth
from unsloth import FastLanguageModel
assert unsloth.DEVICE_TYPE == "cpu"
out = {}
for name in sys.argv[1:]:
    try:
        FastLanguageModel.from_pretrained(name, local_files_only = True)
        out[os.path.basename(name)] = None
    except Exception as e:
        out[os.path.basename(name)] = [type(e).__name__, str(e)]
print("PROBE " + json.dumps(out))
"""


def _cpu_backend_available():
    try:
        return importlib.util.find_spec("unsloth_zoo.cpu") is not None
    except Exception:
        return False


@pytest.mark.skipif(not _cpu_backend_available(), reason = "this unsloth_zoo has no CPU backend")
def test_a_gguf_repo_without_gguf_file_names_the_argument(tmp_path):
    gguf = tmp_path / "gguf_only"
    (gguf / "UD-Q4_K_XL").mkdir(parents = True)
    (gguf / "UD-Q4_K_XL" / "m-00001-of-00002.gguf").write_bytes(b"GGUF")
    (gguf / "mmproj-F16.gguf").write_bytes(b"GGUF")
    other = tmp_path / "no_weights"
    other.mkdir()
    env = dict(os.environ, UNSLOTH_FORCE_CPU = "1", HF_HUB_OFFLINE = "1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    run = subprocess.run(
        [sys.executable, "-c", _PROBE, str(gguf), str(other)],
        capture_output = True,
        text = True,
        env = env,
        timeout = 600,
    )
    line = next((l for l in run.stdout.splitlines() if l.startswith("PROBE ")), None)
    assert line, run.stderr[-3000:]
    errors = json.loads(line[len("PROBE ") :])
    kind, message = errors["gguf_only"]
    assert kind == "ValueError"
    assert "gguf_file" in message and "gguf_packed = True" in message
    assert "m-00001-of-00002.gguf" in message and "mmproj" not in message
    # Without GGUF files the loader's own error stays.
    assert "gguf_file" not in errors["no_weights"][1]
