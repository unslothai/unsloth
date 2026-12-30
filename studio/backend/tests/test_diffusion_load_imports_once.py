# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Regression: the checks before a picture load imported diffusers in the request, about 1 s slower and without a progress bar."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("diffusers")

_CHILD = """
import json, sys
import core.inference.diffusion as d
from core.inference.diffusion_families import detect_family

d._assert_base_repo_accessible = lambda *a, **k: None
folder, out = sys.argv[1], {}
before = set(sys.modules)  # Studio puts a stand-in for torchao there on Windows with an AMD card
fam = detect_family("Tongyi-MAI/Z-Image-Turbo")
picks = {"pipeline": None, "gguf": "z.gguf", "own": "own.safetensors", "fp8": "small-fp8.safetensors"}
for label, name in picks.items():
    out[label] = d._single_file_refusal(fam, folder if name else "Tongyi-MAI/Z-Image-Turbo", name, None, False)
d.DiffusionBackend().preflight_base_access(
    "Tongyi-MAI/Z-Image-Turbo", fam, gguf_filename = None, model_kind = "pipeline",
    base_repo = None, hf_token = None, allow_network = False,
)
out["imported"] = [m for m in ("diffusers", "torchao") if m in sys.modules and m not in before]
print("OUT" + json.dumps(out))
"""


def _write(path: Path, tensors: dict) -> None:
    raw = json.dumps(tensors).encode()
    end = max(t["data_offsets"][1] for t in tensors.values())
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(end))


def test_the_checks_before_a_load_leave_the_diffusers_import_to_the_load(tmp_path):
    _write(
        tmp_path / "own.safetensors", {"a": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}}
    )
    _write(
        tmp_path / "small-fp8.safetensors",
        {"a": {"dtype": "F8_E4M3", "shape": [4], "data_offsets": [0, 4]}},
    )
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "UNSLOTH_STUDIO_HOME": str(tmp_path / "home"),
    }
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, str(tmp_path)],
        capture_output = True,
        text = True,
        timeout = 240,
        env = env,
        cwd = Path(__file__).resolve().parents[1],
    )
    line = [x for x in done.stdout.splitlines() if x.startswith("OUT")]
    assert line, done.stderr[-2000:]
    out = json.loads(line[0][3:])
    assert out == {"pipeline": None, "gguf": None, "own": None, "fp8": None, "imported": []}
