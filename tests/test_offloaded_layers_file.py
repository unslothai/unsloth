# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""offload_layers reads the offloaded layers from the weight file that transformers takes for the others."""

import importlib.util
import json
import os
import re
import subprocess
import sys
from types import SimpleNamespace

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


COMMIT = "a" * 40


def _two_saves(folder):
    """An index with its shard, and a single file of another save."""
    torch, safetensors = pytest.importorskip("torch"), pytest.importorskip("safetensors.torch")
    folder.mkdir(parents = True, exist_ok = True)
    shard, tensors = "model-00001-of-00001.safetensors", {"w.weight_scale": torch.ones(1)}
    safetensors.save_file(tensors, folder / shard)
    safetensors.save_file(tensors, folder / "model.safetensors")
    index = {"weight_map": {"w.weight_scale": shard}}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    (folder / "config.json").write_text("{}")
    return shard


@pytest.fixture(params = ["folder", "hub"])
def checkpoint(request, tmp_path, monkeypatch):
    """(what to load, its folder, the shard)."""
    if request.param == "folder":
        return str(tmp_path), tmp_path, _two_saves(tmp_path)
    repo = tmp_path / "models--someone--two-saves"
    (repo / "refs").mkdir(parents = True)
    (repo / "refs" / "main").write_text(COMMIT)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    folder = repo / "snapshots" / COMMIT
    return "someone/two-saves", folder, _two_saves(folder)


def test_tensor_parallel_reads_the_same_file(checkpoint):
    tp_native = pytest.importorskip("unsloth.models.tp_native", exc_type = ImportError)
    name, folder, shard = checkpoint
    of = lambda **kwargs: os.path.basename(
        tp_native._checkpoint_index(name, kwargs)["w.weight_scale"]
    )
    assert of() == "model.safetensors"
    for named in (shard, "model.safetensors.index.json"):
        assert of(config = SimpleNamespace(transformers_weights = named)) == shard
        (folder / "config.json").write_text(json.dumps({"transformers_weights": named}))
        assert of() == shard
    with pytest.raises(ValueError, match = "transformers_weights"):
        of(config = SimpleNamespace(transformers_weights = "../other.safetensors"))
    (folder / "config.json").unlink()
    (folder / "model.safetensors").unlink()
    assert of() == shard


def test_fp8_scales_come_from_the_same_file(checkpoint):
    utils = pytest.importorskip("unsloth.models.loader_utils", exc_type = ImportError)
    nvfp4 = pytest.importorskip("unsloth.models.modelopt_nvfp4", exc_type = ImportError)
    name, folder, shard = checkpoint
    config = SimpleNamespace(_name_or_path = name, _commit_hash = COMMIT)
    for file in ("model.safetensors", shard):
        assert utils._load_fp8_weight_map(name, True, None) == {"w.weight_scale": file}
        assert [os.path.basename(f) for f in nvfp4._files_from_name(config)] == [file]
        (folder / "model.safetensors").unlink(missing_ok = True)


def test_weights_that_are_not_safetensors_are_refused(tmp_path):
    utils = pytest.importorskip("unsloth.models._utils", exc_type = ImportError)
    with pytest.raises(RuntimeError, match = "needs safetensors files"):
        utils._checkpoint_tensors("someone/bin", files = [str(tmp_path / "pytorch_model.bin")])
