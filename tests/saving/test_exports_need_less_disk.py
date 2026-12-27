# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""An FP8 / FP4 export may delete only a 16-bit merge that Unsloth made for it, and keeps room for its own output."""

import json
import os
import types
from pathlib import Path

import pytest

import unsloth.save as save
import unsloth.models.quantized_base_export as quantized_base_export

GB = 1024**3
FLAG = "--model-is-temporary"


@pytest.fixture
def export(tmp_path, monkeypatch):
    """Runs an export with a stand-in for the merge, the quantizer and the Hub; returns what they saw."""
    seen = types.SimpleNamespace(flags = [], prewarm = [], uploaded = [])

    def merge(**kwargs):
        seen.prewarm.append(os.environ.get("UNSLOTH_PREWARM_HUB_CACHE", "1"))
        folder = Path(kwargs["save_directory"])
        folder.mkdir(parents = True, exist_ok = True)
        (folder / "model.safetensors").write_bytes(b"16bit")
        (folder / "config.json").write_text("{}")

    def quantize(cmd, env, local_dir, out_dir, calib):
        seen.flags.append(FLAG in cmd)
        assert Path(local_dir, "model.safetensors").exists()
        Path(out_dir).mkdir(parents = True, exist_ok = True)
        Path(out_dir, "config.json").write_text(json.dumps({"quantization_config": {}}))

    class Api:
        def __init__(self, token = None):
            pass

        def create_repo(self, **kwargs):
            pass

        def repo_info(self, *args, **kwargs):
            return types.SimpleNamespace(private = True)

        def upload_folder(self, folder_path, **kwargs):
            seen.uploaded.append(folder_path)
            if seen.fails:
                raise OSError("the network is gone")

    seen.fails = False
    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    monkeypatch.setattr(save, "_temporary_merge_parent", lambda beside = None: str(tmp_path))
    monkeypatch.setattr(save, "_compressed_quantize_pythonpath", lambda: "/somewhere")
    monkeypatch.setattr(save, "_lora_factors_for_rounding", lambda model, folder: None)
    monkeypatch.setattr(save, "unsloth_generic_save", merge)
    monkeypatch.setattr(save, "_run_compressed_quantize", quantize)
    monkeypatch.setattr(quantized_base_export, "refuse_packed_merge", lambda *a, **k: None)
    model = types.SimpleNamespace(config = types.SimpleNamespace(model_type = "llama"))

    def run(folder, push = False):
        return save._unsloth_save_compressed_tensors(
            model,
            str(folder),
            None,
            "FP8_DYNAMIC",
            False,
            "FP8-Dynamic",
            push_to_hub = push,
            token = "x",
        )

    seen.run = run
    return seen


def test_a_folder_of_the_user_is_never_marked_as_temporary(tmp_path, export):
    export.run(tmp_path / "mine")
    with save.merge_folder_is_temporary(tmp_path / "staging" / "model"):
        export.run(tmp_path / "mine")
        export.run(tmp_path / "staging" / "model")
        export.run(tmp_path / "staging")
    export.run(tmp_path / "staging" / "model")
    assert export.flags == [False, False, True, False, False]
    assert (tmp_path / "mine" / "model.safetensors").read_bytes() == b"16bit"


def test_a_push_marks_its_own_folder_and_can_be_repeated(tmp_path, export, monkeypatch):
    export.fails = True
    with pytest.raises(OSError, match = "network"):
        export.run("me/model", push = True)
    assert not list(tmp_path.glob(".unsloth-compressed-*"))
    export.fails = False
    assert export.run("me/model", push = True) == "me/model"
    monkeypatch.setenv("UNSLOTH_EXPORT_FREE_MERGE", "0")
    export.run("me/model", push = True)
    assert export.flags == [True, True, False] and len(export.uploaded) == 3


@pytest.mark.parametrize(
    "free, same_disk, prewarm", [(130, True, "0"), (165, True, "1"), (130, False, "1")]
)
def test_the_hub_cache_leaves_room_for_the_quantized_model(
    tmp_path, export, monkeypatch, free, same_disk, prewarm
):
    """60 GB in the cache and 60 GB merged fit on 130 GB, but the FP8 model of 30 GB comes on top."""
    monkeypatch.delenv("UNSLOTH_PREWARM_HUB_CACHE", raising = False)
    monkeypatch.setattr(save, "_hub_cache_directory", lambda: str(tmp_path))
    monkeypatch.setattr(save, "_shares_filesystem", lambda a, b: same_disk)
    monkeypatch.setattr(save, "model_16bit_bytes", lambda model: 60 * GB)
    monkeypatch.setattr(save, "_quantized_sibling_bytes", lambda *a: 30 * GB)
    monkeypatch.setattr(save, "free_bytes", lambda path: free * GB)
    export.run(tmp_path / "mine")
    assert export.prewarm == [prewarm]
    assert "UNSLOTH_PREWARM_HUB_CACHE" not in os.environ
