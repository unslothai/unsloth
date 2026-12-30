# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Qwen3.5 checkpoints with the names Transformers 5.4.0 to 5.5.4 wrote, through the real loaders."""

import json
import sys
from pathlib import Path

import pytest

import torch
import transformers
from torch.utils._device import _device_constructors

# Cached before the harness wraps them, or a meta model gets buffers on the CPU.
_device_constructors()
sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()

TINY = "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink"


def _nested(name, whole):
    """`whole` = how many saves moved all parts; 0 = only the vision tower was moved."""
    if name.startswith("model.visual.") or (whole and name.startswith("model.language_model.")):
        return "model." + "language_model." * max(whole, 1) + name[len("model.") :]
    return name


def _checkpoint(folder, whole, version):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file

    source = Path(snapshot_download(TINY))
    folder.mkdir()
    for file in source.iterdir():
        if file.is_file() and "safetensors" not in file.name:
            (folder / file.name).write_bytes(file.read_bytes())
    config = json.loads((source / "config.json").read_text())
    config["transformers_version"] = version
    (folder / "config.json").write_text(json.dumps(config))
    tensors = load_file(source / "model.safetensors")
    save_file(
        {_nested(name, whole): tensor for name, tensor in tensors.items()},
        folder / "model.safetensors",
        {"format": "pt"},
    )
    return tensors


# 5.5.0 moved all parts, once more with every save, and 5.5.4 only the vision tower. A merge by an older Unsloth kept the names under a new version.
@pytest.mark.parametrize(
    "version, whole", [("5.5.4", 0), ("5.5.0", 1), ("5.5.0", 2), ("5.27.1", 0)]
)
@pytest.mark.parametrize("how", ["vision", "language", "text_only"])
def test_every_weight_is_read(tmp_path, monkeypatch, how, version, whole):
    from unsloth import FastLanguageModel, FastVisionModel

    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip(reason = "this Transformers has no Qwen3.5")
    # The harness has no card for the fused layer that Transformers builds at load.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    tensors = _checkpoint(tmp_path / "model", whole, version)
    loader = FastVisionModel if how == "vision" else FastLanguageModel
    model, _ = loader.from_pretrained(
        str(tmp_path / "model"),
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 64,
        device_map = {"": "cpu"},
        use_gradient_checkpointing = False,
        **(dict(text_only = True) if how == "text_only" else {}),
    )
    state = model.state_dict()
    if how == "text_only":
        assert not any("visual" in name for name in state)
        tensors = {
            name.replace("model.language_model.", "model."): tensor
            for name, tensor in tensors.items()
            if "visual" not in name
        }
    for name, tensor in tensors.items():
        assert torch.equal(state[name].float(), tensor.float()), name
    if how == "vision":
        from safetensors import safe_open
        model.save_pretrained(tmp_path / "saved")
        with safe_open(tmp_path / "saved" / "model.safetensors", "pt") as file:
            assert not [
                name
                for name in file.keys()
                if name.startswith(("model.language_model.visual", "model.language_model.language"))
            ]


def test_usual_names_get_no_key_mapping(tmp_path):
    from unsloth.models._utils import _nested_qwen3_5_key_mapping

    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip(reason = "this Transformers has no Qwen3.5")
    _checkpoint(tmp_path / "model", 0, "5.5.4")
    config = transformers.AutoConfig.from_pretrained(tmp_path / "model")
    assert _nested_qwen3_5_key_mapping(config, str(tmp_path / "model"))
    from safetensors.torch import load_file, save_file

    usual = {
        name.replace("model.language_model.visual.", "model.visual."): tensor
        for name, tensor in load_file(tmp_path / "model" / "model.safetensors").items()
    }
    save_file(usual, tmp_path / "model" / "model.safetensors", {"format": "pt"})
    assert _nested_qwen3_5_key_mapping(config, str(tmp_path / "model")) is None
    config.model_type = "another"
    assert _nested_qwen3_5_key_mapping(config, str(tmp_path / "model")) is None
