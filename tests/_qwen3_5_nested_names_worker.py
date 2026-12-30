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


def _checkpoint(
    folder,
    whole,
    version,
    shards = 1,
):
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
    stored = {_nested(name, whole): tensor for name, tensor in tensors.items()}
    if shards == 1:
        save_file(stored, folder / "model.safetensors", {"format": "pt"})
        return tensors
    index = {}
    for shard in range(shards):
        file = f"model-{shard + 1:05d}-of-{shards:05d}.safetensors"
        names = sorted(stored)[shard::shards]
        save_file({name: stored[name] for name in names}, folder / file, {"format": "pt"})
        index.update(dict.fromkeys(names, file))
    index = {"metadata": {}, "weight_map": index}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    return tensors


def _load(
    folder,
    monkeypatch,
    loader = "FastVisionModel",
    **options,
):
    import unsloth

    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip(reason = "this Transformers has no Qwen3.5")
    # The harness has no card for the fused layer that Transformers builds at load.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    options = {"load_in_4bit": False, "dtype": torch.float32, **options}
    return getattr(unsloth, loader).from_pretrained(
        str(folder),
        max_seq_length = 64,
        device_map = {"": "cpu"},
        use_gradient_checkpointing = False,
        **options,
    )[0]


# 5.5.0 moved all parts, once more with every save, and 5.5.4 only the vision tower. A merge by an older Unsloth kept the names under a new version.
@pytest.mark.parametrize(
    "version, whole", [("5.5.4", 0), ("5.5.0", 1), ("5.5.0", 2), ("5.27.1", 0)]
)
@pytest.mark.parametrize("how", ["vision", "language", "text_only"])
def test_every_weight_is_read(tmp_path, monkeypatch, how, version, whole):
    tensors = _checkpoint(tmp_path / "model", whole, version)
    model = _load(
        tmp_path / "model",
        monkeypatch,
        "FastVisionModel" if how == "vision" else "FastLanguageModel",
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


# A caller who already repairs these names: with the loader's renames on top, one level too many would go.
@pytest.mark.parametrize(
    "own", [{r"^model\.language_model\.": "model."}, {r"^other\.": "another."}]
)
def test_own_key_mapping_wins(tmp_path, monkeypatch, own):
    tensors = _checkpoint(tmp_path / "model", 1, "5.5.0")
    state = _load(tmp_path / "model", monkeypatch, key_mapping = own).state_dict()
    for name, tensor in tensors.items():
        assert torch.equal(state[name].float(), tensor.float()), name


def test_adapter_on_a_sharded_base(tmp_path, monkeypatch):
    from unsloth import FastVisionModel

    tensors = _checkpoint(tmp_path / "model", 1, "5.5.0", shards = 3)
    model = FastVisionModel.get_peft_model(
        _load(tmp_path / "model", monkeypatch), r = 4, use_gradient_checkpointing = False
    )
    model.save_pretrained(tmp_path / "adapter")
    state = {
        name.replace("base_model.model.", "").replace(".base_layer.", "."): tensor
        for name, tensor in _load(tmp_path / "adapter", monkeypatch).state_dict().items()
    }
    assert any("lora_" in name for name in state)
    for name, tensor in tensors.items():
        assert torch.equal(state[name].float(), tensor.float()), name


def test_load_in_4bit(tmp_path, monkeypatch):
    bnb = pytest.importorskip("bitsandbytes")
    from unsloth.models import loader

    monkeypatch.setattr(loader, "ALLOW_BITSANDBYTES", True)
    options = {"load_in_4bit": True, "dtype": torch.bfloat16}
    _checkpoint(tmp_path / "nested", 1, "5.5.0", shards = 2)
    _checkpoint(tmp_path / "usual", 0, "5.5.4")
    _usual_names(tmp_path / "usual")
    got = _load(tmp_path / "nested", monkeypatch, **options)
    want = _load(tmp_path / "usual", monkeypatch, **options).state_dict()
    assert any(isinstance(module, bnb.nn.Linear4bit) for module in got.modules())
    got = got.state_dict()
    assert got.keys() == want.keys()
    for name in want:
        assert torch.equal(got[name], want[name]), name


def _usual_names(folder):
    from safetensors.torch import load_file, save_file
    usual = {
        name.replace("model.language_model.visual.", "model.visual."): tensor
        for name, tensor in load_file(folder / "model.safetensors").items()
    }
    save_file(usual, folder / "model.safetensors", {"format": "pt"})


def test_usual_names_get_no_key_mapping(tmp_path, monkeypatch):
    from unsloth.models import _utils
    from unsloth.models._utils import _nested_qwen3_5_key_mapping

    if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
        pytest.skip(reason = "this Transformers has no Qwen3.5")
    _checkpoint(tmp_path / "model", 0, "5.5.4")
    config = transformers.AutoConfig.from_pretrained(tmp_path / "model")
    assert _nested_qwen3_5_key_mapping(config, str(tmp_path / "model"))
    _usual_names(tmp_path / "model")
    assert _nested_qwen3_5_key_mapping(config, str(tmp_path / "model")) is None

    def read(*args, **kwargs):
        raise AssertionError("no names are read for these")

    monkeypatch.setattr(_utils, "_checkpoint_weight_names", read)
    for config.transformers_version in ("5.3.0", "5.6.0", "5.27.1", None):
        assert _nested_qwen3_5_key_mapping(config, "org/repo") is None
    config.model_type, config.transformers_version = "another", "5.5.4"
    assert _nested_qwen3_5_key_mapping(config, "org/repo") is None
    assert _nested_qwen3_5_key_mapping(config, str(tmp_path / "model")) is None
