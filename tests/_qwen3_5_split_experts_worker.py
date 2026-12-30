# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import torch
import transformers
from torch.utils._device import _device_constructors

# Call before the harness wraps the constructors, or meta models get CPU buffers.
_device_constructors()
sys.path.insert(0, str(Path(__file__).resolve().parent / "version_compat"))
from test_trl_fake_train_cpu import _cpu_only_torch  # noqa: E402, F401
import _zoo_aggressive_cuda_spoof as _spoof  # noqa: E402

# conftest undoes the harness's spoof after the first file that loads it.
_spoof.apply()

if not hasattr(transformers, "Qwen3_5MoeForConditionalGeneration"):
    pytest.skip(reason = "this Transformers has no Qwen3.5 MoE", allow_module_level = True)

SPLIT = "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6"


def _tensors(folder):
    from safetensors.torch import load_file

    out = {}
    for file in Path(folder).glob("*.safetensors"):
        out.update(load_file(file))
    return out


def _stacked(tensors):
    out = {}
    for name, tensor in tensors.items():
        head, found, tail = name.partition(".mlp.experts.0.")
        if not found:
            if ".mlp.experts." not in name:
                out[name] = tensor
            continue
        if tail == "up_proj.weight":
            continue
        count = sum(
            n.startswith(head + ".mlp.experts.") and n.endswith("." + tail) for n in tensors
        )
        every = [f"{head}.mlp.experts.{i}." for i in range(count)]
        if tail == "down_proj.weight":
            out[head + ".mlp.experts.down_proj"] = torch.stack([tensors[e + tail] for e in every])
        else:
            out[head + ".mlp.experts.gate_up_proj"] = torch.stack(
                [
                    torch.cat([tensors[e + "gate_proj.weight"], tensors[e + "up_proj.weight"]])
                    for e in every
                ]
            )
    return out


def _load(how, name, monkeypatch):
    from unsloth import FastLanguageModel, FastVisionModel

    # The harness has no card for the fused layer that Transformers builds at load.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    loader = FastVisionModel if how == "vision" else FastLanguageModel
    model, _ = loader.from_pretrained(
        str(name),
        load_in_4bit = False,
        dtype = torch.float32,
        max_seq_length = 64,
        device_map = {"": "cpu"},
        use_gradient_checkpointing = False,
        **(dict(text_only = True) if how == "text_only" else {}),
    )
    return model


def _same(model, tensors, text_only):
    state = model.state_dict()
    if text_only:
        tensors = {
            name.replace("model.language_model.", "model."): tensor
            for name, tensor in tensors.items()
            if "visual" not in name
        }
    assert sum(".mlp.experts." in name for name in tensors) >= 4
    for name, tensor in tensors.items():
        assert torch.equal(state[name].float(), tensor.float()), name


@pytest.mark.parametrize("how", ["vision", "language", "text_only"])
def test_every_expert_is_read(how, monkeypatch):
    from huggingface_hub import snapshot_download
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping

    before = len(get_checkpoint_conversion_mapping("qwen3_5_moe_text") or [])
    tensors = _stacked(_tensors(snapshot_download(SPLIT)))
    _same(_load(how, SPLIT, monkeypatch), tensors, how == "text_only")
    assert len(get_checkpoint_conversion_mapping("qwen3_5_moe_text") or []) == before


def _write(
    folder,
    tensors,
    config = None,
):
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file

    folder.mkdir()
    for file in Path(snapshot_download(SPLIT)).iterdir():
        if file.is_file() and "safetensors" not in file.name:
            shutil.copyfile(file, folder / file.name)
    if config is not None:
        config.save_pretrained(folder)
    save_file(tensors, folder / "model.safetensors", {"format": "pt"})
    return folder


def _expert_names(model, folder):
    model.save_pretrained(folder)
    return {n for n in _tensors(folder) if ".mlp.experts." in n}


def test_a_text_checkpoint_is_read(tmp_path, monkeypatch):
    from huggingface_hub import snapshot_download

    tensors = {
        name.replace("model.language_model.", "model."): tensor
        for name, tensor in _tensors(snapshot_download(SPLIT)).items()
        if "visual" not in name
    }
    config = transformers.AutoConfig.from_pretrained(SPLIT).get_text_config()
    config.architectures = ["Qwen3_5MoeForCausalLM"]
    folder = _write(tmp_path / "text", tensors, config)
    assert transformers.AutoConfig.from_pretrained(folder).model_type == "qwen3_5_moe_text"
    _same(_load("language", folder, monkeypatch), _stacked(tensors), False)


def test_a_stacked_model_keeps_its_names_after_and_during_it(tmp_path, monkeypatch):
    from huggingface_hub import snapshot_download

    from unsloth.models._utils import _qwen3_5_split_experts

    split = _tensors(snapshot_download(SPLIT))
    tensors = _stacked(split)
    # As Qwen/Qwen3.5-35B-A3B: only the MTP layer has one tensor per expert.
    layer = "model.language_model.layers.0.mlp.experts."
    mtp = {n.replace("model.language_model", "mtp"): t for n, t in split.items() if layer in n}
    assert "mtp.layers.0.mlp.experts.0.gate_proj.weight" in mtp
    folder = _write(tmp_path / "stacked", {**tensors, **mtp})

    def saved(where):
        model = _load("vision", folder, monkeypatch)
        _same(model, tensors, False)
        return _expert_names(model, tmp_path / where)

    first = saved("first")
    assert first == {name for name in tensors if ".mlp.experts." in name}
    _load("vision", SPLIT, monkeypatch)
    assert saved("second") == first
    with _qwen3_5_split_experts(transformers.AutoConfig.from_pretrained(SPLIT), SPLIT):
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(saved, "third").result() == first
