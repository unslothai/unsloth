# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Qwen3.5 MoE checkpoints with one tensor per expert, through the real loaders."""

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


def test_a_stacked_model_after_it_keeps_its_names(tmp_path, monkeypatch):
    import shutil

    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file

    source = Path(snapshot_download(SPLIT))
    tensors = _stacked(_tensors(source))
    folder = tmp_path / "stacked"
    folder.mkdir()
    for file in source.iterdir():
        if file.is_file() and "safetensors" not in file.name:
            shutil.copyfile(file, folder / file.name)
    save_file(tensors, folder / "model.safetensors", {"format": "pt"})

    def saved(name, where):
        model = _load("vision", name, monkeypatch)
        _same(model, tensors, False)
        model.save_pretrained(tmp_path / where)
        return {n for n in _tensors(tmp_path / where) if ".mlp.experts." in n}

    first = saved(folder, "first")
    _load("vision", SPLIT, monkeypatch)
    assert saved(folder, "second") == first
