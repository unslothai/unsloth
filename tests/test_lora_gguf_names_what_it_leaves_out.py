# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

_MODULE = Path(__file__).resolve().parents[1] / "unsloth" / "_lora_gguf_converter.py"
LORA_CONVERTER_RUNNER = runpy.run_path(str(_MODULE))["LORA_CONVERTER_RUNNER"]

_CONVERTER = """
import json, sys
hparams = {hparams!r}

class Tensor:
    def __init__(self, value, size = 1):
        self.value, self.shape = value, (size, 2)
    def __ne__(self, other):
        return Tensor(self.value != other)
    def any(self):
        return self.value

class Plain:
    model_arch = "plain"
    held = None
    @classmethod
    def filter_tensors(cls, item):
        name, data = item
        return None if name.startswith("encoder.") else (name.replace("language_model.", ""), data)
    def modify_tensors(self, data, name, bid):
        if "encoder." in name:
            raise ValueError("Can not map tensor " + name)
        if ".experts." in name:
            self.held = (self.held or []) + [data]
            if len(self.held) == 2:
                yield name, Tensor(1, 2)
        elif "unknown" not in name:
            yield name, data

class Wrapper(Plain):
    model_arch = "unused"
    impl: Plain
    {inner}

model_class = {model_class}

class LoraTorchTensor:
    def dim(self) -> int:
        return 2

class LoraModel(model_class):
    model_arch = model_class.model_arch

with open(sys.argv[1] + "/lora.json") as f:
    lora_model = {{name: Tensor(value) for name, value in json.load(f).items()}}
model, count = LoraModel(), 0
for name in lora_model:
    if name.endswith(".lora_A.weight"):
        kept = LoraModel.filter_tensors((name[len("base_model.model."):].replace(".lora_A", ""), Tensor(1)))
        count += len(list(model.modify_tensors(kept[1], kept[0], 0))) if kept else 0
print("TENSORS", count, file = sys.stderr)
print("CONVERTED", LoraModel.__mro__[1].__name__, LoraModel.model_arch)
"""
_INNER = """
    class Ministral3Model(Plain):
        model_arch = "mistral3"
    class Mistral4Model(Plain):
        model_arch = "mistral4"
"""


def _run(
    tmp_path,
    layers = (),
    hparams = None,
    model_class = "Plain",
    inner = "",
    weights = True,
    untrained = (),
    towers = None,
):
    script = tmp_path / "convert_lora_to_gguf.py"
    script.write_text(
        _CONVERTER.format(hparams = hparams or {}, model_class = model_class, inner = inner)
    )
    adapter = tmp_path / "adapter"
    adapter.mkdir(exist_ok = True)
    header = {"__metadata__": {"format": "pt"}}
    for layer in layers:
        for half in ("lora_A", "lora_B"):
            header[f"base_model.model.{layer}.{half}.weight"] = {
                "dtype": "F32",
                "shape": [0],
                "data_offsets": [0, 0],
            }
    values = {n: "lora_B" not in n or not any(u in n for u in untrained) for n in header}
    values.pop("__metadata__")
    (adapter / "lora.json").write_text(json.dumps(values))
    env = dict(os.environ)
    if towers is not None:
        (tmp_path / "towers.json").write_text(json.dumps(towers))
        env["UNSLOTH_LORA_GGUF_TOWERS"] = str(tmp_path / "towers.json")
    data = json.dumps(header).encode()
    if weights:
        (adapter / "adapter_model.safetensors").write_bytes(len(data).to_bytes(8, "little") + data)
    return subprocess.run(
        [sys.executable, "-c", LORA_CONVERTER_RUNNER, str(script), str(adapter)],
        capture_output = True,
        text = True,
        env = env,
    )


_TEXT = ("model.language_model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.v_proj")
_VISION = (
    "model.vision_tower.encoder.layers.0.self_attn.q_proj",
    "model.visual.blocks.0.attn.qkv",
    "model.audio_tower.layers.0.fc1",
)


@pytest.mark.parametrize("weights", [True, False])
def test_a_text_lora_is_converted_without_a_word(tmp_path, weights):
    done = _run(tmp_path, _TEXT, weights = weights)
    assert done.stdout.split() == ["CONVERTED", "Plain", "plain"], done.stderr


@pytest.mark.parametrize(
    "old, new",
    [
        ("class LoraModel(model_class)", "class LoraModel(model_class, object)"),
        ("model_arch = model_class.model_arch", "model_arch = getattr(model_class, 'model_arch')"),
        ("hparams = ", "config = "),
        ("class LoraTorchTensor", "del Plain.filter_tensors\nclass LoraTorchTensor"),
    ],
)
def test_a_converter_with_other_lines_runs_as_it_is(tmp_path, monkeypatch, old, new):
    converter = _CONVERTER.replace(old, new)
    assert _CONVERTER.count(old) == 1
    if "filter_tensors" in new:
        converter = converter.replace("LoraModel.filter_tensors(", "(lambda item: item)(")
    monkeypatch.setitem(globals(), "_CONVERTER", converter)
    done = _run(tmp_path, _TEXT)
    assert done.stdout.split() == ["CONVERTED", "Plain", "plain"], done.stderr
    done = _run(tmp_path, _TEXT + _VISION[1:])
    converted, warning = done.stdout.splitlines()
    assert warning.startswith("Unsloth: Warning: 2 of the 4 trained layers are vision / audio")


def test_the_vision_layers_that_stay_out_are_counted(tmp_path):
    done = _run(tmp_path, _TEXT + _VISION)
    converted, warning = done.stdout.splitlines()
    assert warning.startswith("Unsloth: Warning: 3 of the 5 trained layers are vision / audio")
    assert converted.startswith("CONVERTED")


def test_a_lora_on_the_vision_layers_alone_is_refused(tmp_path):
    done = _run(tmp_path, _VISION)
    assert done.returncode == 1 and "CONVERTED" not in done.stdout
    # The form in which save.py reads the reason from the last lines.
    assert done.stderr.startswith("RuntimeError: This LoRA trained only the vision / audio layers")
    assert len(done.stderr.strip().splitlines()) == 1


@pytest.mark.parametrize(
    "hparams, expected",
    [
        ({"text_config": {"model_type": "mistral"}, "model_type": "mistral3"}, "Ministral3Model"),
        ({"text_config": {"model_type": "mistral4"}, "model_type": "mistral3"}, "Mistral4Model"),
        ({"model_type": "ministral3"}, "Ministral3Model"),
    ],
)
def test_mistral_3_is_converted_with_the_class_that_does_the_work(tmp_path, hparams, expected):
    done = _run(tmp_path, _TEXT, hparams, "Wrapper", _INNER)
    arch = {"Ministral3Model": "mistral3", "Mistral4Model": "mistral4"}[expected]
    assert done.stdout.split() == ["CONVERTED", expected, arch], done.stderr


def test_an_unknown_wrapper_is_refused(tmp_path):
    done = _run(tmp_path, _TEXT, {}, "Wrapper")
    assert done.returncode == 1 and "it would write the base model" in done.stderr


_SPEECH = ("encoder.layers.0.ff1.up_proj", "encoder.layers.0.ff2.down_proj")


@pytest.mark.parametrize("prefix", ["", "model."])
@pytest.mark.parametrize("towers", [True, False])
def test_a_speech_tower_called_encoder_alone_is_refused(tmp_path, prefix, towers):
    layers = [prefix + layer for layer in _SPEECH]
    done = _run(tmp_path, layers, towers = layers if towers else None)
    assert done.returncode == 1
    if towers:
        assert "CONVERTED" not in done.stdout
        assert "trained only the vision / audio layers" in done.stderr.splitlines()[-1]
    elif not prefix:
        assert "TENSORS 0" in done.stderr
        assert "trained only layers that the file cannot hold" in done.stderr.splitlines()[-1]


@pytest.mark.parametrize("prefix", ["", "model."])
def test_the_text_half_of_a_speech_lora_is_written(tmp_path, prefix):
    speech = [prefix + layer for layer in _SPEECH]
    done = _run(tmp_path, [*_TEXT, *speech], towers = speech)
    assert done.returncode == 0, done.stderr
    assert "TENSORS 2" in done.stderr
    assert "Unsloth: Warning: 2 of the 4 trained layers are vision / audio" in done.stdout


def test_a_file_with_untrained_layers_alone_is_refused(tmp_path):
    done = _run(tmp_path, _TEXT + _VISION, untrained = _TEXT)
    assert done.returncode == 1
    assert "trained only the vision / audio layers" in done.stderr.splitlines()[-1]


def test_untrained_layers_and_joined_experts_are_no_loss(tmp_path):
    experts = [f"model.layers.0.mlp.experts.{i}.up_proj" for i in range(2)]
    done = _run(tmp_path, [*_TEXT, *_VISION, *experts], untrained = _VISION)
    assert done.stdout.split() == ["CONVERTED", "Plain", "plain"], done.stderr


def test_an_untrained_neighbour_does_not_stand_in_for_a_dropped_layer(tmp_path):
    neighbour = "model.layers.0.mlp.up_proj"
    done = _run(tmp_path, [neighbour, "model.layers.0.mlp.unknown_proj"], untrained = [neighbour])
    assert "TENSORS 1" in done.stderr and done.returncode == 1
    assert "trained only layers that the file cannot hold" in done.stderr.splitlines()[-1]


def test_a_layer_the_converter_drops_is_named(tmp_path):
    done = _run(tmp_path, [*_TEXT, "model.unknown.proj"])
    assert "1 of the 3 trained layers" in done.stdout and "model.unknown.proj" in done.stdout


def _names_outside_the_text(model):
    from unsloth.save import _outside_the_text_decoder
    outside = _outside_the_text_decoder(model)
    return {name for name, _ in model.named_modules() if name and outside(name)}


def _toy(config, **children):
    import torch

    model = torch.nn.Module()
    for name, child in children.items():
        model.add_module(name, child)
    model.config = config
    return model


@pytest.mark.parametrize("finds_the_decoder", [True, False])
def test_the_model_itself_says_what_its_text_decoder_is(finds_the_decoder):
    from types import SimpleNamespace

    import torch

    text = torch.nn.ModuleDict(
        {"model": torch.nn.ModuleDict({"embed_tokens": torch.nn.Embedding(4, 2)})}
    )
    text["lm_head"] = torch.nn.Linear(2, 4)
    model = _toy(
        SimpleNamespace(
            get_text_config = lambda: "text", encoder_config = SimpleNamespace(model_type = "speech")
        ),
        language_model = text,
        encoder = torch.nn.ModuleDict({"up_proj": torch.nn.Linear(2, 2)}),
    )
    model.get_decoder = lambda: text["model"] if finds_the_decoder else model
    model.get_input_embeddings = lambda: text["model"]["embed_tokens"]
    model.get_output_embeddings = lambda: text["lm_head"]
    outside = _names_outside_the_text(model)
    assert {"encoder", "encoder.up_proj"} <= outside
    assert not outside & {"language_model.model.embed_tokens", "language_model.lm_head"}


@pytest.mark.parametrize("kind", ["text", "encoder_decoder", "draft"])
def test_a_text_model_has_no_tower(kind):
    from types import SimpleNamespace

    import torch

    text = SimpleNamespace(model_type = "text")
    config = SimpleNamespace(is_encoder_decoder = kind == "encoder_decoder")
    if kind == "encoder_decoder":
        config.encoder = SimpleNamespace(model_type = "text")
    if kind == "draft":
        config.text_config = text
    config.get_text_config = lambda: config if kind == "text" else text
    model = _toy(config, pre_projection = torch.nn.Linear(2, 2), decoder = torch.nn.Linear(2, 2))
    model.get_decoder = lambda: model.decoder
    model.get_input_embeddings = model.get_output_embeddings = lambda: None
    assert _names_outside_the_text(model) == set()
