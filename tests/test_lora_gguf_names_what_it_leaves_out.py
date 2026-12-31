# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""llama.cpp applies a LoRA GGUF to the text model only: the export says so, and never writes the base model instead."""

import json
import subprocess
import sys

import pytest

from unsloth._lora_gguf_converter import LORA_CONVERTER_RUNNER

_CONVERTER = """
import sys
hparams = {hparams!r}

class Plain:
    model_arch = "plain"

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
):
    script = tmp_path / "convert_lora_to_gguf.py"
    script.write_text(
        _CONVERTER.format(hparams = hparams or {}, model_class = model_class, inner = inner)
    )
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    header = {"__metadata__": {"format": "pt"}}
    for layer in layers:
        for half in ("lora_A", "lora_B"):
            header[f"base_model.model.{layer}.{half}.weight"] = {
                "dtype": "F32",
                "shape": [0],
                "data_offsets": [0, 0],
            }
    data = json.dumps(header).encode()
    if weights:
        (adapter / "adapter_model.safetensors").write_bytes(len(data).to_bytes(8, "little") + data)
    return subprocess.run(
        [sys.executable, "-c", LORA_CONVERTER_RUNNER, str(script), str(adapter)],
        capture_output = True,
        text = True,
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
    ],
)
def test_a_converter_with_other_lines_runs_as_it_is(tmp_path, monkeypatch, old, new):
    assert _CONVERTER.count(old) == 1
    monkeypatch.setitem(globals(), "_CONVERTER", _CONVERTER.replace(old, new))
    done = _run(tmp_path, _TEXT)
    assert done.stdout.split() == ["CONVERTED", "Plain", "plain"], done.stderr


def test_the_vision_layers_that_stay_out_are_counted(tmp_path):
    done = _run(tmp_path, _TEXT + _VISION)
    warning, converted = done.stdout.splitlines()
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
    # The wrapper hands write() to a second model, which holds the base weights and not the LoRA.
    done = _run(tmp_path, _TEXT, hparams, "Wrapper", _INNER)
    arch = {"Ministral3Model": "mistral3", "Mistral4Model": "mistral4"}[expected]
    assert done.stdout.split() == ["CONVERTED", expected, arch], done.stderr


def test_an_unknown_wrapper_is_refused(tmp_path):
    done = _run(tmp_path, _TEXT, {}, "Wrapper")
    assert done.returncode == 1 and "it would write the base model" in done.stderr
