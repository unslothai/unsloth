# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Spill errors should point to offload_layers="auto", not llm_int8_enable_fp32_cpu_offload."""

import inspect
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from unsloth.models import loader_utils as lu  # noqa: E402
from unsloth.models.loader_utils import (  # noqa: E402
    _BNB_CPU_SPILL_PREFIX,
    raise_if_bnb_cpu_spill,
)


@pytest.mark.parametrize("module", ["quantizer_bnb_4bit", "quantizer_bnb_8bit"])
def test_prefix_matches_the_installed_transformers(module):
    quantizer = pytest.importorskip(f"transformers.quantizers.{module}")
    assert _BNB_CPU_SPILL_PREFIX in inspect.getsource(quantizer)


def _spill_error():
    return ValueError(
        _BNB_CPU_SPILL_PREFIX + ". Make sure you have enough GPU RAM to fit the quantized model."
    )


def test_spill_points_at_offload_layers():
    original = _spill_error()
    with pytest.raises(ValueError) as info:
        raise_if_bnb_cpu_spill(original, "unsloth/Mistral-Small-3.2-24B-Instruct-2506")
    message = str(info.value)
    assert message.startswith("Unsloth: unsloth/Mistral-Small-3.2-24B-Instruct-2506 does not fit")
    assert 'offload_layers = "auto"' in message
    assert "llm_int8_enable_fp32_cpu_offload" not in message
    assert info.value.__cause__ is original


def test_spill_with_offload_auto_already_requested():
    with pytest.raises(ValueError) as info:
        raise_if_bnb_cpu_spill(_spill_error(), "m", "auto")
    assert "offload_layers" not in str(info.value)
    assert "max_seq_length" in str(info.value)


def test_spill_with_a_layer_count_suggests_more_layers():
    with pytest.raises(ValueError) as info:
        raise_if_bnb_cpu_spill(_spill_error(), "m", 4)
    assert "Raise offload_layers" in str(info.value)


def test_eight_bit_is_not_pointed_at_offload_layers():
    with pytest.raises(ValueError) as info:
        raise_if_bnb_cpu_spill(_spill_error(), "m", None, load_in_8bit = True)
    assert "offload_layers" not in str(info.value)
    assert "load_in_4bit = True" in str(info.value)


def test_a_callers_quantization_config_gets_a_hint_that_works():
    from types import SimpleNamespace

    with pytest.raises(ValueError) as info:
        raise_if_bnb_cpu_spill(
            _spill_error(), "m", quantization_config = SimpleNamespace(load_in_8bit = True)
        )
    assert "offload_layers" not in str(info.value)
    with pytest.raises(ValueError) as info:
        raise_if_bnb_cpu_spill(
            _spill_error(), "m", quantization_config = SimpleNamespace(load_in_8bit = False)
        )
    assert "instead of a quantization_config" in str(info.value)


def test_a_callers_own_dict_map_keeps_the_transformers_error():
    original = _spill_error()
    assert raise_if_bnb_cpu_spill(original, "m", device_map = {"model": 0, "lm_head": "cpu"}) is None


@pytest.mark.parametrize("device_map", ["cpu", "cpu:0"])
def test_a_callers_cpu_map_keeps_the_transformers_error(device_map):
    import torch
    assert raise_if_bnb_cpu_spill(_spill_error(), "m", device_map = device_map) is None
    assert raise_if_bnb_cpu_spill(_spill_error(), "m", device_map = torch.device(device_map)) is None


@pytest.mark.parametrize(
    "error",
    [ValueError("Unrecognized configuration class"), RuntimeError(_BNB_CPU_SPILL_PREFIX)],
)
def test_other_errors_are_left_alone(error):
    assert raise_if_bnb_cpu_spill(error, "m") is None


@pytest.mark.parametrize(
    "path, cls",
    [("unsloth/models/llama.py", "FastLlamaModel"), ("unsloth/models/vision.py", "FastBaseModel")],
)
def test_both_loaders_route_load_errors_through_it(path, cls):
    import ast

    tree = ast.parse((ROOT / path).read_text(encoding = "utf-8"))
    method = next(
        node
        for c in tree.body
        if isinstance(c, ast.ClassDef) and c.name == cls
        for node in c.body
        if isinstance(node, ast.FunctionDef) and node.name == "from_pretrained"
    )
    handlers = [
        h
        for node in ast.walk(method)
        if isinstance(node, ast.Try)
        for h in node.handlers
        if isinstance(h.type, ast.Name) and h.type.id == "ValueError"
    ]
    routed = [
        h
        for h in handlers
        if any(
            isinstance(s, ast.Expr)
            and isinstance(s.value, ast.Call)
            and getattr(s.value.func, "id", None) == "raise_if_bnb_cpu_spill"
            and getattr(s.value.args[2], "id", None).endswith("_offload_layers_requested")
            for s in h.body
        )
        and isinstance(h.body[-1], ast.Raise)
        and h.body[-1].exc is None
    ]
    assert len(routed) == 1


def _tiny(device = "cpu", quantized = True):
    import transformers

    config = transformers.LlamaConfig(
        vocab_size = 32,
        hidden_size = 8,
        intermediate_size = 16,
        num_hidden_layers = 1,
        num_attention_heads = 2,
    )
    with torch.device(device):
        model = transformers.LlamaForCausalLM(config)
    model.is_loaded_in_4bit = quantized
    return model


@pytest.fixture
def note(monkeypatch):
    import transformers

    monkeypatch.setattr(transformers.Trainer, "__init__", transformers.Trainer.__init__)
    monkeypatch.delenv("UNSLOTH_TP_SIZE", raising = False)  # another test file leaves it set
    monkeypatch.setattr(lu, "DEVICE_TYPE_TORCH", "cuda")

    def run(
        model,
        device_map = "sequential",
        **options,
    ):
        lu.note_all_cpu_bnb_load(model, "org/model", device_map = device_map, **options)
        return getattr(model, "_unsloth_all_cpu_load", None)

    return run


def test_an_all_cpu_load_says_so_and_is_not_trained(note, capsys):
    model = _tiny()
    message = note(model)
    assert capsys.readouterr().out.splitlines() == [message]
    assert message.startswith("Unsloth: org/model does not fit in GPU memory")
    assert "all of it is on the CPU" in message and 'offload_layers = "auto"' in message
    assert model(input_ids = torch.tensor([[1, 2]])).logits.shape == (1, 2, 32)
    from unsloth import FastLanguageModel, FastModel

    for cls in (FastLanguageModel, FastModel):
        with pytest.raises(ValueError, match = "cannot be trained"):
            cls.get_peft_model(model, r = 4)


def test_a_trainer_on_a_loaded_adapter_is_stopped(note, tmp_path):
    import peft
    import transformers

    def trainer(model, **options):
        args = transformers.TrainingArguments(output_dir = str(tmp_path), report_to = "none")
        args = types.SimpleNamespace(device = torch.device(options["device"])) if options else args
        return transformers.Trainer(model = model, args = args)

    config = peft.LoraConfig(r = 2, target_modules = ["q_proj"], task_type = "CAUSAL_LM")
    marked, free = _tiny(), _tiny()
    assert note(marked)
    with pytest.raises(ValueError, match = "cannot be trained"):
        trainer(peft.get_peft_model(marked, config), device = "cuda")
    # Training on the CPU on purpose, and every other model, reach the trainer itself.
    built = []
    checked = transformers.Trainer.__init__.__wrapped__
    assert checked is not transformers.Trainer.__init__
    for model, device in ((marked, "cpu"), (free, "cuda")):
        try:
            trainer(model, device = device)
        except ValueError as error:
            assert "cannot be trained" not in str(error)
        except Exception:
            pass  # the stand-in arguments go no further than transformers' own checks
        built.append(device)
    assert built == ["cpu", "cuda"]


def test_a_model_from_model_init_is_stopped(note):
    import transformers

    marked, free = _tiny(), _tiny()
    assert note(marked)

    def init(model, device):
        trainer = types.SimpleNamespace(
            model_init = lambda: model, args = types.SimpleNamespace(device = torch.device(device))
        )
        return transformers.Trainer.call_model_init(trainer)

    with pytest.raises(ValueError, match = "cannot be trained"):
        init(marked, "cuda")
    assert init(marked, "cpu") is marked
    assert init(free, "cuda") is free


def test_other_loads_are_not_marked(note, monkeypatch, capsys):
    assert note(_tiny(quantized = False)) is None
    assert note(_tiny("meta")) is None
    assert note(_tiny(), device_map = {"": "cpu"}) is None
    assert note(_tiny(), device_map = "cpu") is None
    assert note(_tiny(), device_map = torch.device("cpu")) is None
    assert note(_tiny(), max_memory = {"cpu": "8GiB"}) is None
    assert note(_tiny(), max_memory = {0: 0, "cpu": "8GiB"}) is None
    monkeypatch.setattr(lu, "DEVICE_TYPE_TORCH", "cpu")
    assert note(_tiny()) is None
    assert not capsys.readouterr().out


def test_a_model_moved_to_the_gpu_since_may_train(note):
    model = _tiny()
    assert note(model)
    lu.refuse_training_all_cpu_load(model.to("meta"))
    lu.refuse_training_all_cpu_load(None)


@pytest.mark.parametrize("path", ["llama", "vision"])
def test_both_loaders_note_it(path):
    source = (ROOT / f"unsloth/models/{path}.py").read_text(encoding = "utf-8")
    assert source.count("        note_all_cpu_bnb_load(\n            model,") == 1
