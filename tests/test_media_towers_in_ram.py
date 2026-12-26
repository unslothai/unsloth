# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Text-only runs keep the vision / audio weights in host RAM. No GPU here: the way out is patched, and on the way back
a dtype stands in for the GPU (`.to(float64)`)."""

import copy
import importlib.util
import os
import sys
import types

import pytest
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def towers(monkeypatch):
    package = types.ModuleType("mt_pkg")
    package.__path__ = []
    loader_utils = types.ModuleType("mt_pkg.loader_utils")
    loader_utils.is_distributed = lambda: False
    vision = types.ModuleType("mt_pkg.vision")
    vision._patch_trainer_move_keeps_host_embeddings = lambda: None
    vision._pin_device_to_decoder = lambda model, flag: setattr(model, flag, True) or True
    vision.clean_gpu_cache = lambda: None
    spec = importlib.util.spec_from_file_location(
        "mt_pkg.media_towers", os.path.join(HERE, "unsloth", "models", "media_towers.py")
    )
    module = importlib.util.module_from_spec(spec)
    for name, value in {
        "mt_pkg": package,
        "mt_pkg.loader_utils": loader_utils,
        "mt_pkg.vision": vision,
        "mt_pkg.media_towers": module,
    }.items():
        monkeypatch.setitem(sys.modules, name, value)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_MIN_BYTES", 0)
    monkeypatch.setattr(module, "_movable", lambda param: type(param) is nn.Parameter)
    return module


class _Host(nn.Module):
    device = property(lambda self: next(self.parameters()).device)


class _Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Linear(4, 4)

    def forward(self, x):
        return x


def _model(prefix = "visual"):
    model = _Host()
    model.model = _Host()
    model.model.language_model = nn.Module()
    model.model.language_model.embed_tokens = nn.Embedding(8, 4)
    model.model.language_model.audio_scale = nn.Linear(4, 4)  # beside the table: the decoder's own
    setattr(model.model, prefix, _Tower())
    model.lm_head = nn.Linear(4, 8)
    model.get_input_embeddings = types.MethodType(
        lambda self: self.model.language_model.embed_tokens, model
    )
    return model


@pytest.mark.parametrize("name", ["visual", "vision_tower", "multi_modal_projector", "audio_tower"])
def test_finds_the_towers_beside_the_decoder(towers, name):
    assert [n for n, _ in towers._towers(_model(name))] == [f"model.{name}"]


def test_a_text_model_has_no_towers(towers):
    assert towers._towers(_model("experts")) == []


def _real(model_type):
    import transformers

    small = dict(hidden_size = 16, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2)
    text = dict(small, num_key_value_heads = 2, vocab_size = 64)
    vision = dict(small, depth = 1, num_heads = 2, out_hidden_size = 16, image_size = 28, patch_size = 14)
    config = transformers.AutoConfig.for_model(model_type, text_config = text, vision_config = vision)
    with torch.device("meta"):
        return transformers.AutoModelForImageTextToText.from_config(config)


@pytest.mark.parametrize(
    "model_type, names",
    [
        ("qwen2_5_vl", {"visual"}),
        ("mistral3", {"vision_tower", "multi_modal_projector"}),
        ("llava", {"vision_tower", "multi_modal_projector"}),
    ],
)
def test_finds_the_towers_of_real_models(towers, model_type, names):
    try:
        model = _real(model_type)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        pytest.skip(f"this Transformers cannot build a small {model_type}: {error}")
    found = {name.rsplit(".", 1)[-1] for name, _ in towers._towers(model)}
    assert found == names


def test_an_image_brings_the_weights_back(towers, capsys):
    model = _model()
    size = towers.keep_media_towers_in_ram(model)
    assert size == sum(p.numel() * 4 for p in model.model.visual.parameters())
    assert model._unsloth_media_in_ram is True and model.model._unsloth_media_in_ram is True
    assert towers.keep_media_towers_in_ram(model) == 0  # once
    keeper = model.__dict__[towers._ATTR]
    keeper.device = torch.float64
    # Pixels sent to the tower's own device come along.
    assert model.model.visual(torch.zeros(1)).dtype == torch.float64
    assert {p.dtype for p in model.model.visual.parameters()} == {torch.float64}
    assert model.lm_head.weight.dtype == torch.float32
    assert model._unsloth_media_in_ram is False and model.model._unsloth_media_in_ram is False
    assert towers._ATTR not in model.__dict__
    assert (
        not model.model.visual._forward_pre_hooks
        and not model.model.visual.block._forward_pre_hooks
    )
    assert "An image or audio input arrived" in capsys.readouterr().out


def test_a_failed_way_back_is_tried_again(towers):
    model = _model()
    towers.keep_media_towers_in_ram(model)
    keeper = model.__dict__[towers._ATTR]
    keeper.device = "no such device"  # raises where a full GPU does
    with pytest.raises(RuntimeError):
        model.model.visual(torch.zeros(1))
    assert towers.towers_in_ram(model) and model._unsloth_media_in_ram
    keeper.device = torch.float64
    model.model.visual(torch.zeros(1))
    assert {p.dtype for p in model.model.visual.parameters()} == {torch.float64}
    assert towers.towers_in_ram(model) == [] and not model._unsloth_media_in_ram


def test_a_picture_in_generate_leaves_weights_that_can_train(towers):
    model = _model()
    towers.keep_media_towers_in_ram(model)
    model.__dict__[towers._ATTR].device = torch.float64
    with torch.inference_mode():
        model.model.visual(torch.zeros(1))
    block = model.model.visual.block
    assert not block.weight.is_inference()
    block(torch.ones(1, 4, dtype = torch.float64, requires_grad = True)).sum().backward()


def test_a_later_run_has_all_it_trains_on_the_gpu(towers):
    """Pictures after text: the LoRA made in RAM moves before the optimizer and a resumed state are built."""
    model = _model()
    towers.keep_media_towers_in_ram(model)
    model.requires_grad_(False)
    block = model.model.visual.block
    block.lora_A = nn.Linear(4, 4)
    model.__dict__[towers._ATTR].device = torch.float64
    trainer = types.SimpleNamespace(model = model, train_dataset = "images")
    assert towers._base_model(model) is model and towers.towers_in_ram(model) == [
        model.model.visual
    ]
    towers.keep_media_towers_in_ram_for_training(trainer)
    assert block.lora_A.weight.dtype == torch.float64 and block.weight.dtype == torch.float32
    assert towers.towers_in_ram(model) == [model.model.visual]


def test_a_copy_of_the_model_moves_its_own_towers(towers):
    model = _model()
    towers.keep_media_towers_in_ram(model)
    twin = copy.deepcopy(model)
    twin.__dict__[towers._ATTR].device = torch.float64
    twin.model.visual(torch.zeros(1))
    assert {p.dtype for p in twin.model.visual.parameters()} == {torch.float64}
    assert {p.dtype for p in model.model.visual.parameters()} == {torch.float32}


def test_a_trained_tower_stays(towers):
    model = _model()
    assert towers.keep_media_towers_in_ram(model, at_load = False) == 0
    model.requires_grad_(False)
    model.model.visual.block.lora_A = nn.Linear(4, 4)
    frozen = 4 * 4 * 4 + 4 * 4
    assert towers.keep_media_towers_in_ram(model, at_load = False) == frozen


def test_shared_weights_a_dispatched_tower_and_the_switch(towers, monkeypatch):
    model = _model()
    model.lm_head.weight = nn.Parameter(torch.zeros(4, 4))
    model.model.visual.block.weight = model.lm_head.weight
    assert towers.keep_media_towers_in_ram(model) == 0
    model = _model()
    model.model.visual._hf_hook = object()
    assert towers.keep_media_towers_in_ram(model) == 0
    monkeypatch.setenv("UNSLOTH_MEDIA_TOWERS_IN_RAM", "0")
    assert towers.keep_media_towers_in_ram(_model()) == 0


def test_model_to_leaves_the_towers_and_device_is_the_decoders():
    source = open(os.path.join(HERE, "unsloth", "models", "vision.py"), encoding = "utf-8").read()
    import ast

    ns = {"torch": torch}
    for node in ast.parse(source).body:
        if getattr(node, "name", None) in ("_host_offloaded_embeddings", "_pin_device_to_decoder"):
            exec(ast.get_source_segment(source, node), ns)
    model = _model()
    assert ns["_host_offloaded_embeddings"](model) == []
    model.model.visual._unsloth_media_tower_in_ram = True
    assert ns["_host_offloaded_embeddings"](model) == [model.model.visual]
    model.model.visual._unsloth_media_tower_in_ram = False
    assert ns["_host_offloaded_embeddings"](model) == []


def test_training_asks_the_datasets(towers, monkeypatch):
    seen = []
    trainer_module = types.ModuleType("mt_root.trainer")
    trainer_module._is_text_only_dataset = lambda data: data == "text"
    trainer_module._is_text_only_eval_dataset = lambda data: data in (None, "text")
    root = types.ModuleType("mt_root")
    root.__path__ = []
    monkeypatch.setitem(sys.modules, "mt_root", root)
    monkeypatch.setitem(sys.modules, "mt_root.trainer", trainer_module)
    monkeypatch.setitem(
        towers.keep_media_towers_in_ram_for_training.__globals__, "__package__", "mt_root.models"
    )
    monkeypatch.setattr(
        towers, "keep_media_towers_in_ram", lambda model, at_load: seen.append(at_load) or 1
    )
    run = towers.keep_media_towers_in_ram_for_training
    trainer = lambda **kw: types.SimpleNamespace(model = _model(), **kw)
    assert run(trainer(train_dataset = "text")) == 1 and seen == [False]
    assert run(trainer(train_dataset = "images")) == 0
    assert run(trainer(train_dataset = "text", eval_dataset = "images")) == 0
    assert run(types.SimpleNamespace(model = "a/name", train_dataset = "text")) == 0
    vllm = trainer(train_dataset = "text")
    vllm.model.vllm_engine = object()
    assert run(vllm) == 0 and seen == [False]
    monkeypatch.setattr(towers, "_movable", lambda param: False)  # a CPU machine
    monkeypatch.delitem(sys.modules, "mt_root.trainer")
    assert run(trainer(train_dataset = "text")) == 0


def test_the_device_is_found_without_a_walk_and_stays_live():
    source = open(os.path.join(HERE, "unsloth", "models", "vision.py"), encoding = "utf-8").read()
    import ast

    ns = {"torch": torch}
    for node in ast.parse(source).body:
        if getattr(node, "name", None) == "_pin_device_to_decoder":
            exec(ast.get_source_segment(source, node), ns)

    class Weight:
        def __init__(self, place):
            self.device = torch.device(place)

    walks = []

    class Host:
        device = property(lambda self: self.weights[0].device)

        def __init__(self):
            self.weights = [Weight("cpu"), Weight("cuda:0"), Weight("cuda:1")]

        def parameters(self):
            walks.append(1)
            return iter(self.weights)

    host = Host()
    assert ns["_pin_device_to_decoder"](host, "_unsloth_media_in_ram")
    assert [host.device for _ in range(5)] == [torch.device("cuda:0")] * 5 and len(walks) == 1
    host.weights[1].device = torch.device("cuda:1")  # model.to(...)
    assert host.device == torch.device("cuda:1") and len(walks) == 1
    host.weights[1].device = torch.device("cpu")
    del host.weights[2]
    assert host.device == torch.device("cpu")
    host._unsloth_media_in_ram = False
    host.weights[0].device = torch.device("cuda:0")
    assert host.device == torch.device("cuda:0")
