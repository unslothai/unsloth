# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The fingerprint that keeps decode graphs between two generates sees every change that makes a kept graph wrong, and
nothing else. It asks fewer modules than before (_module_walk.modules_with), so each case is checked against the plain
hasattr search over model.modules()."""

import inspect

import pytest
import torch

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
import unsloth  # noqa: E402, F401

from unsloth._module_walk import modules_with, walk_modules, walk_parameters  # noqa: E402
from unsloth.models import _decode_graphs as G  # noqa: E402
from unsloth.models import _generic_decode_graphs as generic  # noqa: E402

NAMES = ("disable_adapters", "active_adapter")


def _model(targets = ("q_proj", "v_proj", "down_proj"), save = None):
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
    )
    lora = peft.LoraConfig(r = 4, target_modules = list(targets), modules_to_save = save)
    model = peft.get_peft_model(transformers.LlamaForCausalLM(config), lora)
    model.add_adapter("other", peft.LoraConfig(r = 4, target_modules = list(targets)))
    return model


@pytest.fixture(params = ["llama", "generic"])
def fingerprint(request, monkeypatch):
    if request.param == "generic":
        monkeypatch.setattr(generic._BACKEND, "device_type", "cpu", raising = False)
        run = lambda model: generic._fingerprint(model.base_model.model)
    else:
        source = inspect.getsource(G._fingerprint)
        assert source.count('.type != "cuda"') == 1
        scope = dict(G.__dict__)
        exec(
            source.replace('.type != "cuda"', '.type != "cpu"').replace(
                "from ..kernels", "from unsloth.kernels"
            ),
            scope,
        )

        def run(model):
            base = model.base_model.model
            scope["WEIGHTS_EPOCH"] = G.WEIGHTS_EPOCH  # the copy has its own globals
            for layer in base.model.layers:
                layer.self_attn.__dict__["rotary_emb"] = None
            return scope["_fingerprint"](base, base.model.layers, 8)

    return run


def _switch(model):
    model.set_adapter("other")


def _disable(model):
    model.base_model.disable_adapter_layers()


def _merge(model):
    model.base_model.model.model.layers[1].self_attn.v_proj.merge()


def _add_layer(model):
    model.base_model.model.model.extra = torch.nn.Linear(4, 4)


def _dtype(model):
    model.base_model.model.model.layers[0].mlp.down_proj.lora_A["default"].to(torch.float16)


def _replace(model):
    layer = model.base_model.model.model.layers[0].self_attn.q_proj.base_layer
    layer.weight = torch.nn.Parameter(layer.weight.detach().clone(), requires_grad = False)


def _epoch(model):
    G.WEIGHTS_EPOCH += 1


CHANGES = [_switch, _disable, _merge, _add_layer, _dtype, _replace, _epoch]


@pytest.mark.parametrize("change", CHANGES, ids = lambda f: f.__name__.strip("_"))
def test_each_change_between_two_generates_is_seen(change, fingerprint, monkeypatch):
    monkeypatch.setattr(G, "WEIGHTS_EPOCH", G.WEIGHTS_EPOCH)
    model = _model()
    before = fingerprint(model)
    assert before is not None and before == fingerprint(model)
    change(model)
    after = fingerprint(model)
    assert after != before
    # Several active or switched-off adapters may refuse graphs (None); otherwise the new state is stable.
    assert after == fingerprint(model)


def test_an_optimizer_step_keeps_the_graphs(fingerprint):
    model = _model()
    before = fingerprint(model)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.add_(1.0)
    assert fingerprint(model) == before


@pytest.mark.parametrize("save", [None, ["lm_head"]])
def test_the_search_finds_what_hasattr_finds(save):
    model = _model(save = save)
    base = model.base_model.model
    # By instance attribute, buffer, submodule, class attribute, property and a class's own __getattr__.
    linear = lambda: torch.nn.Linear(2, 2)
    base.a, base.b, base.c = linear(), linear(), linear()
    base.a.active_adapter = "x"
    base.b.register_buffer("active_adapter", torch.zeros(1))
    base.c.disable_adapters = linear()

    class ByClass(torch.nn.Module):
        disable_adapters = False

    class ByProperty(torch.nn.Module):
        active_adapter = property(lambda self: "x")

    class ByGetattr(torch.nn.Module):
        def __getattr__(self, name):
            return "x" if name == "active_adapter" else super().__getattr__(name)

    class Raises(torch.nn.Module):
        @property
        def active_adapter(self):
            raise AttributeError("not now")

    base.d, base.e, base.f, base.g = ByClass(), ByProperty(), ByGetattr(), Raises()
    for root in (model, base):
        modules = walk_modules(root)
        for names in (NAMES, ("weight",)):
            expected = [m for m in root.modules() if any(hasattr(m, n) for n in names)]
            found = modules_with(modules, names)
            assert [id(m) for m in found] == [id(m) for m in expected] and found
    assert base.f in modules_with(walk_modules(base), NAMES)
    assert base.g not in modules_with(walk_modules(base), NAMES)


def test_parameters_in_the_order_of_parameters():
    base = _model().base_model.model
    base.lm_head.weight = base.model.embed_tokens.weight  # tied: listed once
    expected = [id(p) for p in base.parameters()]
    assert [id(p) for p in walk_parameters(walk_modules(base))] == expected

    class Own(torch.nn.Module):
        def parameters(self, recurse = True):
            return iter(())

    root = Own()
    root.x = torch.nn.Linear(2, 2)
    assert walk_parameters(walk_modules(root)) == []
