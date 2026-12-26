# SPDX-License-Identifier: AGPL-3.0-only
"""walk_modules() lists what model.modules() lists, and a switch between generation and training visits every module
a fixed number of times: a GRPO step makes two of them, on a small model such walks were 5% of the step."""

import types

import pytest
import torch
from torch import nn

import unsloth  # noqa: F401
from unsloth._module_walk import walk_modules


# Walks through all modules of a LoRA model per call.
FOR_INFERENCE = 1
FOR_TRAINING = 4


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.act = nn.Sequential(nn.ReLU(), nn.Identity())
        self.none = None


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(Block() for _ in range(3))
        self.tied = self.layers[0].proj
        self.head = nn.Linear(4, 4)


def same(model):
    a, b = walk_modules(model), list(model.modules())
    return len(a) == len(b) and all(x is y for x, y in zip(a, b))


CHANGES = {
    "none": lambda m: None,
    "setattr": lambda m: setattr(m.layers[1], "proj", nn.Linear(4, 4)),
    "wrap": lambda m: setattr(m.layers[2], "proj", nn.Sequential(m.layers[2].proj)),
    "delattr": lambda m: delattr(m.layers[0], "act"),
    "set to None": lambda m: m._modules.__setitem__("head", None),
    "shared later": lambda m: m.layers[2].add_module("again", m.layers[0].act),
    "cycle": lambda m: m.layers[2].add_module("root", m),
    "plain dict": lambda m: m.layers[0].__dict__.__setitem__("_modules", {"only": nn.Identity()}),
    "append": lambda m: m.layers.append(Block()),
}


@pytest.mark.parametrize("name", CHANGES)
def test_the_order_of_modules(name):
    model = Net()
    assert same(model)
    CHANGES[name](model)
    assert same(model)


def test_own_traversals_are_kept():
    class Own(nn.Linear):
        def named_modules(
            self,
            memo = None,
            prefix = "",
            remove_duplicate = True,
        ):
            yield prefix, self
            yield prefix + ".hidden", hidden

    hidden = nn.Identity()
    model = Net()
    model.head = Own(4, 4)
    assert hidden in walk_modules(model) and same(model)


class Counted(dict):
    """The children of one module: each walk through the model, of any kind, reads them once."""

    reads = 0

    def _read(self, values):
        type(self).reads += 1
        return values

    def values(self):
        return self._read(super().values())

    def items(self):
        return self._read(super().items())


@pytest.fixture
def lora_model():
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = peft.get_peft_model(
        transformers.LlamaForCausalLM(config), peft.LoraConfig(target_modules = ["q_proj", "v_proj"])
    )
    layer = model.base_model.model.model.layers[0].self_attn
    layer.__dict__["_modules"] = Counted(layer._modules)
    return model


def walks(call, *args):
    Counted.reads = 0
    call(*args)
    print(f"{getattr(call, '__qualname__', call)}: {Counted.reads} walks")
    return Counted.reads


TOO_MANY = "more walks through all modules than before. Every GRPO step pays for them: ask several questions of one list from walk_modules()."


@pytest.mark.parametrize("loader", ["FastLlamaModel", "FastBaseModel"])
def test_a_switch_walks_the_model_a_fixed_number_of_times(loader, lora_model):
    # The loaders for a graphics card, also on a host without one: FastLanguageModel is the CPU backend's there.
    from unsloth.models import llama, vision

    fast = getattr(llama if loader == "FastLlamaModel" else vision, loader)
    fast.for_inference(lora_model), fast.for_training(lora_model)
    assert 0 < walks(fast.for_inference, lora_model) <= FOR_INFERENCE, TOO_MANY
    assert 0 < walks(fast.for_training, lora_model) <= FOR_TRAINING, TOO_MANY


def test_keeping_the_decode_graphs_takes_one_walk(lora_model, monkeypatch):
    from unsloth.models import _decode_graphs as graphs

    held = graphs._held
    monkeypatch.setenv("UNSLOTH_DECODE_GRAPHS_KEEP_FOR_TRAINING", "1")
    monkeypatch.setattr(graphs, "_held", lambda *a: (held(*a)[0], torch.device("cuda", 0)))
    vmm = types.SimpleNamespace(
        buffer_of = lambda t: None, in_use = lambda t: False, sleep = lambda t: None
    )
    monkeypatch.setattr(graphs, "_vmm_module", lambda: vmm)
    lora_model.__dict__["_unsloth_decode_graphs"] = types.SimpleNamespace(graphs = {1: 1})
    assert walks(graphs.release_for_training, lora_model) == 1, TOO_MANY
    assert lora_model.__dict__[graphs.KEEP_CASTS] is True  # they were kept


def test_accelerate_finds_compiled_regions_as_before():
    other = pytest.importorskip("accelerate.utils.other")
    from unsloth import import_fixes

    if not import_fixes.fix_accelerate_compiled_region_walks():
        pytest.skip("this accelerate has no has_compiled_regions")
    found = other.has_compiled_regions
    model = Net()
    assert found(model) is False and found(nn.Identity()) is False
    model.layers[1].proj = torch.compile(model.layers[1].proj)
    assert found(model) is True is found.__wrapped__(model)


def test_quant_ident_reads_every_public_tensor():
    from unsloth.models._decode_graphs import _ident, _quant_ident

    t = [torch.zeros(2 + i) for i in range(6)]
    inner = types.SimpleNamespace(absmax = t[2], code = t[3], offset = None, state2 = None)
    state = types.SimpleNamespace(
        absmax = t[0],
        shape = torch.Size([4, 4]),
        code = t[1],
        dtype = torch.float16,
        blocksize = 64,
        quant_type = "nf4",
        offset = torch.tensor(1.0),
        state2 = inner,
        more = [t[4], (t[5],)],
        _plan = torch.zeros(1),
    )
    assert _quant_ident(state) == tuple(
        map(_ident, (t[0], t[1], state.offset, t[2], t[3], t[4], t[5]))
    )
    bare = types.SimpleNamespace(kind = "x")
    assert _quant_ident(bare) == id(bare)
