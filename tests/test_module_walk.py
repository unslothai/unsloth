# SPDX-License-Identifier: AGPL-3.0-only
"""walk_modules() lists what model.modules() lists, and a switch between generation and training visits every module
a fixed number of times: a GRPO step makes two of them, on a small model such walks were 5% of the step."""

import types

import pytest
import torch
from torch import nn

import unsloth  # noqa: F401
from unsloth._module_walk import walk_modules


# for_inference() + for_training() of a LoRA model.
MOST_WALKS = 100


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


def test_a_switch_visits_each_module_a_fixed_number_of_times():
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    from unsloth import FastLanguageModel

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

    def switch():
        Counted.reads = 0
        FastLanguageModel.for_inference(model)
        FastLanguageModel.for_training(model)
        return Counted.reads

    switch()
    reads = switch()
    print("walks per for_inference + for_training:", reads)
    assert 0 < reads <= MOST_WALKS, (
        f"for_inference + for_training walked the model {reads} times, at most {MOST_WALKS} before. Every GRPO step "
        "pays for them: reuse one list from walk_modules() for several questions."
    )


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
