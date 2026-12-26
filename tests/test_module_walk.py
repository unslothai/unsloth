# SPDX-License-Identifier: AGPL-3.0-only
"""walk_modules(): the same list as model.modules() after every way a module tree can change, and no walk when it did not."""

import copy
import gc
import types
import weakref

import pytest
import torch
from torch import nn

import unsloth  # noqa: F401
from unsloth import _module_walk
from unsloth._module_walk import walk_modules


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
    "setattr": lambda m: setattr(m.layers[1], "proj", nn.Linear(4, 4)),
    "wrap": lambda m: setattr(m.layers[2], "proj", nn.Sequential(m.layers[2].proj)),
    "child of a leaf": lambda m: m.head.add_module("extra", nn.Identity()),
    "delattr": lambda m: delattr(m.layers[0], "act"),
    "dict write": lambda m: m.layers[1]._modules.__setitem__("proj", nn.Identity()),
    "dict pop": lambda m: m._modules.pop("tied"),
    "set to None": lambda m: m._modules.__setitem__("head", None),
    "new dict": lambda m: m.layers[0].__dict__.__setitem__("_modules", {"only": nn.Identity()}),
    "append": lambda m: m.layers.append(Block()),
    "reorder": lambda m: m._modules.update(layers = m._modules.pop("layers")),
}


@pytest.mark.parametrize("name", CHANGES)
def test_changed_trees_are_walked_again(name):
    model = Net()
    assert same(model) and same(model)
    CHANGES[name](model)
    assert same(model) and same(model)


def test_an_unchanged_tree_is_not_walked_again(monkeypatch):
    model = Net()
    walk_modules(model)
    calls = []
    original = nn.Module.named_modules
    monkeypatch.setattr(
        nn.Module, "named_modules", lambda self, *a, **k: calls.append(1) or original(self, *a, **k)
    )
    first = walk_modules(model)
    assert not calls
    first.clear()  # the caller's own list
    assert len(walk_modules(model)) == len(list(original(model)))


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
    assert id(model) not in _module_walk._WALKS


def test_no_module_is_kept_alive_and_copies_are_separate():
    model = Net()
    walk_modules(model)
    other = copy.deepcopy(model)
    assert same(other) and not set(map(id, walk_modules(other))) & set(map(id, walk_modules(model)))
    ref = weakref.ref(model)
    del model
    gc.collect()
    assert ref() is None
    for _ in range(20):
        assert same(Net())
    assert len(_module_walk._WALKS) <= _module_walk._KEPT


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
