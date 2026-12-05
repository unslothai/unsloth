"""Mixed MoE expert placement under block compile: each layer's checkpoint recompute must run the
compiled entry its forward ran (#21369). CPU, Dynamo + aot_eager."""

import copy
import importlib.util
import os
import pickle
import sys

import pytest

torch = pytest.importorskip("torch")
from torch import nn
from torch.utils.checkpoint import checkpoint

_PATH = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_block_compile.py")


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for key in ("UNSLOTH_BLOCK_MOE", "UNSLOTH_BLOCK_COMPILE"):
        monkeypatch.delenv(key, raising = False)
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _load():
    spec = importlib.util.spec_from_file_location("_ublock_moe_placement", _PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class ToyExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(16, 16) * 0.1)

    def forward(self, x):
        return torch.relu(x @ self.w) * 1.5


class ToyMoeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(16, 16)
        self.experts = ToyExperts()
        self.shared = nn.Linear(16, 16)

    def forward(self, x):
        return self.experts(torch.sigmoid(self.gate(x))) + torch.tanh(self.shared(x))


class ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre = nn.Linear(16, 16)
        self.mlp = ToyMoeBlock()

    def forward(self, x):
        return x + self.mlp(torch.sin(self.pre(x))) * 0.5


def _move_out(M, monkeypatch, layer):
    monkeypatch.setenv("UNSLOTH_BLOCK_MOE", "outside")
    M._experts_outside(layer)
    monkeypatch.delenv("UNSLOTH_BLOCK_MOE")


def _train(layers, lengths = (8, 8, 11, 13)):
    compiled = torch.compile(ToyLayer.forward, backend = "aot_eager")
    for n in lengths:
        x = torch.randn(1, n, 16, requires_grad = True)
        h = x
        for layer in layers:
            h = checkpoint(lambda t, layer = layer: compiled(layer, t), h, use_reentrant = False)
        h.sum().backward()


def test_outside_layer_gets_its_own_block_class(monkeypatch):
    M = _load()
    torch.manual_seed(0)
    inside, outside, outside2 = ToyLayer(), ToyLayer(), ToyLayer()
    _move_out(M, monkeypatch, outside)
    _move_out(M, monkeypatch, outside2)
    assert type(inside.mlp) is ToyMoeBlock
    sub = type(outside.mlp)
    assert sub is not ToyMoeBlock and issubclass(sub, ToyMoeBlock)
    assert sub.__name__ == "ToyMoeBlock"
    assert type(outside2.mlp) is sub  # one subclass per block class
    assert outside.mlp.experts._unsloth_block_outside
    # The experts and the layer keep their classes; parameters are untouched.
    assert type(outside.mlp.experts) is ToyExperts and type(outside) is ToyLayer
    assert list(outside.state_dict()) == list(inside.state_dict())
    # Idempotent: a second decision (gradient checkpointing toggled) does not stack subclasses.
    outside.__dict__["_unsloth_block_moe_done"] = False
    _move_out(M, monkeypatch, outside)
    assert type(outside.mlp) is sub


def test_outside_block_pickles_and_copies(monkeypatch):
    M = _load()
    torch.manual_seed(0)
    layer = ToyLayer()
    _move_out(M, monkeypatch, layer)
    clone = copy.deepcopy(layer.mlp)
    assert type(clone) is type(layer.mlp)
    # torch.compiler.disable's wrapper is not picklable: pickle the block's own state.
    del layer.mlp.experts.__dict__["forward"]
    restored = pickle.loads(pickle.dumps(layer.mlp))
    assert type(restored) is type(layer.mlp)
    x = torch.randn(2, 16)
    torch.testing.assert_close(restored(x), layer.mlp(x))


def test_experts_directly_under_layer_leave_the_layer_class(monkeypatch):
    M = _load()

    class FlatLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = ToyExperts()

        def forward(self, x):
            return self.experts(x)

    layer = FlatLayer()
    _move_out(M, monkeypatch, layer)
    assert type(layer) is FlatLayer
    assert layer.experts._unsloth_block_outside


def test_mixed_placement_recompute_matches_forward(monkeypatch):
    """Layer 0 keeps its experts in the graph, layer 1 runs them outside. A new sequence length
    recompiles; layer 1's newer entry stops at the MoE block call, and layer 0's recompute must not
    take it (it would save other tensors than layer 0's forward: CheckpointError)."""
    M = _load()
    torch.manual_seed(0)
    layers = [ToyLayer(), ToyLayer()]
    _move_out(M, monkeypatch, layers[1])
    _train(layers)
    for layer in layers:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


def test_mixed_placement_without_split_class_is_the_bug(monkeypatch):
    """Control: the same run with the placement hidden from the guards raises the CheckpointError."""
    M = _load()
    monkeypatch.setattr(M, "_mark_outside_block", lambda layer, experts: None)
    torch.manual_seed(0)
    layers = [ToyLayer(), ToyLayer()]
    _move_out(M, monkeypatch, layers[1])
    assert type(layers[1].mlp) is ToyMoeBlock
    with pytest.raises(Exception, match = "different metadata|CheckpointError"):
        _train(layers)
