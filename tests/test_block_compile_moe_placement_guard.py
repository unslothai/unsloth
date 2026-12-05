# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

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
    # The CPU CI shards export UNSLOTH_COMPILE_DISABLE=1, which turns block compile off before any layer is seen.
    for key in ("UNSLOTH_BLOCK_MOE", "UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE"):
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


class FlatLayer(nn.Module):
    """Experts held by the layer itself (Gemma4TextDecoderLayer's layout)."""

    def __init__(self):
        super().__init__()
        self.pre = nn.Linear(16, 16)
        self.experts = ToyExperts()
        self.post = nn.Linear(16, 16)

    def forward(self, x):
        h = torch.sin(self.pre(x))
        return x + torch.tanh(self.post(self.experts(h) + h))


class DeepBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = ToyMoeBlock()
        self.out = nn.Linear(16, 16)

    def forward(self, x):
        return self.out(self.inner(x))


class DeepLayer(nn.Module):
    """Experts two modules below the layer."""

    def __init__(self):
        super().__init__()
        self.pre = nn.Linear(16, 16)
        self.mlp = DeepBlock()

    def forward(self, x):
        return x + self.mlp(torch.sin(self.pre(x))) * 0.5


def _move_out(M, monkeypatch, layer):
    monkeypatch.setenv("UNSLOTH_BLOCK_MOE", "outside")
    M._experts_outside(layer)
    monkeypatch.delenv("UNSLOTH_BLOCK_MOE")


def _train(layers, lengths = (8, 8, 11, 13)):
    compiled = torch.compile(type(layers[0]).forward, backend = "aot_eager")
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


def test_flat_and_deep_layouts_split_the_layers_child(monkeypatch):
    M = _load()
    flat = FlatLayer()
    _move_out(M, monkeypatch, flat)
    assert type(flat) is FlatLayer
    assert type(flat.experts) is not ToyExperts and isinstance(flat.experts, ToyExperts)
    assert flat.experts._unsloth_block_outside
    deep = DeepLayer()
    _move_out(M, monkeypatch, deep)
    # The layer's own child is the one its graph breaks at: that one is split.
    assert type(deep.mlp) is not DeepBlock and isinstance(deep.mlp, DeepBlock)
    assert type(deep.mlp.inner) is ToyMoeBlock


@pytest.mark.parametrize("layer_cls", [ToyLayer, FlatLayer, DeepLayer])
def test_mixed_placement_recompute_matches_forward(monkeypatch, layer_cls):
    """Layer 0 keeps its experts in the graph, layer 1 runs them outside. A new sequence length
    recompiles; layer 1's newer entry stops at the call into the child holding the experts, and
    layer 0's recompute must not take it (it would save other tensors than layer 0's forward:
    CheckpointError)."""
    M = _load()
    torch.manual_seed(0)
    layers = [layer_cls(), layer_cls()]
    _move_out(M, monkeypatch, layers[1])
    _train(layers)
    for layer in layers:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())


@pytest.mark.parametrize("layer_cls", [ToyLayer, FlatLayer, DeepLayer])
def test_mixed_placement_without_split_class_is_the_bug(monkeypatch, layer_cls):
    """Control: the same run with the placement hidden from the guards raises the CheckpointError."""
    M = _load()
    monkeypatch.setattr(M, "_mark_outside_block", lambda layer, name: None)
    torch.manual_seed(0)
    layers = [layer_cls(), layer_cls()]
    _move_out(M, monkeypatch, layers[1])
    with pytest.raises(Exception, match = "different metadata|CheckpointError"):
        _train(layers)


def test_outside_class_unpickles_in_a_fresh_interpreter(tmp_path):
    """The subclass is made on first placement; a new process rebuilds it from its name on load."""
    M = _load()
    layer = nn.Linear(4, 4)
    layer.__class__ = M._outside_block_class(nn.Linear)
    blob = tmp_path / "block.pkl"
    blob.write_bytes(pickle.dumps(layer))
    code = (
        "import importlib.util, pickle, sys, torch\n"
        f"spec = importlib.util.spec_from_file_location({M.__name__!r}, {_PATH!r})\n"
        "mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)\n"
        f"m = pickle.loads(open({str(blob)!r}, 'rb').read())\n"
        "assert isinstance(m, torch.nn.Linear) and type(m).__name__ == 'Linear'\n"
        "assert type(m) is mod._outside_block_class(torch.nn.Linear)\n"
        "print('ok')\n"
    )
    import subprocess

    out = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, timeout = 300)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-2000:]


def test_split_raises_the_shared_cache_limit_before_torch_2_13(monkeypatch):
    """torch < 2.13 has one recompile limit per code object, sized 4 per layer kind at install. A
    placement split doubles each kind's entries (a 2-kind hybrid MoE such as Qwen4 hit 8 / 8 on its
    second length and fell back to eager), so the split raises the limit to 8 per kind."""
    transformers = pytest.importorskip("transformers")
    base = transformers.modeling_layers.GradientCheckpointingLayer
    M = _load()
    monkeypatch.setattr(M, "_ISOLATE_RECOMPILES", False)
    monkeypatch.setattr(M, "_torch_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    config = torch._dynamo.config
    name = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
    monkeypatch.setattr(config, name, 8)

    class LinearAttn(nn.Linear):
        pass

    class FullAttn(nn.Linear):
        pass

    class HybridMoeDecoderLayer(base):
        def __init__(self, linear):
            base.__init__(self)
            if linear:
                self.linear_attn = LinearAttn(16, 16)
            else:
                self.self_attn = FullAttn(16, 16)
            self.mlp = ToyMoeBlock()

        def forward(
            self,
            hidden_states,
            attention_mask = None,
        ):
            return hidden_states + self.mlp(hidden_states)

    text = nn.Module()
    text.embed_tokens = nn.Embedding(16, 16)
    text.layers = nn.ModuleList([HybridMoeDecoderLayer(i % 2) for i in range(4)])
    model = nn.Module()
    model.model = text
    assert M.patch_block_compile(model) == ["HybridMoeDecoderLayer"]
    assert getattr(config, name) == 8  # 2 kinds x 4: install keeps the default
    _move_out(M, monkeypatch, text.layers[2])
    assert getattr(config, name) >= 16
    _move_out(M, monkeypatch, text.layers[3])
    assert getattr(config, name) >= 16


@pytest.mark.parametrize("moe", [True, False])
def test_torch_2_12_region_limit_reaches_the_autograd_thread(monkeypatch, moe):
    """torch 2.12 keeps Dynamo config per context: a reentrant checkpoint's recompute on the CUDA autograd thread
    saw the default 8, not the global raise. The region carries its own limit, split-ready for MoE classes."""
    if not hasattr(torch._dynamo.config, "recompile_limit"):
        pytest.skip("per-call recompile_limit needs torch >= 2.12")
    transformers = pytest.importorskip("transformers")
    base = transformers.modeling_layers.GradientCheckpointingLayer
    M = _load()
    monkeypatch.setattr(M, "_ISOLATE_RECOMPILES", False)
    monkeypatch.setattr(M, "_PER_CALL_RECOMPILE_LIMIT", True)
    monkeypatch.setattr(M, "_torch_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    seen = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: seen.append(kwargs) or fn)
    monkeypatch.setattr(torch._dynamo.config, "recompile_limit", 8)

    class LinearAttn(nn.Linear):
        pass

    class FullAttn(nn.Linear):
        pass

    class HybridDecoderLayer(base):
        def __init__(self, linear):
            base.__init__(self)
            if linear:
                self.linear_attn = LinearAttn(16, 16)
            else:
                self.self_attn = FullAttn(16, 16)
            self.mlp = ToyMoeBlock() if moe else nn.Linear(16, 16)

        def forward(
            self,
            hidden_states,
            attention_mask = None,
        ):
            return hidden_states + self.mlp(hidden_states)

    text = nn.Module()
    text.embed_tokens = nn.Embedding(16, 16)
    text.layers = nn.ModuleList([HybridDecoderLayer(i % 2) for i in range(4)])
    model = nn.Module()
    model.model = text
    assert M.patch_block_compile(model) == ["HybridDecoderLayer"]
    assert seen and all(kwargs.get("recompile_limit") == (16 if moe else 8) for kwargs in seen)
