# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A non-reentrant checkpoint compares what a layer's recompute saves with what its forward saved. The recompute has to
run the graph the forward ran, or stock where the forward ran stock: anything else ends in a CheckpointError."""

import functools
import importlib.util
import os
import sys

import pytest
import torch
from torch.utils.checkpoint import checkpoint

_MODELS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models"
)


def _load():
    # By file path: importing the unsloth package needs an accelerator.
    spec = importlib.util.spec_from_file_location(
        "_u_block_compile", os.path.join(_MODELS, "_block_compile.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def blocks(monkeypatch):
    """(module, runs): `runs` lists (graph number, in backward) for every compiled call."""
    from torch._dynamo.backends.registry import lookup_backend

    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "0")
    module = _load()  # before torch.compile is replaced: it reads the signature
    partition, real_compile = lookup_backend("aot_eager_decomp_partition"), torch.compile
    graphs, runs = [0], []

    def backend(gm, example_inputs, **kwargs):
        graphs[0] += 1
        number, compiled = graphs[0], partition(gm, example_inputs)

        def run(*args):
            runs.append((number, torch._C._current_graph_task_id() != -1))
            return compiled(*args)

        return run

    def compile(
        fn = None,
        options = None,
        backend = backend,
        **kwargs,
    ):
        return real_compile(fn, backend = backend, **kwargs)

    monkeypatch.setattr(torch, "compile", compile)
    torch._dynamo.reset()
    yield module, runs
    torch._dynamo.reset()


def _set_limit(M, monkeypatch, limit):
    monkeypatch.setenv("UNSLOTH_BLOCK_COMPILE_RECOMPILE_LIMIT", str(limit))
    if (
        not M._ISOLATE_RECOMPILES
    ):  # torch 2.12 and older: Dynamo's own setting, for all of the process
        config = torch._dynamo.config
        name = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
        monkeypatch.setattr(config, name, limit)


def _gradients(layers, x):
    h = x = x.clone().requires_grad_()
    for layer in layers:
        h = checkpoint(layer, h, use_reentrant = False)
    return torch.autograd.grad(
        h.pow(2).sum(), [x, *(p for l in layers for p in l.parameters() if p.requires_grad)]
    )


def _check(M, layers, x):
    blocks = [getattr(layer, "layer", layer) for layer in layers]
    for block in blocks:
        block.__dict__["_unsloth_block_mode"] = M._OFF
    want = _gradients(layers, x)
    for block in blocks:
        block.__dict__["_unsloth_block_mode"] = M._FULL
    got = _gradients(layers, x)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("recompute_differs", [False, True])
@pytest.mark.parametrize("limit", [1, 2, 3, 4, 6])
def test_recompile_limit_reached_between_a_forward_and_its_recompute(
    blocks, monkeypatch, limit, recompute_differs
):
    """The forward ran compiled, the recompute needed a graph of its own, was refused at the limit and ran stock."""
    M, runs = blocks
    _set_limit(M, monkeypatch, limit)
    if not M._torch_supported():
        pytest.skip("blocks are not compiled on this torch")

    class TagDecoderLayer(torch.nn.Module):
        def __init__(self, tag):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(16))
            self.up, self.down = torch.nn.Linear(16, 32), torch.nn.Linear(32, 16)
            self.tag = str(tag)  # a str is compiled as a constant: one graph per value

        def forward(self, hidden_states, **kwargs):
            x = hidden_states * torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim = True) + 1e-6)
            return hidden_states + self.down(torch.nn.functional.gelu(self.up(x * self.scale))) * (
                1 + int(self.tag)
            )

    M._wrap(TagDecoderLayer, {})
    layers = [TagDecoderLayer(tag).double() for tag in range(4)]

    class Differs(torch.nn.Module):
        """The same layer; in backward it carries another string of the same value, so its graph does not fit."""

        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, x):
            tag = self.layer.tag
            if recompute_differs and torch._C._current_graph_task_id() != -1:
                self.layer.tag = " " + tag
            try:
                return self.layer(x)
            finally:
                self.layer.tag = tag

    for step in range(3):
        x = torch.randn(1, 7, 16, dtype = torch.float64)
        runs.clear()
        _check(M, [Differs(layer.train()) for layer in layers], x)
        # Layers above the limit run stock in both passes, the others compiled in both.
        compiled = min(limit, len(layers))
        assert len([1 for _, backward in runs if backward]) == compiled
        assert len({number for number, backward in runs if not backward}) == compiled


@torch.compiler.disable
def _exchange(x):
    # As the row exchange of expert parallel: Dynamo cannot compile it, so it compiles the layer in pieces.
    return x * 1.0


def _decorated(forward):
    # As transformers 5.27 wraps every forward: all of them share this one code object.
    @functools.wraps(forward)
    def wrapped(*args, **kwargs):
        return forward(*args, **kwargs)

    return wrapped


@pytest.mark.parametrize("nested", [False, True, "decorated"])
@pytest.mark.parametrize("differs", ["", "first", "last", "first last"])
@pytest.mark.parametrize("limit", [1, 2, 3, 6])
def test_every_piece_of_a_split_layer_follows_its_forward(
    blocks, monkeypatch, limit, differs, nested
):
    """Each piece has its own code, limit and graphs: a later one can be refused while the first one runs compiled."""
    M, runs = blocks
    _set_limit(M, monkeypatch, limit)
    if not M._torch_supported():
        pytest.skip("blocks are not compiled on this torch")

    class Mlp(torch.nn.Module):
        def __init__(self, tag):
            super().__init__()
            self.up, self.down = torch.nn.Linear(16, 32), torch.nn.Linear(32, 16)
            self.first = self.last = str(tag)

        def forward(self, x):
            x = torch.nn.functional.gelu(self.up(x)) * (1 + int(self.first))
            x = _exchange(x)
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + 1e-6)
            return self.down(torch.sigmoid(x)) * (1 + int(self.last))

    class PieceDecoderLayer(Mlp):
        def __init__(self, tag):
            super().__init__(tag)
            self.mlp = Mlp(tag) if nested else None

        def forward(self, hidden_states, **kwargs):
            x = hidden_states * torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim = True) + 1e-6)
            if nested:
                x = x + self.mlp(x).tanh()
            return hidden_states + super().forward(x)

    if nested == "decorated":
        for cls in (Mlp, PieceDecoderLayer):
            cls.forward = _decorated(cls.forward)
    M._wrap(PieceDecoderLayer, {})
    layers = [PieceDecoderLayer(tag).double().train() for tag in range(4)]

    class Differs(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, x):
            parts = [m for m in (self.layer, self.layer.mlp) if m is not None]
            before = [(m.first, m.last) for m in parts]
            if torch._C._current_graph_task_id() != -1:
                for m in parts:
                    m.first = " " + m.first if "first" in differs else m.first
                    m.last = " " + m.last if "last" in differs else m.last
            try:
                return self.layer(x)
            finally:
                for m, (m.first, m.last) in zip(parts, before):
                    pass

    for step in range(3):
        x = torch.randn(1, 7, 16, dtype = torch.float64)
        runs.clear()
        _check(M, [Differs(layer) for layer in layers], x)
        assert runs


def test_limit_reached_in_a_recompute_warns_and_a_reset_compiles_again(blocks, monkeypatch, capsys):
    M, runs = blocks
    _set_limit(M, monkeypatch, 1)
    if not M._torch_supported():
        pytest.skip("blocks are not compiled on this torch")

    class ResetDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up, self.tag = torch.nn.Linear(16, 16), "1"

        def forward(self, hidden_states, **kwargs):
            return hidden_states + torch.sigmoid(self.up(hidden_states)) * int(self.tag)

    M._wrap(ResetDecoderLayer, {})
    layer = ResetDecoderLayer().double().train()

    def differs(x):
        layer.tag = " 1" if torch._C._current_graph_task_id() != -1 else "1"
        return layer(x)

    x = torch.randn(1, 7, 16, dtype = torch.float64).requires_grad_()
    checkpoint(differs, x, use_reentrant = False).sum().backward()
    assert M.get_block_compile_stats()["ResetDecoderLayer"]["recompile_limit"] == 1
    assert "ResetDecoderLayer block compile hit" in capsys.readouterr().out
    layer.tag = "2"
    runs.clear()
    layer(x)
    assert not runs
    torch.compiler.reset()
    layer(x)
    assert runs


CALLS = {}


@pytest.mark.parametrize("compiled_norm", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_a_hook_that_counts_calls(blocks, monkeypatch, capsys, split, compiled_norm):
    """A Python value that changes at every call gives each call a graph of its own, up to the limit. compiled_norm: the
    layer calls a small compiled function, as Unsloth's norms are, which stays compiled where the layer runs stock."""
    M, runs = blocks
    _set_limit(M, monkeypatch, 6)
    if not M._torch_supported():
        pytest.skip("blocks are not compiled on this torch")

    def norm(x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + 1e-6)

    if compiled_norm:  # saves x alone; stock, it saves what is between too
        norm = torch.compile(norm)

    class HookedDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.Tanh())

        def forward(self, hidden_states, **kwargs):
            x = norm(hidden_states)
            x = x + self.attention(x)
            if split:
                x = norm(_exchange(x))
            return hidden_states + torch.sigmoid(x) * x

    HookedDecoderLayer.forward = _decorated(HookedDecoderLayer.forward)
    M._wrap(HookedDecoderLayer, {})
    layers = [HookedDecoderLayer().double().train() for _ in range(4)]
    CALLS.clear()
    for n, layer in enumerate(layers):
        layer.attention.register_forward_pre_hook(
            lambda *_, n = n: CALLS.__setitem__(n, CALLS.get(n, 0) + 1)
        )
    for step in range(3):
        _check(M, layers, torch.randn(1, 7, 16, dtype = torch.float64))
    assert runs
    if not M.get_block_compile_stats()["HookedDecoderLayer"]["recompile_limit"]:
        pytest.skip("this torch does not compile again when the hook's value changes")  # 2.16
    reason = capsys.readouterr().out.split("did not fit because of")[1]
    # torch < 2.9 also guards on the hook's own `n` and names that first.
    assert "CALLS" in reason or "_forward_pre_hooks" in reason
