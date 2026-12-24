# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A non-reentrant checkpoint compares what a layer's recompute saves with what its forward saved. The recompute has to
run the graph the forward ran, or stock where the forward ran stock: anything else ends in a CheckpointError."""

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


def _gradients(layers, x):
    h = x = x.clone().requires_grad_()
    for layer in layers:
        h = checkpoint(layer, h, use_reentrant = False)
    return torch.autograd.grad(
        h.pow(2).sum(), [x, *(p for l in layers for p in l.parameters() if p.requires_grad)]
    )


def _check(M, layers, x):
    for layer in layers:
        layer.train().__dict__["_unsloth_block_mode"] = M._OFF
    want = _gradients(layers, x)
    for layer in layers:
        layer.__dict__["_unsloth_block_mode"] = M._FULL
    got = _gradients(layers, x)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("recompute_differs", [False, True])
@pytest.mark.parametrize("limit", [1, 2, 3, 4, 6])
def test_recompile_limit_reached_between_a_forward_and_its_recompute(
    blocks, monkeypatch, limit, recompute_differs
):
    """The forward ran compiled, the recompute needed a graph of its own, was refused at the limit and ran stock."""
    monkeypatch.setenv("UNSLOTH_BLOCK_COMPILE_RECOMPILE_LIMIT", str(limit))
    M, runs = blocks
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

    for layer in layers:
        layer.train()
    for step in range(3):
        x = torch.randn(1, 7, 16, dtype = torch.float64)
        for layer in layers:
            layer.__dict__["_unsloth_block_mode"] = M._OFF
        want = _gradients([Differs(layer) for layer in layers], x)
        for layer in layers:
            layer.__dict__["_unsloth_block_mode"] = M._FULL
        runs.clear()
        got = _gradients([Differs(layer) for layer in layers], x)
        for a, b in zip(got, want):
            torch.testing.assert_close(a, b)
        # Layers above the limit run stock in both passes, the others compiled in both.
        compiled = min(limit, len(layers))
        assert len([1 for _, backward in runs if backward]) == compiled
        assert len({number for number, backward in runs if not backward}) == compiled
