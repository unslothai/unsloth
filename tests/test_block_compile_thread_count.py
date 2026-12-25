# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Dynamo guards on torch.get_num_threads(). A DataLoader with workers changes the count autograd's CUDA thread starts
with, so the recompute of a checkpointed layer compiled a second graph for every kind of layer."""

import importlib.util
import os
import sys
import threading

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


def _in_a_new_thread(fn):
    out = []
    thread = threading.Thread(target = lambda: out.append(fn()))
    thread.start()
    thread.join()
    return out[0]


@pytest.mark.parametrize("use_reentrant", [False, True])
@pytest.mark.parametrize("other_thread_sets", [None, 1])
def test_recompute_reuses_the_graphs_of_the_forward(monkeypatch, use_reentrant, other_thread_sets):
    from torch._dynamo.testing import CompileCounter

    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "0")
    M = _load()
    counter, real_compile = CompileCounter(), torch.compile
    monkeypatch.setattr(
        torch, "compile", lambda fn, **kwargs: real_compile(fn, backend = counter, fullgraph = False)
    )

    class ThreadDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, **kwargs):
            return hidden_states + self.up(hidden_states).tanh()

    M._wrap(ThreadDecoderLayer, {})
    layers = [ThreadDecoderLayer().train() for _ in range(3)]
    before = torch.get_num_threads()
    torch._dynamo.reset()
    try:
        torch.set_num_threads(3)
        if other_thread_sets is not None:
            # What torch.utils.data's pin-memory thread does first.
            _in_a_new_thread(lambda: torch.set_num_threads(other_thread_sets))
        gradients = []
        for mode in (M._OFF, M._FULL):
            for layer in layers:
                layer.__dict__["_unsloth_block_mode"] = mode
            h = x = torch.arange(16.0).view(2, 8).div(16).requires_grad_()
            for layer in layers:
                h = checkpoint(layer, h, use_reentrant = use_reentrant)
            graphs = counter.frame_count
            wanted = [x, *(p for layer in layers for p in layer.parameters())]

            def backward():
                # Stands for autograd's CUDA thread, which starts at the first backward.
                h.sum().backward()
                return torch.get_num_threads()

            threads = _in_a_new_thread(backward)
            gradients.append([p.grad.clone() for p in wanted])
            for p in wanted:
                p.grad = None
        assert graphs > 0
        assert counter.frame_count == graphs, "the recompute compiled graphs of its own"
        assert threads == torch.get_num_threads() == 3
        torch.testing.assert_close(gradients[1], gradients[0])
    finally:
        torch.set_num_threads(before)
        torch._dynamo.reset()
