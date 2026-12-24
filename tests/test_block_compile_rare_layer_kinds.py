# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Dynamic 4-bit uploads keep a few layers in 16-bit. In a short run those layers stay eager instead of compiling
graphs of their own; the model's main layer kind compiles as before, and a long run compiles every kind."""

import types
import weakref

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.models import _block_compile as M
from unsloth.models import _gc_train_scope


class QuantizedLinear(torch.nn.Linear):
    """Stands for bitsandbytes' Linear4bit: another class with the same forward."""


class MLP(torch.nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.down_proj = linear(8, 8)

    def forward(self, x):
        return self.down_proj(x)


def _layer_class():
    class Layer(torch.nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.mlp = MLP(linear)

        def forward(self, hidden_states, **kwargs):
            return (hidden_states + self.mlp(hidden_states),)

    Layer.forward.__module__ = "unsloth.models.llama"  # Unsloth's own layer forward
    return Layer


class State:
    def __init__(self, max_steps):
        self.max_steps, self.global_step = max_steps, 0


class Trainer:
    def __init__(
        self,
        max_steps,
        micro = 4,
    ):
        self.state = State(max_steps)
        self.args = types.SimpleNamespace(gradient_accumulation_steps = micro)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)  # CI sets it for the whole run
    real = torch.compile
    monkeypatch.setattr(
        torch,
        "compile",
        lambda fn = None, options = None, backend = None, **kw: real(fn, backend = "eager", **kw),
    )

    def train(
        trainer,
        rare = 1,
        common = 12,
        then = None,
    ):
        torch._dynamo.reset()
        torch._dynamo.utils.counters.clear()
        cls = _layer_class()
        layers = [cls(QuantizedLinear) for _ in range(common)] + [
            cls(torch.nn.Linear) for _ in range(rare)
        ]
        M._wrap(cls, dict(M._COMPILE_OPTIONS))
        M._set_block_peers(layers)
        for current in (trainer,) if then is None else (trainer, then):
            active = [] if current is None else [weakref.ref(current)]
            monkeypatch.setattr(_gc_train_scope, "_ACTIVE_TRAINERS", active)
            x = torch.randn(2, 4, 8, requires_grad = True)
            for _ in range(2):
                hidden = x
                for layer in layers:
                    hidden = layer(hidden)[0]
                hidden.sum().backward()
            expected = x.detach()
            for layer in layers:
                expected = expected + layer.mlp(expected)
            torch.testing.assert_close(hidden.detach(), expected)
        train.eager = sum(
            layer.__dict__["_unsloth_block_counted"][1] == "skipped" for layer in layers
        )
        return torch._dynamo.utils.counters["stats"].get("unique_graphs", 0)

    yield train
    torch._dynamo.reset()


def test_short_run_compiles_only_the_main_layer_kind(run):
    assert run(Trainer(60)) == 1


def test_long_run_compiles_every_kind(run):
    assert run(Trainer(5000)) == 2


def test_unknown_length_compiles_every_kind(run):
    assert run(None) == 2
    assert run(Trainer(0)) == 2


def test_kill_switch(run, monkeypatch):
    monkeypatch.setattr(M, "_RARE_KIND_MIN_CALLS", 0)
    assert run(Trainer(60)) == 2


def test_larger_groups_win_their_compile_back_sooner(run):
    assert run(Trainer(200), rare = 2) == 1  # 2 layers x 200 steps x 4 micro-batches < 2000
    assert run(Trainer(200), rare = 3) == 2


def test_a_group_that_is_not_small_compiles(run):
    """Gemma 2 alternates two attention types: half the model must not stay eager."""
    assert run(Trainer(10), rare = 6, common = 6) == 2
    assert run.eager == 0


def test_each_train_call_decides_again(run):
    assert run(Trainer(60), then = Trainer(5000)) == 2
    assert run.eager == 0
    # Graphs an earlier run already compiled stay in use.
    assert run(Trainer(5000), then = Trainer(60)) == 2
    assert run.eager == 0
    assert run(Trainer(60), then = Trainer(60)) == 1
    assert run.eager == 1


def test_transformers_layers_compile_every_kind(run, monkeypatch):
    make = _layer_class

    def stock():
        cls = make()
        cls.forward.__module__ = "transformers.models.gemma3.modeling_gemma3"
        return cls

    monkeypatch.setitem(globals(), "_layer_class", stock)
    assert run(Trainer(60)) == 2
