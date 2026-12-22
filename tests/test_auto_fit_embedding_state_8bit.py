# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The memory planners charge nn.Embedding the state 8-bit AdamW really gives it. Unsloth's own kernel keeps it in
8 bits (own_8bit.embedding_state_8bit); charging 32 bits made auto-fit train Llama-3.2-3B on a 16 GB card with
plain SGD although AdamW stepped inside backward fits. CPU: the CUDA kernel check is stubbed, weights are meta."""

import importlib
from types import SimpleNamespace

import pytest
import torch

G = 2**30
LLAMA_3B = dict(vocab = 128256, hidden = 3072, inter = 8192, layers = 28, kv = 1024)


class _Block(torch.nn.Module):
    def __init__(self, hidden, inter, kv):
        super().__init__()
        L = lambda i, o: torch.nn.Linear(i, o, bias = False)
        self.q, self.k, self.v, self.o = (
            L(hidden, hidden),
            L(hidden, kv),
            L(hidden, kv),
            L(hidden, hidden),
        )
        self.gate, self.up, self.down = L(hidden, inter), L(hidden, inter), L(inter, hidden)


class _Llama(torch.nn.Module):
    def __init__(self, vocab, hidden, inter, layers, kv):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.layers = torch.nn.ModuleList(_Block(hidden, inter, kv) for _ in range(layers))
        self.lm_head = torch.nn.Linear(hidden, vocab, bias = False)
        self.lm_head.weight = self.embed.weight
        self.config = SimpleNamespace(
            hidden_size = hidden, num_hidden_layers = layers, vocab_size = vocab
        )


@pytest.fixture
def planners(monkeypatch):
    own = importlib.import_module("unsloth.optimizers.own_8bit")
    monkeypatch.setattr(own, "_param_on_own_kernel_device", lambda p: True)
    monkeypatch.setattr(own, "_own_kernels_step", lambda device, dtype: True, raising = False)
    monkeypatch.delenv("UNSLOTH_OWN_8BIT_EMBEDDING_STATE", raising = False)
    monkeypatch.delenv("UNSLOTH_OWN_8BIT_OPTIM", raising = False)
    af = importlib.import_module("unsloth.optimizers.auto_fit")
    with torch.device("meta"):
        model = _Llama(**LLAMA_3B).to(torch.bfloat16)
    return af, model


def _trainer(optim = "adamw_8bit", custom = None):
    args = SimpleNamespace(
        optim = optim,
        optim_args = None,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 1,
        max_grad_norm = 1.0,
        max_length = 2048,
    )
    return SimpleNamespace(args = args, optimizer_cls_and_kwargs = custom)


def test_auto_fit_keeps_adamw_where_it_fits(planners, monkeypatch):
    af, model = planners
    weights = sum(p.numel() * 2 for p in model.parameters())
    usable = int(15.5 * G) - weights  # a 16 GB card
    monkeypatch.setattr(af, "_blocker", lambda *a, **k: None)
    monkeypatch.setattr(af, "_usable_bytes", lambda *a, **k: usable)
    tier, message = af._decide(_trainer(), model, "auto", cpu_step = False)
    assert tier == "in_backward", message


def _embedding_bytes(
    af,
    model,
    optim = "adamw_8bit",
    custom = None,
):
    trainer = _trainer(optim, custom)
    with_embedding = af.plan_auto_fit(trainer, model, usable_bytes = 0)["states"]
    n = model.embed.weight.numel()
    others = [p for p in model.parameters() if p is not model.embed.weight]
    cls, options = custom or (None, None)
    args = trainer.args if custom is None else None
    return (
        with_embedding
        - af._state_bytes("" if custom else optim, cls, others, model, args, 1, options)
    ) / n


_AdamW = type("AdamW", (), {"__module__": "bitsandbytes.optim.adamw"})


@pytest.mark.parametrize(
    "optim, custom, bytes_per_weight",
    [
        ("adamw_8bit", None, 2),
        ("adamw_8bit", (_AdamW, {"optim_bits": 8}), 2),
        ("adamw_8bit", (_AdamW, {"optim_bits": 8, "skip_zeros": True}), 8),
        ("adamw_8bit", (_AdamW, {"optim_bits": 8, "is_paged": True}), 0),
        ("lion_8bit", None, 4),
        ("rmsprop_bnb_8bit", None, 4),
        ("ademamix_8bit", None, 12),
    ],
)
def test_embedding_charge_follows_the_optimizer(planners, optim, custom, bytes_per_weight):
    af, model = planners
    assert _embedding_bytes(af, model, optim, custom) == pytest.approx(bytes_per_weight, abs = 0.05)


@pytest.mark.parametrize("env", ["UNSLOTH_OWN_8BIT_EMBEDDING_STATE", "UNSLOTH_OWN_8BIT_OPTIM"])
def test_opt_outs_keep_the_32bit_charge(planners, monkeypatch, env):
    af, model = planners
    monkeypatch.setenv(env, "0")
    assert _embedding_bytes(af, model) == 8


def test_stable_embedding_and_foreign_kernels_keep_the_32bit_charge(planners, monkeypatch):
    af, model = planners
    own = importlib.import_module("unsloth.optimizers.own_8bit")
    model.embed.__class__ = type("StableEmbedding", (torch.nn.Embedding,), {})
    assert _embedding_bytes(af, model) == 8
    model.embed.__class__ = torch.nn.Embedding
    monkeypatch.setattr(own, "_param_on_own_kernel_device", lambda p: False)
    assert _embedding_bytes(af, model) == 8


def test_fsdp2_planner_prices_the_target_device(planners):
    af, model = planners
    perf = importlib.import_module("unsloth.models.fsdp2_perf")
    p = model.embed.weight
    per = lambda device: perf.optimizer_state_bytes(model, "adamw_8bit", device = device)(p)
    assert per("cuda:0") == pytest.approx(2, abs = 0.05)
    assert per("cpu") == 8
