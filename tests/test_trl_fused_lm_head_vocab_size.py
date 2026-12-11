# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""_UnslothFusedLinearHead against TRL's newer kernel slot, which takes a trailing ``vocab_size`` (None for ordinary
heads, the unpadded vocabulary for padded heads) and applies it in forward and backward. CPU only: the adapter is lifted
from rl.py via ast, the zoo kernel is a fake; the real TRL kernel runs when the importable TRL has the slot."""

from __future__ import annotations

import ast
import inspect
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

RL_SOURCE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, "unsloth", "models", "rl.py"
)
OUTPUTS = ("log_probs", "entropy")


def _classes():
    src = open(RL_SOURCE_PATH, encoding = "utf-8").read()
    ns = {"torch": torch, "inspect": inspect, "sys": sys, "os": os}
    for node in ast.parse(src).body:
        if isinstance(node, ast.ClassDef) and node.name in (
            "_UnslothFusedLinearHead",
            "_ApplyOnInputDevice",
        ):
            exec(compile(ast.Module([node], []), RL_SOURCE_PATH, "exec"), ns)
    return ns["_UnslothFusedLinearHead"], ns["_ApplyOnInputDevice"]


def _fake_kernel():
    calls = []

    def forward(
        ctx,
        hidden,
        weight,
        bias,
        targets,
        temperature,
        chunk_size,
        final_logit_softcapping = None,
        logit_scale = 1.0,
        outputs = (),
        support_ids = None,
        score_ids = None,
        vocab_size = None,
    ):
        pass

    def apply(*args):
        calls.append(args)
        return ("trl",) * 6

    kernel = types.SimpleNamespace(forward = staticmethod(forward), apply = apply)
    kernel.__module__ = "fake_trl_utils"
    return kernel, calls


@pytest.fixture
def fake_zoo(monkeypatch):
    calls = []

    def fused_linear_logprobs(hidden, weight, targets, **kwargs):
        calls.append(kwargs)
        log_probs = torch.zeros(hidden.shape[0])
        return (log_probs, torch.ones(hidden.shape[0])) if kwargs["return_entropy"] else log_probs

    fl = types.ModuleType("unsloth_zoo.fused_losses.fused_linear")
    fl.fused_linear_logprobs = fused_linear_logprobs
    fl.fused_linear_rows = lambda *a: 1
    losses = types.ModuleType("unsloth_zoo.fused_losses")
    losses.fused_linear = fl
    zoo = types.ModuleType("unsloth_zoo")
    zoo.fused_losses = losses
    monkeypatch.setitem(sys.modules, "unsloth_zoo", zoo)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.fused_losses", losses)
    monkeypatch.setitem(sys.modules, "unsloth_zoo.fused_losses.fused_linear", fl)
    monkeypatch.delenv("UNSLOTH_FUSED_LINEAR", raising = False)
    return calls


def _args():
    hidden = torch.randn(4, 8)
    weight = torch.randn(16, 8)
    targets = torch.randint(0, 10, (4,))
    return [hidden, weight, None, targets, 1.0, 1 << 20, None, 1.0, OUTPUTS]


@pytest.mark.parametrize("wrapped", [False, True])
def test_unbounded_twelve_argument_call_keeps_the_zoo_route(fake_zoo, wrapped):
    adapter, on_input_device = _classes()
    kernel, trl_calls = _fake_kernel()
    head = adapter(kernel)
    if wrapped:
        head = on_input_device(head)
    out = head.apply(*_args(), None, None, None)
    assert len(out) == 6 and out[-1] is None
    assert len(fake_zoo) == 1 and not trl_calls


@pytest.mark.parametrize("wrapped", [False, True])
def test_vocab_bound_goes_to_trl_with_every_argument(fake_zoo, wrapped):
    adapter, on_input_device = _classes()
    kernel, trl_calls = _fake_kernel()
    head = adapter(kernel)
    if wrapped:
        head = on_input_device(head)
    args = _args()
    support = torch.zeros(4, 2, dtype = torch.long)
    assert head.apply(*args, None, None, 10) == ("trl",) * 6
    assert head.apply(*args, support, None, 10) == ("trl",) * 6
    assert not fake_zoo
    first, second = trl_calls
    assert len(first) == 12 and first[:9] == tuple(args)
    assert first[9] is None and first[10] is None and first[11] == 10
    assert second[9] is support and second[11] == 10


def test_older_eleven_argument_caller_still_works(fake_zoo):
    adapter, _ = _classes()
    kernel, trl_calls = _fake_kernel()
    out = adapter(kernel).apply(*_args(), None, None)
    assert len(out) == 6 and len(fake_zoo) == 1 and not trl_calls


def _real_kernel():
    trl_utils = pytest.importorskip("trl.trainer.utils")
    kernel = getattr(trl_utils, "_ChunkedLogProbFunction", None)
    if kernel is None:
        pytest.skip(reason = "this TRL has no fused LM head")
    while "function" in getattr(kernel, "__dict__", {}):
        kernel = kernel.function
    if "vocab_size" not in inspect.signature(kernel.forward).parameters:
        pytest.skip(reason = "this TRL's kernel predates the trailing vocab_size argument")
    return trl_utils, kernel


@pytest.mark.parametrize("vocab_size", [None, 10])
@pytest.mark.parametrize("wrapped", [False, True])
def test_real_trl_kernel_matches_the_sliced_dense_oracle(monkeypatch, vocab_size, wrapped):
    _, kernel = _real_kernel()
    # No zoo kernel: the unbounded call falls back to TRL too, so both bounds are checked against the oracle.
    monkeypatch.setitem(sys.modules, "unsloth_zoo.fused_losses.fused_linear", None)
    adapter, on_input_device = _classes()
    head = adapter(kernel)
    if wrapped:
        head = on_input_device(head)
    torch.manual_seed(0)
    V, H, N = 16, 8, 6
    hidden = torch.randn(N, H, dtype = torch.float64, requires_grad = True)
    weight = torch.randn(V, H, dtype = torch.float64, requires_grad = True)
    bias = torch.randn(V, dtype = torch.float64, requires_grad = True)
    limit = V if vocab_size is None else vocab_size
    targets = torch.randint(0, limit, (N,))
    out = head.apply(
        hidden, weight, bias, targets, 1.0, 1 << 20, None, 1.0, OUTPUTS, None, None, vocab_size
    )
    log_probs = out[0]
    upstream = torch.randn(N, dtype = torch.float64)
    (log_probs * upstream).sum().backward()
    got = (hidden.grad.clone(), weight.grad.clone(), bias.grad.clone())
    for t in (hidden, weight, bias):
        t.grad = None
    logits = hidden @ weight[:limit].t() + bias[:limit]
    want = logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
    (want * upstream).sum().backward()
    # TRL's kernel returns fp32 log-probabilities and accumulates its gradients in fp32.
    torch.testing.assert_close(log_probs.detach().double(), want.detach(), rtol = 1e-5, atol = 1e-6)
    for g, t in zip(got, (hidden, weight, bias)):
        torch.testing.assert_close(g.double(), t.grad, rtol = 1e-5, atol = 1e-6)
    if vocab_size is not None:
        assert not got[1][vocab_size:].any() and not got[2][vocab_size:].any()


@pytest.mark.parametrize("unpadded", [None, 20])
def test_real_trl_fused_head_with_vocab_bound_runs_through_the_adapter(monkeypatch, unpadded):
    trl_utils, kernel = _real_kernel()
    from transformers import LlamaConfig, LlamaForCausalLM

    monkeypatch.setitem(sys.modules, "unsloth_zoo.fused_losses.fused_linear", None)
    adapter, _ = _classes()
    monkeypatch.setattr(trl_utils, "_ChunkedLogProbFunction", adapter(kernel))
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 32,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    if unpadded is not None:
        config.unpadded_vocab_size = unpadded
    model = LlamaForCausalLM(config)
    ids = torch.tensor([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6]])
    with torch.no_grad():
        logits = model(input_ids = ids).logits[:, :-1].float()
    if unpadded is not None:
        logits = logits[..., :unpadded]
    want = logits.log_softmax(-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    trl_utils.add_fused_lm_head(model, outputs = ("log_probs",))
    out = model(input_ids = ids, labels = ids, fused_lm_head = True)
    torch.testing.assert_close(out.log_probs, want, rtol = 1e-5, atol = 1e-5)
