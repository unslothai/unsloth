# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Eager host embedding lookup (offload_embedding): a repetitive batch copies each distinct row to the GPU once
and expands it there. Output, hook-visible output and input gradients match the per-token lookup; diverse
batches, small batches, trainable tables and CPU destinations keep the per-token path."""

import ast
import os

import pytest
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VISION = os.path.join(HERE, "unsloth", "models", "vision.py")

try:
    from unsloth_zoo.offloaded_embedding import offloaded_embedding as _zoo_op  # noqa: F401
except Exception:
    _zoo_op = None

pytestmark = pytest.mark.skipif(
    _zoo_op is None, reason = "unsloth_zoo without the shared offloaded_embedding op"
)
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


def _install():
    src = open(VISION, encoding = "utf-8").read()
    ns = {"torch": torch}
    wanted = {
        "_is_scaled_word_embedding_forward",
        "_head_weight_no_decode",
        "_install_offload_embedding_hooks",
    }
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(ast.get_source_segment(src, node), ns)
    return ns["_install_offload_embedding_hooks"]


install = _install()


def _setup(
    device,
    dim = 1024,
    dtype = torch.float32,
    trainable = False,
):
    torch.manual_seed(0)
    emb = nn.Embedding(4096, dim, dtype = dtype)
    emb.weight.requires_grad_(trainable)
    ref = nn.Embedding(4096, dim, dtype = dtype)
    ref.load_state_dict(emb.state_dict())
    head = nn.Linear(dim, 8, bias = False, device = device)
    install(emb, head, torch.device(device))
    return emb, ref.to(device)


def _count_unique(monkeypatch):
    calls = []
    real = torch.unique

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(torch, "unique", spy)
    return calls


def test_cpu_destination_keeps_the_per_token_lookup(monkeypatch):
    emb, ref = _setup("cpu")
    calls = _count_unique(monkeypatch)
    ids = torch.randint(0, 16, (4, 2048))
    assert torch.equal(emb(ids), ref(ids))
    assert not calls


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("id_dtype", [torch.int64, torch.int32])
def test_repetitive_batch_matches_and_engages(monkeypatch, dtype, id_dtype):
    emb, ref = _setup("cuda", dtype = dtype)
    calls = _count_unique(monkeypatch)
    seen = []
    emb.register_forward_hook(lambda m, a, out: seen.append((out.device.type, tuple(out.shape))))
    ids = torch.randint(0, 64, (2, 3000), dtype = id_dtype)
    got = emb(ids.cuda())
    assert calls, "compact lookup did not run"
    assert got.device.type == "cuda" and got.is_contiguous()
    assert torch.equal(got, ref(ids.cuda().long()))
    assert seen == [("cuda", (2, 3000, 1024))]


@needs_cuda
def test_input_gradients_flow_like_the_per_token_lookup(monkeypatch):
    emb, ref = _setup("cuda")
    # enable_input_require_grads: a forward hook that marks the output as requiring grad.
    emb.register_forward_hook(lambda m, a, out: out.requires_grad_(True))
    ref.register_forward_hook(lambda m, a, out: out.requires_grad_(True))
    ids = torch.randint(0, 64, (2, 3000)).cuda()
    a, b = emb(ids), ref(ids)
    (a * 3).sum().backward()
    assert a.grad_fn is None and a.requires_grad and torch.equal(a, b)


@needs_cuda
@pytest.mark.parametrize(
    "case",
    ["diverse", "small", "trainable"],
)
def test_declined_batches_keep_the_per_token_lookup(monkeypatch, case):
    emb, ref = _setup("cuda", trainable = case == "trainable")
    if case == "diverse":
        ids = torch.randperm(4096)[:3000].view(1, 3000)
    elif case == "small":
        ids = torch.randint(0, 4, (1, 512))
    else:
        ids = torch.randint(0, 64, (2, 3000))
    calls = _count_unique(monkeypatch)
    got = emb(ids.cuda())
    assert torch.equal(got.detach(), ref(ids.cuda()).detach())
    if case != "diverse":
        assert not calls
