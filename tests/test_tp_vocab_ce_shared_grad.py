# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Vocab-parallel CE chunk: the row sum of exp(logits - m) and the target logit share one dense local gradient,
so backward allocates a single [rows, width] fp32 tile instead of the exp's, the gather's zero filled one and
their sum."""

import os
import sys

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402

ROWS, HIDDEN, VOCAB = 24, 16, 512


class _DenseTiles(TorchDispatchMode):
    """Counts fresh [ROWS, VOCAB] fp32 outputs of out of place ops."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        if (
            not func._schema.is_mutable
            and func._schema.name.split("::")[-1] not in ("view", "expand", "alias", "detach")
            and isinstance(out, torch.Tensor)
            and out.dtype == torch.float32
            and tuple(out.shape) == (ROWS, VOCAB)
            and out._base is None
        ):
            self.count += 1
        return out


def _setup(dtype, seed = 0):
    torch.manual_seed(seed)
    head = torch.nn.Linear(HIDDEN, VOCAB, bias = False).to(dtype)
    head.weight.requires_grad_(False)
    head.__dict__["_unsloth_vocab_rows"] = (0, VOCAB, VOCAB)
    x = torch.randn(ROWS, HIDDEN, dtype = dtype, requires_grad = True)
    labels = torch.randint(0, VOCAB, (ROWS,))
    labels[::5] = -100
    return head, x, labels


def _chunk_loss(head, x, labels, softcap, scale):
    with torch.no_grad():
        logits = F.linear(x, head.weight).float()
        if scale:
            logits = logits * scale
        if softcap:
            logits = softcap * torch.tanh(logits / softcap)
        m = logits.amax(-1)
    # One rank: a cached global max skips the collective.
    m, mass, picked, valid = tpn._vocab_ce_chunk(
        head, x, labels, softcap, scale, None, 0, VOCAB, [m]
    )
    return torch.where(valid, m + torch.log(mass) - picked, 0.0).sum()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("softcap,scale", [(0, 0), (3.0, 0.7)])
def test_chunk_matches_fp64_cross_entropy(dtype, softcap, scale):
    head, x, labels = _setup(dtype)
    loss = _chunk_loss(head, x, labels, softcap, scale)
    loss.backward()
    x64 = x.detach().double().requires_grad_(True)
    logits = F.linear(x64, head.weight.double())
    if scale:
        logits = logits * scale
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    ref = F.cross_entropy(logits, labels, reduction = "sum")
    ref.backward()
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(loss.double(), ref, rtol = tol, atol = tol)
    torch.testing.assert_close(x.grad.double(), x64.grad, rtol = tol, atol = tol)


def test_backward_allocates_one_dense_tile():
    head, x, labels = _setup(torch.float32)
    loss = _chunk_loss(head, x, labels, 0, 0)
    with _DenseTiles() as tiles:
        loss.backward()
    # The logits gradient only: no separate gather gradient or accumulation sum.
    assert tiles.count == 1, tiles.count


def test_retained_graph_backward_repeats_bitwise():
    head, x, labels = _setup(torch.float32)
    loss = _chunk_loss(head, x, labels, 3.0, 0.7)
    loss.backward(retain_graph = True)
    first = x.grad.clone()
    x.grad = None
    loss.backward()
    assert torch.equal(first, x.grad)
