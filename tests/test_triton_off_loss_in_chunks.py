# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Without Triton the loss copied all logits to float32 at once (16 GiB for 16384 rows of Gemma's vocabulary) and ran
out of memory. Where that does not fit it now takes a few rows at a time, with the same losses and gradients to the last
bit; where it fits nothing changes."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_iter

import unsloth  # noqa: F401
from unsloth import _triton_off as off


def _whole(
    logits,
    labels,
    logit_softcapping = 0,
    logit_scaling = 0,
):
    x = logits.float()
    if logit_scaling:
        x = logit_scaling * x
    if logit_softcapping:
        x = logit_softcapping * torch.tanh(x / logit_softcapping)
    return F.cross_entropy(x, labels, ignore_index = -100, reduction = "none")


def _batch(rows, vocab, dtype):
    generator = torch.Generator().manual_seed(0)
    logits = (torch.randn(rows, vocab, generator = generator) * 8).to(dtype)
    labels = torch.randint(0, vocab, (rows,), generator = generator)
    labels[::5] = -100
    return logits, labels


@pytest.fixture
def chunks(monkeypatch):
    """Steps of the given number of values, as on a card whose memory is nearly full."""

    def use(values):
        monkeypatch.setattr(off, "_whole_loss_fits", lambda logits: False, raising = False)
        monkeypatch.setattr(off, "_LOSS_STEP", values, raising = False)

    return use


class _Largest(TorchDispatchMode):
    """Bytes of the largest tensor any operation returned."""

    bytes = 0

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        for value in tree_iter(out):
            if isinstance(value, torch.Tensor):
                self.bytes = max(self.bytes, value.numel() * value.element_size())
        return out


@pytest.mark.parametrize("settings", [(0, 0), (30.0, 0), (0, 0.5), (30.0, 0.5)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_losses_and_gradients_are_those_of_all_rows_at_once(chunks, dtype, settings):
    chunks(7 * 1000)  # 7 rows a step, the last one shorter
    logits, labels = _batch(45, 1000, dtype)
    weight = torch.linspace(0.1, 2, 45)
    results = []
    for loss_of in (_whole, off.CrossEntropyLoss.apply):
        x = logits.clone().requires_grad_(True)
        loss = loss_of(x, labels, *settings)
        loss.backward(weight)
        results.append((loss.detach(), x.grad))
    (want, want_grad), (got, got_grad) = results
    assert got.dtype == torch.float32 and torch.equal(got, want)
    assert got_grad.dtype == dtype and torch.equal(got_grad, want_grad)
    assert not got_grad[labels == -100].any()


def test_no_copy_of_all_logits_in_float32(chunks):
    chunks(8 * 1000)
    logits, labels = _batch(400, 1000, torch.float16)
    logits.requires_grad_(True)
    with _Largest() as seen:
        off.CrossEntropyLoss.apply(logits, labels).sum().backward()
    # The gradient itself, in float16. Whole, the float32 copies are twice that.
    assert seen.bytes == 400 * 1000 * 2
    with _Largest() as seen, torch.no_grad():
        off.CrossEntropyLoss.apply(logits, labels)
    assert seen.bytes <= 8 * 1000 * 4


def test_a_second_backward_gives_the_same_gradient(chunks):
    chunks(100)
    logits, labels = _batch(6, 100, torch.float32)
    x = logits.requires_grad_(True)
    loss = off.CrossEntropyLoss.apply(x, labels).sum()
    first = torch.autograd.grad(loss, x, retain_graph = True)[0]
    assert torch.equal(torch.autograd.grad(loss, x)[0], first)


@pytest.mark.parametrize("free, cached, fits", [(16, 0, True), (10, 6, True), (10, 5, False)])
def test_the_faster_whole_loss_stays_where_it_fits(monkeypatch, free, cached, fits):
    values = off._LOSS_STEP + 1
    logits = SimpleNamespace(device = SimpleNamespace(type = "cuda"), numel = lambda: values)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free * values, 0))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: (cached + 3) * values)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 3 * values)
    assert off._whole_loss_fits(logits) is fits
    logits.numel = lambda: off._LOSS_STEP
    assert off._whole_loss_fits(logits)
