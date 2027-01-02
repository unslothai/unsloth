# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A model split over two cards: the decode buffers of a layer are only written from that layer's card."""

import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models._decode_graphs as G
from real_accelerator import has_real_cuda

ROWS, HEADS, WIDTH = 2, 4, 8


class _InPlaceCopies(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.devices = []

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        if func.overloadpacket is torch.ops.aten.copy_:
            self.devices.append((args[0].device.type, args[1].device.type))
        return func(*args, **(kwargs or {}))


def _prefill(length, device):
    shape = (ROWS, HEADS, length, WIDTH)
    return torch.randn(shape, device = device), torch.randn(shape, device = device)


def _alloc(attn, kv, device):
    G.alloc_decode_buffers(
        attn, *kv, ROWS, HEADS, HEADS, WIDTH, HEADS * WIDTH, kv[0].dtype, torch.device(device), 16
    )


def _attn():
    return types.SimpleNamespace(config = types.SimpleNamespace(model_type = "llama"))


@pytest.mark.parametrize("layer, prefill", [("meta", "cpu"), ("cpu", "cpu")])
def test_buffers_are_written_from_the_layers_own_card(layer, prefill, monkeypatch):
    # "meta" stands for the second card: accelerate hands the prefill's cache back on the first one.
    monkeypatch.setattr(G, "ENABLED", True)
    attn = _attn()
    # New buffers, then kept ones. One token is a contiguous copy, which fails without peer access too.
    for length in (1, 5, 7):
        with _InPlaceCopies() as copies:
            _alloc(attn, _prefill(length, prefill), layer)
        # One copy each for K and V: one card pays nothing for the split.
        assert copies.devices == [(layer, layer)] * 2


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda() or torch.cuda.device_count() < 2, reason = "two cards")
def test_prefill_of_the_first_card_reaches_the_second(monkeypatch):
    monkeypatch.setattr(G, "ENABLED", True)
    attn = _attn()
    for length in (1, 5, 7):
        kv = _prefill(length, "cuda:0")
        _alloc(attn, kv, "cuda:1")
        for got, want in zip((attn.paged_attention_K, attn.paged_attention_V), kv):
            assert got.device.index == 1
            assert torch.equal(got[:length].permute(1, 2, 0, 3).cpu(), want.cpu())
