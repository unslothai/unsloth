# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Offloaded layers below the lowest trained layer are neither replayed nor fetched in the backward."""

import os
import sys

import pytest
import torch

pytest.importorskip("peft")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_frozen_prefix_skip import _model, _step  # noqa: E402

block_swap = pytest.importorskip("unsloth_zoo.block_swap")
if not hasattr(block_swap.BlockSwap, "end_backward_at"):
    pytest.skip("needs a newer unsloth_zoo", allow_module_level = True)


class _Block:
    """A block whose weights stay where they are; only the scheduler's decisions are real."""

    def __init__(self):
        self.sig, self.home, self.params = "a", None, ()
        self.resident, self.slot, self.pending, self.fetches = True, None, False, 0

    def evict(self):
        self.resident = self.pending = False
        freed, self.slot = self.slot, None
        return freed

    def prefetch(self, slot):
        self.fetches += not self.resident
        self.slot, self.resident = slot, True

    def wait(self):
        pass


def _swap(
    model,
    indices,
    depth = 1,
):
    swap = block_swap.BlockSwap.__new__(block_swap.BlockSwap)
    layers = model.base_model.model.model.layers
    count = len(indices)
    swap.depth, swap.handles, swap.indices, swap.start = depth, [], indices, indices[0]
    swap.total, swap.blocks = len(layers), [_Block() for _ in indices]
    swap.pos = {layer: k for k, layer in enumerate(indices)}
    swap.free = {"a": [object() for _ in range(depth + 1)]}
    swap._input_hooked, swap._forward_task, swap._grew = [False] * count, [-1] * count, False
    swap._step_peak, swap._owner, swap._experts = {}, None, None
    swap._new_slot = lambda sig: object()
    swap._rekey = swap._hook_state = lambda *args: None
    for block in swap.blocks:
        swap._release(block)
    swap._arm(forward = True)
    swap._install_hooks(layers)
    layers._unsloth_block_swap = model._unsloth_block_swap = swap
    return swap


def _run(
    monkeypatch,
    skip,
    indices = (0, 1, 2, 3),
    trained = (3,),
    extra = None,
    steps = 2,
):
    monkeypatch.setenv("UNSLOTH_FROZEN_PREFIX_SKIP", "1" if skip else "0")
    model = _model(list(trained), extra_trainable = extra)
    swap = _swap(model, list(indices))
    for _ in range(steps):
        before = sum(block.fetches for block in swap.blocks)
        loss, grads, calls, flags = _step(model)
        assert all(flags) and not swap._grew and not any(block.pending for block in swap.blocks)
        assert swap.blocks[0].resident  # the next forward starts with it
    assert swap._steps == steps
    return loss, grads, calls, sum(block.fetches for block in swap.blocks) - before


def _same(a, b):
    assert torch.equal(a[0], b[0]) and a[1].keys() == b[1].keys()
    assert all(torch.equal(a[1][name], b[1][name]) for name in a[1])


@pytest.mark.parametrize("indices", [(0, 1, 2, 3), (0, 2, 3), (2, 3)])
def test_the_backward_stops_at_the_lowest_trained_layer(monkeypatch, indices):
    off, on = (_run(monkeypatch, skip, indices, trained = (2, 3)) for skip in (False, True))
    _same(off, on)
    assert off[2] == [2, 2, 2, 2] and on[2] == [1, 1, 2, 2]
    assert on[3] <= off[3]


def test_fewer_fetches(monkeypatch):
    off, on = (_run(monkeypatch, skip) for skip in (False, True))
    _same(off, on)
    assert on[2] == [1, 1, 1, 2]
    assert (off[3], on[3]) == (6, 4)


@pytest.mark.parametrize("case", ["embed_tokens", "all layers"])
def test_a_trained_input_keeps_the_whole_backward(monkeypatch, case):
    args = {"extra": "embed_tokens"} if case == "embed_tokens" else {"trained": (0, 1, 2, 3)}
    off, on = (_run(monkeypatch, skip, **args) for skip in (False, True))
    _same(off, on)
    assert on[2:] == off[2:] and on[2] == [2, 2, 2, 2]


def test_an_older_unsloth_zoo_keeps_the_whole_backward(monkeypatch):
    monkeypatch.delattr(block_swap.BlockSwap, "end_backward_at")
    assert _run(monkeypatch, True)[2] == [2, 2, 2, 2]


@pytest.mark.parametrize("training", [True, False])
def test_a_forward_without_gradients_before_the_backward_keeps_the_cut(monkeypatch, training):
    runs = {}
    ids = torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))
    for skip in (False, True):
        monkeypatch.setenv("UNSLOTH_FROZEN_PREFIX_SKIP", "1" if skip else "0")
        model = _model([2, 3])
        swap = _swap(model, [0, 1, 2, 3])
        for step in (1, 2):  # DPO runs its reference model between the forward and the backward
            before = sum(block.fetches for block in swap.blocks)
            loss = model(input_ids = ids, labels = ids).loss
            cut = swap._backward_cut
            with torch.no_grad():
                model.train(training)(input_ids = ids)
            model.train()
            loss.backward()
            assert cut == (2 if skip else 0) and swap._steps == step and swap.blocks[0].resident
        runs[skip] = sum(block.fetches for block in swap.blocks) - before
        # The next forward chooses again.
        monkeypatch.setenv("UNSLOTH_FROZEN_PREFIX_SKIP", "0")
        model(input_ids = ids)
        assert not swap._backward_cut
    assert runs[True] < runs[False]


def test_the_cut_moves_with_the_trained_layers(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FROZEN_PREFIX_SKIP", "1")
    model = _model([1, 3])
    swap = _swap(model, [0, 1, 2, 3])
    lora = [p for p in model.base_model.model.model.layers[1].parameters() if p.requires_grad]
    ids = torch.zeros(1, 8, dtype = torch.long)
    for trained, cut in ((True, 1), (False, 3), (True, 1)):
        for param in lora:
            param.requires_grad_(trained)
        model(input_ids = ids, labels = ids).loss.backward()
        assert swap._backward_cut == cut
    embeds = model.get_input_embeddings()(ids).detach().requires_grad_()
    model(inputs_embeds = embeds).logits.sum().backward()
    assert not swap._backward_cut and embeds.grad.abs().sum() > 0
    model.gradient_checkpointing_disable()
    model(input_ids = ids, labels = ids)
    model(input_ids = ids, labels = ids).loss.backward()
    assert not swap._backward_cut


@pytest.mark.parametrize("ranks", [1, 2])
def test_several_ranks_keep_the_whole_backward(monkeypatch, ranks):
    if not torch.distributed.is_available():
        pytest.skip("this torch has no torch.distributed")
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *args: ranks)
    assert _run(monkeypatch, True)[2] == ([1, 1, 1, 2] if ranks == 1 else [2, 2, 2, 2])
