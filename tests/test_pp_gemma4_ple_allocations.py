# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Gemma 4 per-layer inputs under pipeline parallel: the stage lookup and the later-stage projection each build one
full-size slab, with values and gradients equal to the model's own functions. CPU only, no process group."""

import os
import sys
import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _tiny_mm as tiny  # noqa: E402
import test_pp_vlm_text_only_gloo as vlm  # noqa: E402

pytest.importorskip("transformers.models.gemma4")

ppn = vlm.ppn
LAYERS = 6
WIDTH = 8


class _SlabCount(TorchDispatchMode):
    """Counts op outputs holding at least `numel` elements in fresh storage (views and in-place ops excluded)."""

    def __init__(self, numel):
        super().__init__()
        self.numel, self.ops = numel, []

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        inputs = [
            a
            for a in torch.utils._pytree.tree_leaves((args, kwargs))
            if isinstance(a, torch.Tensor)
        ]
        for t in torch.utils._pytree.tree_leaves(out):
            if not isinstance(t, torch.Tensor) or t.numel() < self.numel:
                continue
            ptr = t.untyped_storage().data_ptr()
            if any(a.untyped_storage().data_ptr() == ptr for a in inputs):
                continue
            self.ops.append(str(func))
        return out


def _decoder():
    return tiny.build("gemma4_e2b", layers = LAYERS, lora = False, causal_lm = True).model


def _ctx(start, end):
    return types.SimpleNamespace(
        active = True,
        is_first = start == 0,
        is_last = end == LAYERS,
        start = start,
        end = end,
        ple = types.SimpleNamespace(layers = LAYERS, width = WIDTH),
        ple_input = None,
        ple_output = None,
    )


def test_table_slice_one_slab_and_values():
    decoder = _decoder()
    ids, _ = tiny.batch()
    owned = [3, 4, 5]
    full = decoder.get_per_layer_inputs(ids, None)
    stub = ppn._PPLayerTableSlice(decoder.embed_tokens_per_layer, owned, LAYERS, WIDTH)
    assert "_pp_owned" not in stub.state_dict()
    with torch.no_grad(), _SlabCount(ids.numel() * LAYERS * WIDTH) as count:
        sliced = stub(ids)
    assert len(count.ops) == 1, count.ops
    assert torch.equal(sliced[:, :, 3:], full[:, :, 3:])
    assert not sliced[:, :, :3].any()


def test_later_stage_projection_one_slab_values_and_grads():
    decoder = _decoder()
    ids, _ = tiny.batch()
    start = 2
    ctx = _ctx(start, 4)
    embeds = decoder.embed_tokens(ids).detach()
    per_layer = decoder.get_per_layer_inputs(ids, None).detach()
    original = decoder.project_per_layer_inputs
    sent = original(embeds, None).detach()[:, :, start:].contiguous()
    assert isinstance(decoder.per_layer_input_scale, float)

    def run(fn):
        received = sent.clone().requires_grad_(True)
        mixed_in = per_layer.clone().requires_grad_(True)
        out = fn(received, mixed_in)
        out.backward(torch.linspace(-1, 1, out.numel()).view_as(out))
        return out.detach(), received.grad, mixed_in.grad

    def stage(received, mixed_in):
        ctx.ple_input = received.flatten(2)
        return ppn._ple_project(ctx, decoder, original, embeds, mixed_in)

    def reference(received, mixed_in):
        head = torch.zeros_like(per_layer[:, :, :start])
        return (torch.cat([head, received], dim = 2) + mixed_in) * decoder.per_layer_input_scale

    got, ref = run(stage), run(reference)
    for a, b in zip(got, ref):
        assert torch.equal(a, b)
    assert ctx.ple_output.shape[2] == LAYERS - ctx.end
    assert torch.equal(
        ctx.ple_output, sent[:, :, ctx.end - start :]
    ), "sent projection must stay unscaled"

    ctx.ple_input = sent.flatten(2)
    with torch.no_grad(), _SlabCount(per_layer.numel()) as count:
        ppn._ple_project(ctx, decoder, original, embeds, per_layer)
    # The padded projection and the sum; the scale is applied in place.
    assert len(count.ops) == 2, count.ops


def test_tensor_scale_keeps_out_of_place_multiply():
    decoder = _decoder()
    ids, _ = tiny.batch()
    ctx = _ctx(2, LAYERS)
    embeds = decoder.embed_tokens(ids).detach()
    per_layer = decoder.get_per_layer_inputs(ids, None).detach()
    original = decoder.project_per_layer_inputs
    ctx.ple_input = original(embeds, None).detach()[:, :, 2:].contiguous().flatten(2)
    expected = ppn._ple_project(ctx, decoder, original, embeds, per_layer)
    decoder.per_layer_input_scale = torch.tensor(decoder.per_layer_input_scale)
    assert torch.equal(ppn._ple_project(ctx, decoder, original, embeds, per_layer), expected)
