# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image's pageable DiT streamer (pins off, or a host the pin budget declines) keeps each streamed
tensor's identity, as the pinned prefetch streamer does, so the int8 routes keyed on a Linear's own weight (the
streamed int8 GEMM, shared Q / K / V quant, fused SwiGLU) engage on both and the two render the same bytes. It used
to swap in a new Parameter per call, which kept the GEMM off and rendered different images (LPIPS 0.10-0.23)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


@pytest.fixture(scope = "module")
def h3i():
    pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    from core.inference import diffusion_minimax_h3_image

    return diffusion_minimax_h3_image


@pytest.fixture(scope = "module")
def speed():
    from core.inference import diffusion_minimax_h3_image_speed
    return diffusion_minimax_h3_image_speed


def _blocks(n = 3, quant = False):
    import torch

    torch.manual_seed(0)

    def block():
        b = torch.nn.Module()
        b.proj = torch.nn.Linear(256, 256, bias = True)
        b.register_buffer("gain", torch.rand(256) + 0.5)
        b.forward = lambda x, _b = b: _b.proj(x) * _b.gain
        return b.to(torch.bfloat16)

    blocks = torch.nn.ModuleList([block() for _ in range(n)])
    if quant:
        pytest.importorskip("torchao")
        from torchao.quantization import quantize_

        from core.inference.diffusion_transformer_quant import _make_quant_config

        quantize_(blocks, _make_quant_config("int8"), filter_fn = lambda m, fqn: fqn.endswith("proj"))
    return blocks


def _run(blocks, x):
    import torch
    with torch.no_grad():
        for b in blocks:
            x = b(x)
    return x


@pytest.fixture
def copies(monkeypatch):
    """A CPU stand-in for the host-to-device copy: a fresh copy each call, so pointing at it is observable."""
    import copy

    from core.inference import diffusion_offload_prefetch as op

    monkeypatch.setattr(op, "_to_device", lambda src, device: copy.deepcopy(src))


def _ptrs(t):
    from core.inference.diffusion_offload_prefetch import _plain_leaves
    return [x.data_ptr() for x in _plain_leaves(t)]


@pytest.mark.parametrize("quant", [False, True])
def test_the_pageable_streamer_keeps_every_tensor_object(h3i, copies, quant):
    import torch

    blocks = _blocks(quant = quant)
    x = torch.randn(2, 37, 256, dtype = torch.bfloat16)
    want = _run(blocks, x)
    before = {id(b): (b.proj.weight, b.proj.bias, b.gain) for b in blocks}
    host = {id(b): [_ptrs(t) for t in before[id(b)]] for b in blocks}
    streamer = h3i.ModuleListStreamer(blocks, "cpu", 1)
    assert streamer.streamed == 2 and streamer.keeps_parameters
    seen = {}
    for b in blocks:
        b.register_forward_pre_hook(
            lambda m, a: seen.__setitem__(
                id(m),
                (
                    (m.proj.weight, m.proj.bias, m.gain),
                    [_ptrs(t) for t in (m.proj.weight, m.proj.bias, m.gain)],
                ),
            )
        )
    got = _run(blocks, x)
    assert torch.equal(got, want)
    for i, b in enumerate(blocks):
        during, ptrs = seen[id(b)]
        # the same objects the Linear's int8 routes recorded, reading the copy while the block runs
        assert all(t is u for t, u in zip(during, before[id(b)]))
        assert (ptrs != host[id(b)]) == (i >= 1)
        # and the host data again after it
        assert all(t is u for t, u in zip((b.proj.weight, b.proj.bias, b.gain), before[id(b)]))
        assert [_ptrs(t) for t in before[id(b)]] == host[id(b)]
    streamer.remove()
    assert torch.equal(_run(blocks, x), want)


def test_the_pageable_dit_streamer_takes_the_streamed_int8_gemm_route(h3i, speed):
    blocks = _blocks()
    streamer = h3i.ModuleListStreamer(blocks, "cpu", 1)
    streamer._unsloth_role = "transformer"
    pipe = types.SimpleNamespace(_unsloth_h3_streamers = [streamer])
    keeps = speed._dit_streamer_keeps_parameters(pipe)
    assert keeps
    assert speed.int8_gemm_route("stream", keeps_parameters = keeps) == "streamed"
    streamer.remove()


def test_a_tensor_that_cannot_be_rewrapped_keeps_the_old_swap_and_the_stock_route(
    h3i, speed, monkeypatch
):
    import torch

    blocks = _blocks()
    x = torch.randn(2, 37, 256, dtype = torch.bfloat16)
    want = _run(blocks, x)
    monkeypatch.setattr(h3i, "_host_snapshot", lambda t: None)
    streamer = h3i.ModuleListStreamer(blocks, "cpu", 1)
    streamer._unsloth_role = "transformer"
    assert not streamer.keeps_parameters
    assert not speed._dit_streamer_keeps_parameters(
        types.SimpleNamespace(_unsloth_h3_streamers = [streamer])
    )
    assert torch.equal(_run(blocks, x), want)
    streamer.remove()
    assert torch.equal(_run(blocks, x), want)


@pytest.mark.parametrize("quant", [False, True])
def test_remove_points_a_block_left_mid_forward_back_at_its_host_data(h3i, copies, quant):
    import torch

    blocks = _blocks(quant = quant)
    x = torch.randn(2, 37, 256, dtype = torch.bfloat16)
    want = _run(blocks, x)
    streamer = h3i.ModuleListStreamer(blocks, "cpu", 0)
    entries = streamer._host[id(blocks[0])]
    # an onload whose forward raised: the post-hook never ran
    streamer._onload(blocks[0], (x,))
    assert all(h3i._leaves_off(tensor, host) for *_k, tensor, host in entries)
    objects = [e[3] for e in entries]
    streamer.remove()
    for (_o, _k, _n, tensor, host), same in zip(entries, objects):
        assert tensor is same and not h3i._leaves_off(tensor, host)
    assert torch.equal(_run(blocks, x), want)
