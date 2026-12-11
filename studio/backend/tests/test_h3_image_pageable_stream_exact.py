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


def test_a_wrapper_weight_reports_its_payload_device_and_stays_a_parameter(h3i, monkeypatch):
    """torchao wrappers are swapped whole each way: after the call the weight reports the host again, over host
    payloads, and is still a Parameter (a one-way swap left it reporting the device over CPU payloads)."""
    import torch

    blocks = _blocks(quant = True)
    w = blocks[0].proj.weight
    if h3i._host_snapshot(w) is None or type(w) in (torch.Tensor, torch.nn.Parameter):
        pytest.skip("this torchao gives no wrapper weight")
    import copy

    from core.inference import diffusion_offload_prefetch as op
    from core.inference.diffusion_offload_prefetch import _plain_leaves

    real = op._to_device
    # the wrappers go to "meta" (another device on a CPU host); a plain CPU tensor cannot take a meta .data
    monkeypatch.setattr(
        op,
        "_to_device",
        lambda src, device: real(src, device) if op._inner(src) else copy.deepcopy(src),
    )
    streamer = h3i.ModuleListStreamer(blocks, "meta", 0)
    assert streamer.keeps_parameters
    streamer._onload(blocks[0], ())
    assert blocks[0].proj.weight is w and w.device.type == "meta"
    assert all(x.device.type == "meta" for x in _plain_leaves(w))
    streamer._offload(blocks[0], (), None)
    assert blocks[0].proj.weight is w and w.device.type == "cpu"
    assert all(x.device.type == "cpu" for x in _plain_leaves(w))
    assert isinstance(w, torch.nn.Parameter)
    # an onload whose post-hook never ran: remove points it back too
    streamer._onload(blocks[1], ())
    streamer.remove()
    w1 = blocks[1].proj.weight
    assert w1.device.type == "cpu" and all(x.device.type == "cpu" for x in _plain_leaves(w1))
    assert isinstance(w1, torch.nn.Parameter)
    blocks[1].proj.register_parameter("weight", w1)


def test_a_sparse_buffer_keeps_the_per_call_swap_and_remove_completes(h3i):
    import torch

    blocks = _blocks()
    blocks[1].register_buffer("sparse", torch.eye(4).to_sparse())
    x = torch.randn(2, 37, 256, dtype = torch.bfloat16)
    want = _run(blocks, x)
    streamer = h3i.ModuleListStreamer(blocks, "cpu", 0)
    # a buffer keys no int8 route: the parameters keep their identity
    assert streamer.keeps_parameters
    hosts = {name: host for _o, _k, name, _t, host in streamer._host[id(blocks[1])]}
    assert hosts["sparse"] is None and hosts["weight"] is not None
    assert torch.equal(_run(blocks, x), want)
    streamer.remove()
    assert torch.equal(_run(blocks, x), want)


def test_a_tied_tensor_keeps_the_per_call_swap(h3i, copies):
    """A tensor two streamed blocks share would be pointed back by the first post-hook while the other block may
    still read it (nested calls): it keeps the per-call swap, the untied ones keep their identity."""
    import torch

    blocks = _blocks()
    blocks[2].gain = blocks[1].gain
    blocks[2].proj.bias = blocks[1].proj.bias
    x = torch.randn(2, 37, 256, dtype = torch.bfloat16)
    want = _run(blocks, x)
    streamer = h3i.ModuleListStreamer(blocks, "cpu", 0)
    # a tied parameter: the int8 routes cannot rely on its identity
    assert not streamer.keeps_parameters
    hosts = {name: host for _o, _k, name, _t, host in streamer._host[id(blocks[1])]}
    assert hosts["gain"] is None and hosts["bias"] is None and hosts["weight"] is not None
    assert torch.equal(_run(blocks, x), want)
    streamer.remove()
    assert blocks[2].gain is blocks[1].gain


def test_the_batch_verdict_key_names_the_streamed_int8_gemm(h3i, speed, monkeypatch):
    from core.inference import diffusion_batch_race as race
    from core.inference import diffusion_minimax_h3_image_batch_race as br

    monkeypatch.setattr(race, "load_key", lambda state: "load")
    pipe = types.SimpleNamespace()
    state = types.SimpleNamespace(pipe = pipe)
    setattr(pipe, speed.LEVERS_ATTR, ("h3_strided_attn",))
    off = br.verdict_key(state, 1024, 1024, 6, 2)
    setattr(pipe, speed.LEVERS_ATTR, ("h3_strided_attn", "h3_int8_gemm_streamed"))
    on = br.verdict_key(state, 1024, 1024, 6, 2)
    assert on != off and on.endswith("#i8s")


def test_a_refused_wrapper_swap_takes_the_per_call_swap_with_consistent_devices(h3i, monkeypatch):
    """A weakref on a wrapper weight makes torch refuse the swap: the weight then streams per call (a device copy
    in its slot for the call, the original back after), never one device reported over payloads on another."""
    import copy
    import weakref

    import torch

    from core.inference import diffusion_offload_prefetch as op
    from core.inference.diffusion_offload_prefetch import _plain_leaves

    blocks = _blocks(quant = True)
    w = blocks[0].proj.weight
    if h3i._host_snapshot(w) is None or type(w) in (torch.Tensor, torch.nn.Parameter):
        pytest.skip("this torchao gives no wrapper weight")
    real = op._to_device
    monkeypatch.setattr(
        op,
        "_to_device",
        lambda src, device: real(src, device) if op._inner(src) else copy.deepcopy(src),
    )
    streamer = h3i.ModuleListStreamer(blocks, "meta", 0)
    assert streamer.keeps_parameters
    ref = weakref.ref(w)
    streamer._onload(blocks[0], ())
    live = blocks[0].proj.weight
    assert live is not w and live.device.type == "meta"
    assert all(x.device.type == "meta" for x in _plain_leaves(live))
    assert not streamer.keeps_parameters
    streamer._offload(blocks[0], (), None)
    assert blocks[0].proj.weight is w and w.device.type == "cpu"
    assert all(x.device.type == "cpu" for x in _plain_leaves(w))
    assert ref() is w
    streamer.remove()


def test_the_batch_verdict_key_names_the_pageable_stream(h3i, speed, monkeypatch):
    from core.inference import diffusion_batch_race as race
    from core.inference import diffusion_minimax_h3_image_batch_race as br

    monkeypatch.setattr(race, "load_key", lambda state: "load")
    blocks = _blocks()
    pageable = h3i.ModuleListStreamer(blocks, "cpu", 1)
    pageable._unsloth_role = "transformer"
    pipe = types.SimpleNamespace(_unsloth_h3_streamers = [])
    setattr(pipe, speed.LEVERS_ATTR, ("h3_int8_gemm_streamed",))
    state = types.SimpleNamespace(pipe = pipe)
    pinned = br.verdict_key(state, 1024, 1024, 6, 2)
    pipe._unsloth_h3_streamers = [pageable]
    paged = br.verdict_key(state, 1024, 1024, 6, 2)
    assert pinned.endswith("#i8s") and paged.endswith("#i8s#pg")
    pageable.remove()


def _wrapper_blocks(h3i, monkeypatch):
    import copy

    import torch

    from core.inference import diffusion_offload_prefetch as op

    blocks = _blocks(quant = True)
    w = blocks[0].proj.weight
    if h3i._host_snapshot(w) is None or type(w) in (torch.Tensor, torch.nn.Parameter):
        pytest.skip("this torchao gives no wrapper weight")
    real = op._to_device
    monkeypatch.setattr(
        op,
        "_to_device",
        lambda src, device: real(src, device) if op._inner(src) else copy.deepcopy(src),
    )
    return blocks


def _consistent(t, device):
    from core.inference.diffusion_offload_prefetch import _plain_leaves
    return t.device.type == device and all(x.device.type == device for x in _plain_leaves(t))


def test_a_weakref_taken_mid_forward_leaves_a_consistent_host_weight(h3i, monkeypatch):
    """The upload swap succeeds, then a weakref taken during the call refuses the swap back: the slot gets a host
    wrapper that reports the host (never the device wrapper over host payloads), the weight streams per call from
    then on, and remove() leaves a host weight."""
    import weakref

    blocks = _wrapper_blocks(h3i, monkeypatch)
    w = blocks[0].proj.weight
    streamer = h3i.ModuleListStreamer(blocks, "meta", 0)
    assert streamer.keeps_parameters
    streamer._onload(blocks[0], ())
    assert blocks[0].proj.weight is w and _consistent(w, "meta")
    ref = weakref.ref(w)
    streamer._offload(blocks[0], (), None)
    assert not streamer.keeps_parameters
    assert _consistent(blocks[0].proj.weight, "cpu")
    for _ in range(2):
        streamer._onload(blocks[0], ())
        assert _consistent(blocks[0].proj.weight, "meta")
        streamer._offload(blocks[0], (), None)
        assert _consistent(blocks[0].proj.weight, "cpu")
    streamer._onload(blocks[0], ())
    streamer.remove()
    assert _consistent(blocks[0].proj.weight, "cpu")
    assert ref() is w


@pytest.mark.parametrize("late", [False, True])
def test_a_gemm_linear_that_falls_back_mid_render_gets_its_row_pad_back(
    h3i, speed, monkeypatch, late
):
    """A streamed-GEMM Linear (row pad removed at install) whose weight falls back to the per-call swap at run time
    leaves the GEMM: it is padded again for torchao's stock path, and the batch verdict stops being the pure GEMM
    one. A Linear the GEMM never took keeps its shape."""
    import weakref

    import torch

    from core.inference import diffusion_batch_race as race
    from core.inference import diffusion_int8_gemm as gemm
    from core.inference import diffusion_minimax_h3_image_batch_race as br

    monkeypatch.setattr(race, "load_key", lambda state: "load")
    blocks = _wrapper_blocks(h3i, monkeypatch)
    linear = blocks[0].proj
    linear.__dict__[gemm._REC] = ("v2", None, False, linear.weight, True)
    streamer = h3i.ModuleListStreamer(blocks, "meta", 0)
    streamer._unsloth_role = "transformer"
    pipe = types.SimpleNamespace(_unsloth_h3_streamers = [streamer])
    setattr(pipe, speed.LEVERS_ATTR, ("h3_int8_gemm_streamed",))
    state = types.SimpleNamespace(pipe = pipe)
    before = br.verdict_key(state, 1024, 1024, 6, 2)
    assert before.endswith("#i8s#pg")
    w = linear.weight
    if late:
        streamer._onload(blocks[0], ())
        ref = weakref.ref(w)
        streamer._offload(blocks[0], (), None)
    else:
        ref = weakref.ref(w)
        streamer._onload(blocks[0], ())
        streamer._offload(blocks[0], (), None)
    assert type(blocks[0].proj).__name__ == "H3ImageRowPad" and blocks[0].proj.inner is linear
    assert type(blocks[1].proj).__name__ != "H3ImageRowPad"
    after = br.verdict_key(state, 1024, 1024, 6, 2)
    assert after != before
    streamer.remove()
    assert ref() is w and isinstance(blocks[0].proj.inner.weight, torch.Tensor)
