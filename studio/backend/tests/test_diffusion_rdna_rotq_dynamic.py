# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The RDNA W8A8 ops under dynamic-shape compiles. A FLUX.3 klein int8 edit on gfx1151 (torch 2.11 ROCm) recompiled
the joint block dynamic in its sizes, and Inductor called the rotate + quant op on
``reinterpret_tensor(buf, ((3072*s31 + 3072*s87) // s1, s1))`` with ``s1`` never bound: NameError on every generation.
The callers reshaped the activation to ``[rows, K]`` around the ops. Both ops now take ``[..., K]`` as it is and
flatten inside, so no reshape with a width symbol sits between the graph's buffer and the op. CPU, the ops' stock
maths (the Triton launches are not what broke)."""

from __future__ import annotations


import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_native_quant as nq
import core.inference.diffusion_native_w8a8_rdna as rdna


@pytest.fixture
def cpu_ops(monkeypatch):
    ops = rdna._ops()
    if ops is None:
        pytest.skip(
            reason = "torch.library.custom_op unavailable (torch < 2.4): the ops are not registered"
        )
    # the FX graph cache keys a custom op by name, not its fake impl: a graph cached by an older fake would be served
    import torch._inductor.config as inductor_config

    monkeypatch.setattr(inductor_config, "fx_graph_cache", False)
    monkeypatch.setattr(
        rdna,
        "_STATE",
        {"devices": {}, "on": {}, "broken": "cpu test", "rotq": ops.rotq, "mm": ops.mm},
    )
    torch._dynamo.reset()
    yield ops
    torch._dynamo.reset()


K, N = 512, 48


def _weights(seed = 0):
    g = torch.Generator().manual_seed(seed)
    wq = torch.randint(-127, 128, (N, K), generator = g, dtype = torch.int8)
    ws = torch.rand(N, generator = g) * 1e-2 + 1e-4
    return wq, ws, torch.randn(N, generator = g)


def _edit_block(enc, hs, span, temb, wq, ws, bias):
    """The span joint block's shape flow: [text, image, reference] tokens of one width-K activation, then the
    shared rotate + quant and one GEMM, as ``_rdna_shared`` calls them."""
    n_cond = span.shape[0]
    n_image = hs.shape[1] - n_cond
    shift, scale = temb.chunk(2, -1)
    image, cond = torch.split(hs, [n_image, n_cond], 1)
    comb = torch.cat([enc, torch.cat([(1 + scale) * image + shift, cond], 1)], 1)
    xq, xs = rdna.rotq(comb, 256)
    return rdna.w8a8_mm(xq, xs, wq, ws, bias, comb.dtype)


def _args(
    text,
    image,
    ref,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(1, text, K, generator = g),
        torch.randn(1, image + ref, K, generator = g),
        torch.empty(ref, 0),
        torch.randn(1, 1, 2 * K, generator = g),
    ) + _weights(seed)


def test_layer_hands_the_ops_the_activation_unreshaped(monkeypatch):
    """NativeWeightOnlyLinear's RDNA forward passes [..., K] straight to the ops and returns their [..., N]."""
    seen = []

    def rotq(x, group):
        seen.append(("rotq", tuple(x.shape)))
        return rdna.reference_rotq(x, group)

    def mm(xq, xs, wq, ws, bias, out_dtype):
        seen.append(("mm", tuple(xq.shape), tuple(xs.shape)))
        return rdna.reference_mm(xq, xs, wq, ws, bias, out_dtype)

    monkeypatch.setattr(
        rdna, "_STATE", {"devices": {}, "on": {}, "broken": None, "rotq": rotq, "mm": mm}
    )
    lin = torch.nn.Linear(K, N, dtype = torch.float32)
    layer = nq.native_linear_class()(lin, "int8", act_int8 = True, rot_group = 256)
    x = torch.randn(2, 7, K)
    out = layer._forward_rdna(x)
    assert seen == [("rotq", (2, 7, K)), ("mm", (2, 7, K), (2, 7, 1))]
    assert out.shape == (2, 7, N)
    # the same numbers as the flat [rows, K] path
    q, s = rdna.reference_rotq(x.reshape(-1, K), 256)
    flat = rdna.reference_mm(
        q, s, layer.weight_q, layer.weight_scale.view(torch.float32), layer.bias, x.dtype
    )
    assert torch.equal(out, flat.view(2, 7, N))


def test_shared_quant_hands_the_ops_the_activation_unreshaped(monkeypatch):
    from core.inference import diffusion_int8_gemm as gemm

    seen = []

    def rotq(x, group):
        seen.append(tuple(x.shape))
        return rdna.reference_rotq(x, group)

    monkeypatch.setattr(
        rdna,
        "_STATE",
        {"devices": {}, "on": {}, "broken": None, "rotq": rotq, "mm": rdna.reference_mm},
    )
    cls = nq.native_linear_class()
    layers = [cls(torch.nn.Linear(K, N), "int8", act_int8 = True, rot_group = 256) for _ in range(2)]
    monkeypatch.setattr(gemm, "rdna_native_rotated", lambda m: True)
    monkeypatch.setattr(gemm, "_hooked", lambda m: False)
    for m in layers:
        monkeypatch.setattr(m, "_rdna_on", lambda x: True)
    x = torch.randn(1, 9, K)
    outs = gemm._rdna_shared(x, tuple(layers))
    assert seen == [(1, 9, K)]
    assert [tuple(o.shape) for o in outs] == [(1, 9, N), (1, 9, N)]


def test_ops_take_any_leading_shape(cpu_ops):
    wq, ws, bias = _weights()
    x = torch.randn(2, 3, 5, K)
    q, s = cpu_ops.rotq(x, 256)
    assert q.shape == (2, 3, 5, K) and s.shape == (2, 3, 5, 1)
    rq, rs = rdna.reference_rotq(x.reshape(-1, K), 256)
    assert torch.equal(q.reshape(-1, K), rq) and torch.equal(s.reshape(-1, 1), rs)
    out = cpu_ops.mm(q, s, wq, ws, bias, torch.float32)
    assert out.shape == (2, 3, 5, N)
    assert torch.equal(
        out.reshape(-1, N), rdna.reference_mm_stock(rq, rs, wq, ws, bias, torch.float32)
    )
    # 2-D stays 2-D (the probe calls the ops this way)
    q2, s2 = cpu_ops.rotq(x.reshape(-1, K), 256)
    assert q2.shape == (30, K) and s2.shape == (30, 1)


def test_fake_impls_keep_the_leading_shape(cpu_ops):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty(1, 6, K, dtype = torch.bfloat16)
        q, s = cpu_ops.rotq(x, 256)
        out = cpu_ops.mm(
            q, s, torch.empty(N, K, dtype = torch.int8), torch.empty(N), None, torch.bfloat16
        )
    assert q.shape == (1, 6, K) and q.dtype == torch.int8
    assert s.shape == (1, 6, 1) and s.dtype == torch.float32
    assert out.shape == (1, 6, N) and out.dtype == torch.bfloat16


def test_compiled_op_calls_take_the_graph_buffer(cpu_ops):
    """No floor division by a size symbol and no [rows, K] reshape in either op call of the compiled block."""
    from torch._inductor.utils import run_and_get_code

    _, code = run_and_get_code(
        torch.compile(_edit_block, dynamic = True, fullgraph = True), *_args(8, 24, 24)
    )
    calls = [
        line.strip()
        for src in code
        for line in src.splitlines()
        if ("rdna_rotq_rows.default(" in line or "rdna_w8a8_mm.default(" in line)
        and "assert" not in line
    ]
    assert len(calls) == 2, calls
    for call in calls:
        assert "//" not in call and "reinterpret_tensor" not in call, call


def test_compiled_edit_shapes_match_eager_across_row_counts(cpu_ops):
    compiled = torch.compile(_edit_block, dynamic = True, fullgraph = True)
    # text to image first (one reference token), then edits with references of other lengths, in one graph
    for i, (text, image, ref) in enumerate(((8, 24, 1), (8, 24, 24), (11, 24, 40), (8, 16, 7))):
        args = _args(text, image, ref, seed = i)
        assert torch.equal(compiled(*args), _edit_block(*args)), (text, image, ref)


def test_automatic_dynamic_recompile_matches_eager(cpu_ops):
    compiled = torch.compile(_edit_block, fullgraph = True)  # static first, dynamic on the recompile
    for i, (text, image, ref) in enumerate(((8, 24, 24), (8, 24, 40), (9, 24, 17))):
        args = _args(text, image, ref, seed = i)
        assert torch.equal(compiled(*args), _edit_block(*args)), (text, image, ref)


def test_reference_maths_take_any_leading_shape():
    wq, ws, bias = _weights(3)
    x = torch.randn(1, 4, K).half()
    q, s = rdna.reference_rotq(x, 256)
    rq, rs = rdna.reference_rotq(x.reshape(-1, K), 256)
    assert (
        q.shape == (1, 4, K)
        and torch.equal(q.reshape(-1, K), rq)
        and torch.equal(s.reshape(-1, 1), rs)
    )
    for ref in (rdna.reference_mm, rdna.reference_mm_stock):
        out = ref(q, s, wq, ws, bias, torch.float32)
        assert out.shape == (1, 4, N) and torch.equal(
            out.reshape(-1, N), ref(rq, rs, wq, ws, bias, torch.float32)
        )


def test_rotq_codes_are_contiguous_for_a_strided_activation(cpu_ops):
    """Group 0 on a strided activation takes the stock maths, which keep its layout: the op must match its fake."""
    x = torch.randn(K, 2, 4).permute(1, 2, 0)
    q, s = cpu_ops.rotq(x, 0)
    assert q.shape == (2, 4, K) and q.is_contiguous() and s.shape == (2, 4, 1)
    rq, rs = rdna.reference_rotq(x.reshape(-1, K), 0)
    assert torch.equal(q.reshape(-1, K), rq) and torch.equal(s.reshape(-1, 1), rs)
    torch.library.opcheck(cpu_ops.rotq, (x, 0), test_utils = ("test_faketensor",))


def test_gemm_refuses_an_activation_of_another_width():
    """The layer no longer reshapes to its in_features first, so the GEMM itself checks the width."""
    wq, ws, bias = _weights()
    xq = torch.zeros(4, 2 * K, dtype = torch.int8)
    with pytest.raises(ValueError, match = "activation width 1024 != weight width 512"):
        rdna._mm_launch(xq, torch.ones(4, 1), wq, ws, bias, torch.float32)
