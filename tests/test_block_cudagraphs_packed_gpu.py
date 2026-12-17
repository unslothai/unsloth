# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Packed rows in the static graph layout on CUDA (sm80+, flash varlen): empty documents and the total
as max_seqlen leave every real row and its gradients bit-identical, prepare_packed_block lays a bucketed
row out statically, and one CUDA graph serves every row with the same buckets."""

import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
ad = pytest.importorskip("unsloth.utils.attention_dispatch")
from real_accelerator import has_real_cuda  # noqa: E402  tests/_shared, on sys.path via tests/conftest.py
from unsloth.utils import packing  # noqa: E402

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not has_real_cuda(), reason = "needs CUDA"),
]

_DIR = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models")


@pytest.fixture(autouse = True)
def _flash():
    if torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("flash varlen needs CUDA sm80+")


def _block_compile():
    spec = importlib.util.spec_from_file_location(
        "_u_bc_packed_gpu", os.path.join(_DIR, "_block_compile.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("window", [None, 5])
@pytest.mark.parametrize("heads", [(4, 2), (16, 8)])
def test_static_layout_probe_passes(window, heads):
    ad._PACKED_STATIC_OK.clear()
    assert ad._packed_static_ok_eager(
        torch.cuda.current_device(),
        torch.bfloat16,
        64,
        heads[0],
        heads[1],
        window,
        ad.active_flash_impl(),
    )


def _layer():
    config = types.SimpleNamespace(num_attention_heads = 4, num_key_value_heads = 2)
    layer = torch.nn.Module()
    layer.self_attn = types.SimpleNamespace(config = config, head_dim = 16, attention_dropout = 0.0)
    return layer.train()


@pytest.mark.parametrize("static", [True, False])
def test_prepare_lays_bucketed_rows_out_statically(monkeypatch, static):
    bc = _block_compile()
    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", bc)
    monkeypatch.setattr(bc, "packed_graph_layout", lambda total: static)
    hidden = torch.zeros(1, 112, 64, dtype = torch.bfloat16, device = "cuda")
    lengths = torch.tensor(
        [60, 40, 12], dtype = torch.int32
    )  # the collator's pad document is the last
    ad._PACKED_BLOCK_PREP[0] = None
    out = ad.prepare_packed_block(_layer(), hidden, {"packed_seq_lengths": lengths})
    cu, carrier = out[packing.PACKED_BLOCK_KWARG]
    if static:
        assert cu.tolist() == [0, 60, 100, 112, 112]  # 3 documents -> a bucket of 4
        assert carrier.shape[0] == 112
        assert ad.packed_row_static(cu)
    else:
        assert cu.tolist() == [0, 60, 100, 112]
        assert carrier.shape[0] == 60
        assert not ad.packed_row_static(cu)


def _attention(Q, K, V, cu, carrier):
    config = ad.AttentionConfig(
        backend = ad.SDPA, n_kv_heads = K.shape[1], n_groups = Q.shape[1] // K.shape[1]
    )
    context = ad.AttentionContext(
        bsz = 1,
        q_len = Q.shape[2],
        kv_seq_len = K.shape[2],
        n_heads = Q.shape[1],
        head_dim = Q.shape[3],
        requires_grad = True,
        seq_info = packing.get_packed_info_from_kwargs(
            {packing.PACKED_BLOCK_KWARG: (cu, carrier)}, Q.device
        ),
        attention_mask = None,
        causal_mask = None,
        sliding_window = None,
    )
    return ad.run_attention(config = config, context = context, Q = Q, K = K, V = V)


def _offsets(lengths):
    out = [0]
    for n in lengths:
        out.append(out[-1] + n)
    return out


def test_one_cuda_graph_serves_rows_with_the_same_buckets_and_matches_the_plain_layout():
    """Rows with different document boundaries but the same total and count bucket replay one graph;
    each output and input gradient equals the plain (unpadded metadata) layout bit for bit."""
    torch._dynamo.reset()
    total, bucket = 128, 8

    def step(Q, K, V, cu, carrier, grad):
        out = _attention(Q, K, V, cu, carrier)
        return out, torch.autograd.grad(out, (Q, K, V), grad)

    compiled = torch.compile(lambda *a: _attention(*a), mode = "reduce-overhead", fullgraph = True)
    from torch._dynamo.utils import counters

    counters.clear()
    for seed, lengths in enumerate(([30, 50, 48], [7, 1, 100, 20], [128], [60, 3, 3, 3, 59])):
        g = torch.Generator(device = "cuda").manual_seed(seed)
        Q = torch.randn(1, 4, total, 64, generator = g, device = "cuda", dtype = torch.bfloat16)
        K, V = (
            torch.randn(1, 2, total, 64, generator = g, device = "cuda", dtype = torch.bfloat16)
            for _ in range(2)
        )
        grad = torch.randn(1, total, 4, 64, generator = g, device = "cuda", dtype = torch.bfloat16)
        plain_cu = torch.tensor(_offsets(lengths), dtype = torch.int32, device = "cuda")
        static_cu = torch.cat([plain_cu, plain_cu[-1:].expand(bucket - len(lengths))])
        plain_carrier = torch.empty(max(max(lengths), 2), dtype = torch.uint8, device = "cuda")
        static_carrier = torch.empty(total, dtype = torch.uint8, device = "cuda")
        leaves = [t.detach().requires_grad_() for t in (Q, K, V)]
        ref, ref_grads = step(*leaves, plain_cu, plain_carrier, grad)
        leaves = [t.detach().requires_grad_() for t in (Q, K, V)]
        out = compiled(*leaves, static_cu, static_carrier)
        grads = torch.autograd.grad(out, leaves, grad)
        assert torch.equal(out, ref), lengths
        for a, b in zip(grads, ref_grads):
            assert torch.equal(a, b), lengths
    assert counters["stats"]["unique_graphs"] == 1, dict(counters["stats"])
