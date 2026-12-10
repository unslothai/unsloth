# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.x STG gate order: Studio's perturbed processor follows ltx-core 1.6 (gates on the attention output only,
blend with the ungated value projection), installs over the stock processor, and the kill switch keeps diffusers'."""

from __future__ import annotations

import copy

import pytest
import torch

from core.inference import video_ltx25_stg_gates as G

ltx2 = pytest.importorskip("diffusers.models.transformers.transformer_ltx2")


class LTX2VideoTransformer3DModel(torch.nn.Module):  # name-matched stand-in for the DiT
    def __init__(self, *mods):
        super().__init__()
        self.mods = torch.nn.ModuleList(mods)


class _Pipe:
    def __init__(self, dit):
        self.transformer = dit


def _attn(gated = True, dtype = torch.float64):
    torch.manual_seed(0)
    a = ltx2.LTX2Attention(
        query_dim = 64,
        heads = 4,
        kv_heads = 4,
        dim_head = 16,
        rope_type = "split",
        apply_gated_attention = gated,
        processor = ltx2.LTX2PerturbedAttnProcessor(),
    )
    with torch.no_grad():
        for p in a.parameters():
            p.copy_(torch.randn_like(p) * 0.3)
        if gated:
            a.to_gate_logits.bias.add_(0.8)
    return a.to(dtype).eval()


def _ltxcore(a, x, mask, all_perturbed):
    """ltx-core 1.6.3 ``Attention.forward`` tail, written out: gates only when attention runs, blend after."""
    v = a.to_v(x)
    if all_perturbed:
        return a.to_out[0](v)
    ref = copy.deepcopy(a)
    ref.set_processor(ltx2.LTX2AudioVideoAttnProcessor())
    out = ref(
        x
    )  # gated attention through to_out (to_out[0] is affine, so the blend commutes past it)
    if mask is None:
        return out
    bias = a.to_out[0].bias
    return (out - bias) * mask + (a.to_out[0](v) - bias) * (1 - mask) + bias


def test_audited_and_installs():
    cls = G.processor_class()
    assert cls is not None and issubclass(cls, ltx2.LTX2PerturbedAttnProcessor)
    a = _attn()
    a._attention_backend_marker = 1
    a.processor._attention_backend = None
    dit = LTX2VideoTransformer3DModel(a)
    assert G.install_ltx2_stg_gates(_Pipe(dit)) == 1
    assert type(a.processor) is cls
    assert G.install_ltx2_stg_gates(_Pipe(dit)) == 1  # idempotent


@pytest.mark.parametrize("gated", [True, False])
def test_matches_ltxcore_formula(gated):
    a = _attn(gated)
    f = copy.deepcopy(a)
    f.set_processor(G.processor_class()())
    x = torch.randn(2, 9, 64, dtype = torch.float64)
    mixed = torch.tensor([1.0, 0.0], dtype = torch.float64).view(2, 1, 1)
    with torch.no_grad():
        for kw, mask, allp in (
            (dict(all_perturbed = True), None, True),
            (dict(perturbation_mask = mixed), mixed, False),
            (dict(perturbation_mask = torch.ones_like(mixed)), None, False),
            (dict(), None, False),
        ):
            got = f(x, **kw)
            want = _ltxcore(a, x, mask, allp)
            assert torch.allclose(got, want, rtol = 1e-10, atol = 1e-12), kw
            stock = a(x, **kw)
            if gated and (allp or mask is not None):
                assert (
                    stock - got
                ).norm() / got.norm() > 1e-2  # diffusers gates the value pass-through
            else:
                assert torch.equal(stock, got)


def test_kill_switch(monkeypatch):
    monkeypatch.setenv(G.STG_GATES_ENV, "0")
    a = _attn()
    assert G.install_ltx2_stg_gates(_Pipe(LTX2VideoTransformer3DModel(a))) == 0
    assert type(a.processor) is ltx2.LTX2PerturbedAttnProcessor


def test_unaudited_stock_left_alone(monkeypatch):
    a = _attn()
    monkeypatch.setattr(G, "processor_class", lambda: None)
    assert G.install_ltx2_stg_gates(_Pipe(LTX2VideoTransformer3DModel(a))) == 0
    assert type(a.processor) is ltx2.LTX2PerturbedAttnProcessor
