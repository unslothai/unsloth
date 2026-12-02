# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Quantized Linears reading one activation run as one merged Linear (diffusion_merged_quant_linear, wired into the
FLUX.2 / FLUX.3 forwards by diffusion_flux_convrot_fused). The merged outputs must equal the separate Linears bit for
bit; a replaced weight, a hook, a mixed group or the kill switch must keep the stock path."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))


@pytest.fixture()
def env(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("torchao")
    f2 = pytest.importorskip("diffusers.models.transformers.transformer_flux2")
    f3 = pytest.importorskip("diffusers.models.transformers.transformer_flux3")
    from core.inference import diffusion_flux_convrot_fused as fused
    from core.inference import diffusion_merged_quant_linear as mql

    fused.uninstall()
    monkeypatch.delenv(fused.FLUX_CONVROT_FUSED_ENV, raising = False)
    monkeypatch.delenv(mql.MERGED_QUANT_LINEARS_ENV, raising = False)
    yield torch, f2, f3, fused, mql
    fused.uninstall()


def _convrot_int8(torch, module):
    """ConvRot Linears over torchao Int8Tensor weights, as a hosted ConvRot int8 checkpoint loads (runs on CPU)."""
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    from core.inference.diffusion_convrot import _install_rotation

    for m in module.modules():
        if type(m) is torch.nn.Linear and m.in_features % 64 == 0:
            _install_rotation(m, 64)
    quantize_(
        module,
        Int8DynamicActivationInt8WeightConfig(version = 2),
        filter_fn = lambda m, _n: isinstance(m, torch.nn.Linear),
    )
    return module


def _rope(torch, seq, dim):
    g = torch.Generator().manual_seed(1)
    ang = torch.rand(seq, dim, generator = g) * 3
    return ang.cos(), ang.sin()


def _denoiser(torch, name, block):
    cls = type(name, (torch.nn.Module,), {})

    def init(self):
        torch.nn.Module.__init__(self)
        self.block = block

    cls.__init__ = init
    return cls()


def _flat(o):
    return [o] if not isinstance(o, (tuple, list)) else [t for x in o for t in _flat(x)]


def _same(a, b):
    return len(a) == len(b) and all(
        x.shape == y.shape and bool((x == y).all()) for x, y in zip(a, b)
    )


DIM, HEADS, HD = 128, 2, 64


def _case(torch, f2, f3, kind):
    torch.manual_seed(0)
    hs, enc = torch.randn(1, 24, DIM), torch.randn(1, 7, DIM)
    m3, c3 = torch.randn(1, 1, 3 * DIM) * 0.1, torch.randn(1, 1, 3 * DIM) * 0.1
    m6i, m6t = torch.randn(1, 6 * DIM) * 0.1, torch.randn(1, 6 * DIM) * 0.1
    if kind == "f3_mode":
        return (
            "Flux3Transformer2DModel",
            f3.Flux3ModeTransformerBlock(DIM, HEADS, HD),
            lambda b: b(hs, m3, _rope(torch, 24, HD)),
            1,
        )
    if kind == "f3_single":
        return (
            "Flux3Transformer2DModel",
            f3.Flux3SingleTransformerBlock(DIM, HEADS, HD),
            lambda b: b(hs, enc, m3, c3, _rope(torch, 31, HD)),
            1,
        )
    return (
        "Flux2Transformer2DModel",
        f2.Flux2TransformerBlock(DIM, HEADS, HD),
        lambda b: b(hs, enc, m6i, m6t, image_rotary_emb = _rope(torch, 31, HD)),
        2,
    )


@pytest.mark.parametrize("kind", ["f3_mode", "f3_single", "f2_double"])
@pytest.mark.parametrize("mode", ["eager", "compiled"])
def test_merged_groups_match_stock(env, monkeypatch, kind, mode):
    torch, f2, f3, fused, mql = env
    from core.inference import diffusion_qwenimage21_fused as q21

    # CPU stands in for a card no int8 GEMM swap covers (sm_100), and for a resident denoiser
    monkeypatch.setattr(q21, "arch_ok", lambda device = None: True)
    monkeypatch.setattr(
        fused, "_install_merged", lambda t, logger = None: fused.merge_linears(t, logger)
    )
    name, block, call, groups = _case(torch, f2, f3, kind)
    block = _convrot_int8(torch, block.eval())
    model = _denoiser(torch, name, block)
    with torch.no_grad():
        ref = _flat(call(block))
        out = fused.install(model)
        assert out["merged"] == groups and fused.merged_count(model) == groups
        before = fused.call_counts()["merged"]
        if mode == "compiled":
            torch._dynamo.reset()
            got = _flat(call(torch.compile(block, backend = "eager", fullgraph = True)))
            torch._dynamo.reset()
        else:
            got = _flat(call(block))
            assert fused.call_counts()["merged"] - before == groups
    assert _same(ref, got)


def test_views_share_the_merged_codes(env):
    torch, _f2, f3, _fused, mql = env
    block = _convrot_int8(torch, f3.Flux3ModeTransformerBlock(DIM, HEADS, HD).eval())
    parts = (block.attn.to_q, block.attn.to_k, block.attn.to_v, block.ff.linear_in)
    codes = [p.weight.qdata.clone() for p in parts]
    rec = mql.merge(parts)
    assert rec is not None and rec.splits == (DIM, DIM, DIM, parts[3].out_features)
    for p, c in zip(parts, codes):
        assert torch.equal(p.weight.qdata, c)
    merged = rec.module.weight.qdata
    assert parts[1].weight.qdata.data_ptr() == merged[DIM:].data_ptr()
    parts[1].weight.qdata.fill_(
        3
    )  # an in-place write (the LoRA quant merge) reaches the merged weight
    assert bool((merged[DIM : 2 * DIM] == 3).all())
    x = torch.randn(1, 5, DIM)
    assert mql.live(rec, parts, x.device)
    assert _same(mql.run(rec, x), [p(x) for p in parts])


def test_replaced_weight_or_hook_runs_stock(env):
    torch, _f2, f3, _fused, mql = env
    block = _convrot_int8(torch, f3.Flux3ModeTransformerBlock(DIM, HEADS, HD).eval())
    parts = (block.attn.to_q, block.attn.to_k, block.attn.to_v)
    rec = mql.merge(parts)
    x = torch.randn(1, 5, DIM)
    assert mql.live(rec, parts, x.device)
    handle = parts[0].register_forward_hook(lambda *a: None)
    assert not mql.live(rec, parts, x.device)
    handle.remove()
    parts[2].weight = torch.nn.Parameter(parts[2].weight.detach().clone(), requires_grad = False)
    assert not mql.live(rec, parts, x.device)
    assert not mql.live(rec, (parts[0], parts[1], block.attn.to_out[0]), x.device)


def test_unmergeable_groups(env, monkeypatch):
    torch, _f2, f3, _fused, mql = env
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

    block = f3.Flux3ModeTransformerBlock(DIM, HEADS, HD).eval()
    assert mql.merge((block.attn.to_q, block.attn.to_k)) is None  # dense
    quantize_(block.attn, Int8DynamicActivationInt8WeightConfig(version = 2))
    assert mql.merge((block.attn.to_q, block.attn.to_k)) is None  # plain W8A8 int8: not merged
    rot = _convrot_int8(torch, f3.Flux3ModeTransformerBlock(DIM, HEADS, HD).eval())
    assert mql.merge((rot.attn.to_q, block.attn.to_k)) is None  # mixed classes
    monkeypatch.setenv(mql.MERGED_QUANT_LINEARS_ENV, "0")
    assert mql.merge((rot.attn.to_q, rot.attn.to_k)) is None  # kill switch
    monkeypatch.delenv(mql.MERGED_QUANT_LINEARS_ENV)
    assert mql.merge((rot.attn.to_q, rot.attn.to_k)) is not None


def test_dense_denoiser_installs_nothing(env):
    torch, _f2, f3, fused, _mql = env
    model = _denoiser(
        torch, "Flux3Transformer2DModel", f3.Flux3ModeTransformerBlock(DIM, HEADS, HD)
    )
    out = fused.install(model)
    assert out["rotated"] == 0 and out["patches"] == {} and not fused.is_installed()
    assert fused.merged_count(model) == 0
