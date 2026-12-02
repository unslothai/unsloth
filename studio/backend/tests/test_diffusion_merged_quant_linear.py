# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.3 Q / K / V + MLP input as one merged per-row fp8 Linear (diffusion_merged_quant_linear, wired into the FLUX.3
block forwards by diffusion_flux_convrot_fused). The merged block must equal the stock block bit for bit; a replaced
weight, a hook, an unmergeable group or the kill switch must keep the stock path. Runs on CPU: the weights are the
torchao Float8Tensor a hosted fp8 checkpoint rebuilds into."""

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
    f3 = pytest.importorskip("diffusers.models.transformers.transformer_flux3")
    from core.inference import diffusion_flux_convrot_fused as fused
    from core.inference import diffusion_merged_quant_linear as mql

    fused.uninstall()
    monkeypatch.delenv(fused.FLUX_CONVROT_FUSED_ENV, raising = False)
    monkeypatch.delenv(mql.MERGED_QUANT_LINEARS_ENV, raising = False)
    _cpu_rowwise_scaled_mm(torch, monkeypatch)
    yield torch, f3, fused, mql
    fused.uninstall()


def _cpu_rowwise_scaled_mm(torch, monkeypatch):
    """torch < 2.12 has no row-wise fp8 ``_scaled_mm`` on CPU: stand in an exact fp64 one there (both arms of every
    comparison call the same function, so parity still holds)."""
    a = torch.ones(2, 16).to(torch.float8_e4m3fn)
    b = torch.ones(16, 4).to(torch.float8_e4m3fn).t().contiguous().t()
    try:
        torch._scaled_mm(a, b, torch.ones(2, 1), torch.ones(1, 4), out_dtype = torch.bfloat16)
        return
    except Exception:  # noqa: BLE001 - this build lacks it
        pass

    def scaled_mm(
        a,
        b,
        scale_a,
        scale_b,
        bias = None,
        scale_result = None,
        out_dtype = None,
        use_fast_accum = False,
    ):
        out = (a.double() @ b.double()) * scale_a.double() * scale_b.double()
        if bias is not None:
            out = out + bias.double()
        return out.to(out_dtype or torch.float32)

    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)


def _fp8(torch, module):
    """Every Linear on a per-row fp8 ``Float8Tensor`` with dynamic per-row activations (the hosted fp8 layout)."""
    from core.inference.diffusion_comfy_quant import _fp8_tensor

    for name, m in module.named_modules():
        if type(m) is torch.nn.Linear:
            w = m.weight.detach().float()
            scale = w.abs().amax(1, keepdim = True).clamp(min = 1e-12) / 448.0
            codes = (w / scale).to(torch.float8_e4m3fn)
            t = _fp8_tensor(f"{name}.weight", codes, scale.squeeze(1), torch.bfloat16)
            m.weight = torch.nn.Parameter(t, requires_grad = False)
    return module


def _rope(torch, seq, dim):
    g = torch.Generator().manual_seed(1)
    ang = torch.rand(seq, dim, generator = g) * 3
    return ang.cos(), ang.sin()


def _denoiser(torch, block):
    cls = type("Flux3Transformer2DModel", (torch.nn.Module,), {})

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


def _resident(monkeypatch, fused):
    """CPU stands in for a resident card (on a GPU an offloaded / streamed denoiser is never merged)."""
    from core.inference import diffusion_int8_fused
    from core.inference import diffusion_merged_quant_linear as mql

    monkeypatch.setattr(diffusion_int8_fused, "resident_cuda_cards", lambda module: (0,))
    monkeypatch.setattr(mql, "card_ok", lambda index: True)
    monkeypatch.setattr(fused, "_merge_card_ok", lambda transformer: True)


def _case(torch, f3, kind):
    torch.manual_seed(0)
    bf = torch.bfloat16
    hs, enc = torch.randn(1, 24, DIM, dtype = bf), torch.randn(1, 7, DIM, dtype = bf)
    m3, c3 = torch.randn(1, 1, 3 * DIM, dtype = bf) * 0.1, torch.randn(1, 1, 3 * DIM, dtype = bf) * 0.1
    if kind == "mode":
        block = f3.Flux3ModeTransformerBlock(DIM, HEADS, HD)
        call = lambda b: b(hs, m3, _rope(torch, 24, HD))  # noqa: E731
    else:
        block = f3.Flux3SingleTransformerBlock(DIM, HEADS, HD)
        call = lambda b: b(hs, enc, m3, c3, _rope(torch, 31, HD))  # noqa: E731
    return _fp8(torch, block.to(torch.bfloat16).eval()), call


@pytest.mark.parametrize("kind", ["mode", "single"])
@pytest.mark.parametrize("mode", ["eager", "compiled"])
def test_merged_block_matches_stock(env, monkeypatch, kind, mode):
    torch, f3, fused, mql = env
    _resident(monkeypatch, fused)
    block, call = _case(torch, f3, kind)
    model = _denoiser(torch, block)
    with torch.no_grad():
        ref = _flat(call(block))
        out = fused.install(model)
        assert out["merged"] == 1 and fused.merged_count(model) == 1
        before = fused.call_counts()["merged"]
        if mode == "compiled":
            traced = []
            run = mql.run

            def counted(
                rec, x
            ):  # the trace runs the Python once: proves the merged path is in the graph
                traced.append(torch.compiler.is_compiling())
                return run(rec, x)

            monkeypatch.setattr(mql, "run", counted)
            torch._dynamo.reset()
            got = _flat(call(torch.compile(block, backend = "eager", fullgraph = True)))
            torch._dynamo.reset()
            assert traced and all(traced)
        else:
            got = _flat(call(block))
            assert fused.call_counts()["merged"] - before == 1
    assert _same(ref, got)


def test_views_share_the_merged_codes(env):
    torch, f3, _fused, mql = env
    block, _call = _case(torch, f3, "mode")
    parts = (block.attn.to_q, block.attn.to_k, block.attn.to_v, block.ff.linear_in)
    codes = [p.weight.qdata.clone() for p in parts]
    x = torch.randn(1, 5, DIM, dtype = torch.bfloat16)
    with torch.no_grad():
        ref = [p(x) for p in parts]
    rec = mql.merge(parts)
    assert rec is not None and rec.splits == (DIM, DIM, DIM, parts[3].out_features)
    for p, c in zip(parts, codes):
        assert torch.equal(p.weight.qdata.view(torch.uint8), c.view(torch.uint8))
    merged = rec.module.weight.qdata
    assert parts[1].weight.qdata.data_ptr() == merged[DIM:].data_ptr()
    assert mql.live(rec, parts, x.device)
    with torch.no_grad():
        assert _same(mql.run(rec, x), ref)
        parts[1].weight.scale.mul_(
            2
        )  # an in-place write (the LoRA quant merge) reaches the merged weight
        assert _same(mql.run(rec, x), [p(x) for p in parts])


def test_retire_drops_groups_and_keeps_weights(env, monkeypatch):
    torch, f3, fused, mql = env
    _resident(monkeypatch, fused)
    block, call = _case(torch, f3, "mode")
    model = _denoiser(torch, block)
    with torch.no_grad():
        ref = _flat(call(block))
        fused.install(model)
        assert fused.merged_count(model) == 1
        assert fused.retire_merged_linears(model) == 1 and fused.merged_count(model) == 0
        assert _same(_flat(call(block)), ref)  # the parts' row slices still hold the same weights


def test_late_bias_or_swapped_payload_runs_stock(env):
    torch, f3, _fused, mql = env
    block, _call = _case(torch, f3, "mode")
    parts = (block.attn.to_q, block.attn.to_k, block.attn.to_v)
    rec = mql.merge(parts)
    x = torch.randn(1, 5, DIM)
    assert mql.live(rec, parts, x.device)
    parts[0].bias = torch.nn.Parameter(torch.zeros(DIM))
    assert not mql.live(rec, parts, x.device)
    parts[0].register_parameter("bias", None)
    assert mql.live(rec, parts, x.device)
    w = parts[1].weight
    object.__setattr__(
        w, "qdata", w.qdata.clone()
    )  # what an in-place ``param.data`` swap leaves behind
    assert not mql.live(rec, parts, x.device)


def test_replaced_weight_or_hook_runs_stock(env):
    torch, f3, _fused, mql = env
    block, _call = _case(torch, f3, "mode")
    parts = (block.attn.to_q, block.attn.to_k, block.attn.to_v)
    rec = mql.merge(parts)
    x = torch.randn(1, 5, DIM)
    assert mql.live(rec, parts, x.device)
    handle = parts[0].register_forward_hook(lambda *a: None)
    assert not mql.live(rec, parts, x.device)
    handle.remove()
    parts[2].weight = torch.nn.Parameter(parts[2].weight.detach(), requires_grad = False)
    assert not mql.live(rec, parts, x.device)
    assert not mql.live(rec, (parts[0], parts[1], block.attn.to_out[0]), x.device)


def test_unmergeable_groups(env, monkeypatch):
    torch, f3, _fused, mql = env
    dense = f3.Flux3ModeTransformerBlock(DIM, HEADS, HD).eval()
    assert mql.merge((dense.attn.to_q, dense.attn.to_k)) is None  # dense
    block, _call = _case(torch, f3, "mode")
    assert mql.merge((block.attn.to_q, dense.attn.to_k)) is None  # mixed
    assert mql.merge((block.attn.to_q, block.ff.linear_out)) is None  # another input width
    monkeypatch.setenv(mql.MERGED_QUANT_LINEARS_ENV, "0")
    assert mql.merge((block.attn.to_q, block.attn.to_k)) is None  # kill switch
    monkeypatch.delenv(mql.MERGED_QUANT_LINEARS_ENV)
    assert mql.merge((block.attn.to_q, block.attn.to_k)) is not None


def test_kill_switch_keeps_stock_blocks(env, monkeypatch):
    torch, f3, fused, mql = env
    _resident(monkeypatch, fused)
    monkeypatch.setenv(mql.MERGED_QUANT_LINEARS_ENV, "0")
    block, _call = _case(torch, f3, "single")
    model = _denoiser(torch, block)
    out = fused.install(model)
    assert not out.get("merged") and fused.merged_count(model) == 0


def test_offloaded_denoiser_is_not_merged(env, monkeypatch):
    torch, f3, fused, _mql = env
    from core.inference import diffusion_int8_fused

    monkeypatch.setattr(diffusion_int8_fused, "resident_cuda_cards", lambda module: ())
    monkeypatch.setattr(fused, "_merge_card_ok", lambda transformer: True)
    block, _call = _case(torch, f3, "mode")
    model = _denoiser(torch, block)
    fused.install(model)
    assert fused.merge_linears(model) == 0 and fused.merged_count(model) == 0


def test_card_gate(env, monkeypatch):
    torch, _f3, _fused, mql = env
    caps = {0: (8, 9), 1: (10, 0), 2: (12, 0), 3: (9, 0)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: caps[index])
    from core.inference import rocm_bf16

    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch_module = None: False)
    assert [mql.card_ok(i) for i in range(4)] == [False, True, True, False]
    monkeypatch.setenv(mql.MERGED_QUANT_LINEARS_ENV, "1")
    assert all(mql.card_ok(i) for i in range(4))
    monkeypatch.setenv(mql.MERGED_QUANT_LINEARS_ENV, "0")
    assert not any(mql.card_ok(i) for i in range(4))
    monkeypatch.delenv(mql.MERGED_QUANT_LINEARS_ENV)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda torch_module = None: True)
    assert not mql.card_ok(1)


def test_non_blackwell_card_is_not_merged(env, monkeypatch):
    torch, f3, fused, mql = env
    from core.inference import diffusion_int8_fused

    monkeypatch.setattr(diffusion_int8_fused, "resident_cuda_cards", lambda module: (0,))
    monkeypatch.setattr(mql, "card_ok", lambda index: False)
    block, _call = _case(torch, f3, "mode")
    model = _denoiser(torch, block)
    out = fused.install(model)  # the card declines: the FLUX forwards stay unpatched
    assert out["patches"] == {} and not fused.is_installed()
    assert fused.merge_linears(model) == 0 and fused.merged_count(model) == 0


def test_dense_denoiser_installs_nothing(env):
    torch, f3, fused, _mql = env
    model = _denoiser(torch, f3.Flux3ModeTransformerBlock(DIM, HEADS, HD))
    out = fused.install(model)
    assert out["rotated"] == 0 and out["patches"] == {} and not fused.is_installed()
    assert fused.merged_count(model) == 0
