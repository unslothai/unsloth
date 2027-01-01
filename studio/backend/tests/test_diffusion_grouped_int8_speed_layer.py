# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Packed Linears take part in Studio's int8 speed layer: one act quant per shared input, the fused SwiGLU."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

import core.inference.diffusion_convrot_quant as cq  # noqa: E402
import core.inference.diffusion_grouped_int8 as gi  # noqa: E402
import core.inference.diffusion_int8_gemm as g8  # noqa: E402


class _Card(torch.Tensor):
    """A CPU tensor that says it is on the card."""

    is_cuda = True


def _layer(
    k = 512,
    n = 64,
    bits = 4,
    group = 16,
    seed = 0,
    bias = False,
    device = "cpu",
):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 1 << bits, (n, k), generator = g, dtype = torch.int32)
    s_rel = torch.full((n, k // group), 0.25).to(torch.float8_e4m3fn)
    return gi.grouped_linear_class()(
        k,
        n,
        qdata = gi.pack_codes(codes, bits).to(device),
        s_rel = s_rel.to(device),
        s_channel = (torch.rand(n, generator = g) * 0.01).to(device),
        bits = bits,
        group_size = group,
        rotation = 256,
        bias = torch.randn(n, generator = g).to(torch.bfloat16).to(device) if bias else None,
    )


@pytest.fixture()
def card(monkeypatch):
    """Card 0 with the int8 GEMM and the rotation kernel, both replaced by their reference maths on the CPU."""
    calls = {"quant": 0, "swiglu": 0, "planned": []}

    def quant(
        x,
        group,
        v2,
        exact = False,
        columns = None,
    ):
        from core.inference.diffusion_convrot import build_convrot_hadamard

        assert v2
        calls["quant"] += 1
        x = x.as_subclass(torch.Tensor)
        h = build_convrot_hadamard(group, device = x.device, dtype = torch.bfloat16)
        r = (x.reshape(len(x), -1, group) @ h).reshape(x.shape).float()
        s = r.abs().amax(1).clamp(min = 1e-12) / 127.0
        return (r / s[:, None]).round().clamp(-127, 127).to(torch.int8), s

    def swiglu(
        gate,
        value,
        group,
        v2,
        columns = None,
    ):
        calls["swiglu"] += 1
        calls["quant"] -= 1
        return quant(torch.nn.functional.silu(gate) * value, group, v2)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index = None: (8, 9))
    monkeypatch.setattr(g8, "_split_cards", lambda t: ())
    monkeypatch.setattr(g8, "_prewarm_probes", lambda *a: 0)
    monkeypatch.setattr(g8, "_sm100_route", lambda *a: False)
    monkeypatch.setattr(g8, "device_config", lambda index: g8._FALLBACK_CONFIG)
    monkeypatch.setattr(cq, "rotquant_device_config", lambda index: (1, 1, 1, 1))
    monkeypatch.setattr(g8, "_op", lambda: g8.reference)
    monkeypatch.setattr(g8, "_OP_HANDLE", g8.reference)
    monkeypatch.setattr(
        g8, "_plan_or_defer", lambda index, recs, *a: calls["planned"].extend(recs) or {}
    )
    monkeypatch.setattr(cq, "convrot_act_quant", quant)
    monkeypatch.setattr(cq, "convrot_swiglu_act_quant", swiglu)
    monkeypatch.delenv(g8.INT8_GEMM_CONVROT_ENV, raising = False)
    return calls


def _x(k, rows = 40):
    x = torch.randn(2, rows, k, generator = torch.Generator().manual_seed(3)).to(torch.bfloat16)
    return x.as_subclass(_Card)


def _alone(layer, x):
    q, s = cq.convrot_act_quant(x.reshape(-1, x.shape[-1]), 256, True)
    y = g8.reference(
        q, layer.decoded_int8(), s, layer.weight_s_channel.view(torch.float32), layer.bias
    )
    return y.reshape(*x.shape[:-1], -1)


def test_packed_linears_share_one_act_quant_and_keep_their_values(card):
    layers = torch.nn.ModuleList(_layer(seed = i, bits = 4, bias = i == 1) for i in range(3))
    x = _x(512)
    assert g8.shared_rotq_linears(x, tuple(layers)) is None  # not joined yet
    assert g8._swap_on(layers, None, 0) == 3
    want = [_alone(m, x) for m in layers]
    card["quant"] = 0
    got = g8.shared_rotq_linears(x, tuple(layers))
    assert card["quant"] == 1
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert all("forward" not in m.__dict__ and g8._REC not in m.__dict__ for m in layers)
    g8.uninstall(layers)
    assert g8.shared_rotq_linears(x, tuple(layers)) is None


def test_packed_down_projection_takes_the_fused_swiglu(card):
    down = torch.nn.ModuleList([_layer()])
    g8._swap_on(down, None, 0)
    gate, value = _x(512), _x(512) * 0.5
    want = _alone(down[0], (torch.nn.functional.silu(gate) * value).as_subclass(_Card))
    assert torch.equal(g8._swiglu_down(down[0], gate, value), want)
    assert card["swiglu"] == 1


def test_the_plan_reads_shapes_and_decodes_nothing(card, monkeypatch):
    layers = torch.nn.ModuleList([_layer(), _layer(bits = 6)])

    def refuse(self):
        raise AssertionError("decoded at load")

    monkeypatch.setattr(gi.grouped_linear_class(), "decoded_int8", refuse)
    assert g8._swap_on(layers, None, 0) == 2
    assert len(card["planned"]) == 2
    for module, rec in card["planned"]:
        codes, scale = g8._payload(rec[0], rec[3])
        assert tuple(codes.shape) == (64, 512) and codes.device.type == "meta"
        assert scale.dtype == torch.float32
    assert g8._weight_card(layers[0]) is None


def test_the_plans_key_has_the_dtypes_of_the_packed_forward():
    pytest.importorskip("torchao.quantization.quantize_.workflows")
    weight = g8._grouped_eligible(_layer())[3]
    want = torch.float32 if cq._rotq_scale_fp32("v2") else torch.bfloat16
    assert g8._xs_dtype("grouped", weight, 512, "cpu") == want


def test_a_trace_reads_the_packed_weight():
    layer = _layer()
    fn = torch.compile(lambda: g8._payload("grouped", layer), backend = "eager", fullgraph = True)
    codes, scale = fn()
    assert torch.equal(codes, layer.decoded_int8()) and codes.any()
    assert torch.equal(scale, layer.weight_s_channel.view(torch.float32))


def test_eager_and_unfit_packed_linears_stay_out(card, monkeypatch):
    layers = torch.nn.ModuleList([_layer()])
    assert g8._swap_on(layers, None, 0, exact = True) == 0
    assert g8._GROUPED not in layers[0].__dict__
    assert g8.candidates(layers) == 0 and g8.grouped_candidates(layers) == 1
    dense = _layer()
    dense._mode = "dense"
    half = _layer()
    half.compute_dtype = torch.float16
    assert g8.grouped_candidates(torch.nn.ModuleList([dense, half])) == 0
    monkeypatch.setenv(g8.INT8_GEMM_CONVROT_ENV, "0")
    assert g8.grouped_candidates(layers) == 0


def test_a_hook_or_a_lora_target_keeps_the_modules_own_forward(card):
    layer = _layer()
    holder = torch.nn.ModuleList([layer])
    g8._swap_on(holder, None, 0)
    assert g8.joined_rec(layer)[:3] == ("grouped", 256, True)
    assert g8._swapped_rec(layer) is None  # the other speedups write into the weight
    layer._hf_hook = object()
    assert g8.joined_rec(layer) is None
    del layer._hf_hook
    handle = layer.register_forward_hook(lambda *a: None)
    assert g8.joined_rec(layer) is None
    handle.remove()
    assert g8.joined_rec(layer)[3] is layer


def test_a_trace_takes_the_gemm_that_only_the_prebuilt_kernel_won(card, monkeypatch):
    layer = _layer()
    layer._tuned = False
    layer._rotq = True
    seen = []
    monkeypatch.setattr(layer, "_int8_ok", lambda x: True)
    monkeypatch.setattr(layer, "_int8r", lambda x: seen.append("int8r"))
    monkeypatch.setattr(layer, "_tuned_int8", lambda x2, q8: seen.append("gemm") or x2[:, :64])
    monkeypatch.setattr(gi, "_thread_compiling", lambda: True)
    layer._decode_op = None
    x = torch.randn(1, 40, 512).to(torch.bfloat16)
    layer(x)
    layer.__dict__[g8._GROUPED] = (256, True, True)
    layer(x)
    layer.__dict__[g8._GROUPED] = (256, True, False)
    layer(x)
    assert seen == ["int8r", "gemm", "int8r"]


def test_h3_counts_packed_attention_and_mlp(card, monkeypatch):
    import core.inference.video_minimax_h3_attn as attn
    import core.inference.video_minimax_h3_ffn as ffn

    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q, self.to_k, self.to_v = (_layer(seed = i) for i in range(3))
            self.processor = types.SimpleNamespace(_unsloth_shared_qkv = True)

    block = torch.nn.ModuleList([Attn()])
    monkeypatch.setattr(attn, "_h3_attention_modules", lambda t: list(t))
    assert attn.shared_qkv_count(block) == 0
    g8._swap_on(block, None, 0)
    assert attn.shared_qkv_count(block) == 1

    pytest.importorskip("diffusers")
    from diffusers.models.attention import FeedForward

    ff = FeedForward(64, inner_dim = 512, activation_fn = "swiglu", bias = False).eval()
    ff.net[2] = _layer()
    assert not ffn._ready(ff)
    g8._swap_on(ff, None, 0)
    assert ffn._ready(ff)


def _cuda_ready() -> bool:
    try:
        return (
            torch.cuda.is_available() and g8.device_config(torch.cuda.current_device()) is not None
        )
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.gpu
@pytest.mark.skipif(not _cuda_ready(), reason = "needs an NVIDIA card with the tuned int8 GEMM")
@pytest.mark.parametrize("bits", [4, 6])
def test_shared_calls_match_the_separate_ones_on_the_card(bits):
    layers = torch.nn.ModuleList(
        _layer(1024, 512, bits = bits, seed = i, device = "cuda") for i in range(3)
    )
    x = torch.randn(1, 2048, 1024, device = "cuda", dtype = torch.bfloat16)
    with torch.inference_mode():
        eager = [m._int8(x) for m in layers]
        assert g8._swap_on(layers, None, torch.cuda.current_device()) == 3
        calls = []
        shared = torch.compile(
            lambda x: calls.append(g8.shared_rotq_linears(x, tuple(layers))) or calls[-1]
        )(x)
        alone = [torch.compile(m)(x) for m in layers]
    assert shared is not None
    assert all(torch.equal(a, b) for a, b in zip(shared, alone))
    assert all(a.shape == b.shape for a, b in zip(shared, eager))
