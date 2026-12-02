# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A baked LoRA switched off (removed, or at weight 0) on an int8 load runs the plain load's int8 GEMMs.
CPU: real PEFT layers, the int8 GEMM stubbed."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from core.inference import diffusion_int8_fused as i8f  # noqa: E402
from core.inference import diffusion_qwenimage21_fused as qf  # noqa: E402
from core.inference import diffusion_zimage_fused as zf  # noqa: E402


def _inject(module, targets):
    from peft import LoraConfig, inject_adapter_in_model

    from core.inference.diffusion_torchao_patches import install_peft_torchao_dispatch_guard

    # what Studio installs before it loads an adapter: a torchao without LinearActivationQuantizedTensor breaks
    # PEFT's torchao dispatcher otherwise
    install_peft_torchao_dispatch_guard()
    inject_adapter_in_model(
        LoraConfig(r = 4, lora_alpha = 4, target_modules = list(targets), init_lora_weights = False),
        module,
        adapter_name = "a",
    )
    return module


def _zimage_block():
    zmod = pytest.importorskip("diffusers.models.transformers.transformer_z_image")
    torch.manual_seed(0)
    blk = zmod.ZImageTransformerBlock(0, 384, 4, 4, 1e-5, True, modulation = True).eval()
    return _inject(blk, ("to_q", "to_k", "to_v", "to_out.0"))


@pytest.fixture
def _zimage_call(monkeypatch):
    """The compiled-path processor ``__call__``, with ``int8_linear`` recording the module it is handed."""
    seen = []

    def int8_linear(module, x):
        seen.append(module)
        return module(x)

    monkeypatch.setattr(i8f, "int8_linear", int8_linear)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    blk = _zimage_block()
    proc = blk.attention.processor
    stock = zf._STATE.get("stock") or type(proc).__call__
    if getattr(stock, "__unsloth_zimage_fused__", False):
        stock = zf._STATE["stock"]
    call = zf._make_call(stock)
    return blk, proc, call, seen


def test_zimage_out_projection_runs_the_base_linear_while_adapters_are_off(_zimage_call):
    blk, proc, call, seen = _zimage_call
    attn = blk.attention
    x = torch.randn(1, 8, 384)
    with torch.no_grad():
        call(proc, attn, x)
        assert seen[-1] is attn.to_out[0]  # adapter on: PEFT's forward adds it
        for m in (attn.to_q, attn.to_k, attn.to_v, attn.to_out[0]):
            m._disable_adapters = True
        call(proc, attn, x)
    assert seen[-1] is attn.to_out[0].base_layer  # every adapter off: the plain load's int8 GEMM


def test_zimage_out_projection_keeps_peft_for_a_merged_layer(_zimage_call):
    blk, proc, call, seen = _zimage_call
    attn = blk.attention
    attn.to_out[0].merge()
    attn.to_out[0]._disable_adapters = True
    with torch.no_grad():
        call(proc, attn, torch.randn(1, 8, 384))
    assert seen[-1] is attn.to_out[0]  # merged: only PEFT's forward knows to unmerge


DIM, HEADS, HEAD_DIM, GROUP = 256, 2, 128, 64


def _q21_attention(lora: bool):
    qmod = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage21")
    from core.inference.diffusion_convrot import rotate_linears_

    torch.manual_seed(0)
    blk = qmod.QwenImage21TransformerBlock(DIM, HEADS, HEAD_DIM).eval()
    if lora:
        _inject(blk, ("to_q", "to_k", "to_v", "to_out.0"))
    names = [
        n
        for n, m in blk.named_modules()
        if isinstance(m, torch.nn.Linear) and "lora_" not in n and m.in_features % GROUP == 0
    ]
    rotate_linears_(blk, names, GROUP)
    return blk


def _q21_install(monkeypatch, blk):
    monkeypatch.setattr(i8f, "resident_cuda_cards", lambda _root: (0,))
    monkeypatch.setattr(i8f, "arm_rotated", lambda _index: False)
    monkeypatch.setattr(qf, "arch_ok", lambda *_a, **_k: True)
    monkeypatch.setattr(
        qf, "_plain", lambda _lin: True
    )  # the int8 weight check: plain on a real int8 load
    monkeypatch.delenv(qf.Q21_CONVROT_FUSED_ENV, raising = False)
    try:
        return qf.install_modules(blk)
    finally:
        qf.uninstall()


def test_q21_fused_qkv_is_built_over_a_baked_loras_base_linears(monkeypatch):
    plain = _q21_attention(lora = False)
    assert _q21_install(monkeypatch, plain)["fused_qkv"] == 1
    blk = _q21_attention(lora = True)
    attn = blk.attn
    parts = (attn.to_q, attn.to_k, attn.to_v)
    want = torch.cat([p.base_layer.weight.detach().clone() for p in parts])
    assert _q21_install(monkeypatch, blk)["fused_qkv"] == 1
    fused = attn.__dict__[qf._QKV_ATTR][0]
    assert torch.equal(fused.weight, want)
    assert qf._qkv_intact(attn) is None  # adapters on: the shared quant path adds the LoRA terms
    for p in parts:
        p._disable_adapters = True
    assert qf._qkv_intact(attn) is fused  # every adapter off: the plain load's one GEMM
    parts[2]._disable_adapters = False
    assert qf._qkv_intact(attn) is None


def test_lora_split_does_not_depend_on_when_the_addmm_patch_installed(monkeypatch):
    """PEFT's forward resolved before Studio's addmm patch installs must still recognise LoRA layers after it."""
    from peft.tuners.lora import layer as lora_layer

    from core.inference import diffusion_int8_gemm as gemm
    from core.inference import diffusion_lora_addmm as la

    forward = lora_layer.Linear.forward
    original = getattr(forward, "_unsloth_original", forward)
    monkeypatch.setattr(lora_layer.Linear, "forward", original)
    monkeypatch.setattr(gemm, "_PEFT_FWD", [None, False])
    gemm.resolve_peft_forward()  # the plain load's install
    assert la.install()  # the LoRA load's first adapter
    blk = _inject(torch.nn.Sequential(torch.nn.Linear(8, 8)), ("0",))
    layer = blk[0]
    layer._disable_adapters = True
    assert gemm.lora_split(layer) == (layer.base_layer, ())
    layer._disable_adapters = False
    assert gemm.lora_split(layer) == (layer.base_layer, ("a",))


def test_swiglu_record_is_built_over_a_baked_loras_base_linears(monkeypatch):
    zmod = pytest.importorskip("diffusers.models.transformers.transformer_z_image")
    torch.manual_seed(0)
    ff = zmod.FeedForward(64, 128).eval()
    _inject(ff, ("w1", "w2", "w3"))
    from core.inference.diffusion_convrot import rotate_linears_

    rotate_linears_(ff, ["w1.base_layer", "w2.base_layer", "w3.base_layer"], 64)
    monkeypatch.setattr(i8f, "_plain_int8_weight", lambda _w: True)
    monkeypatch.setattr(i8f, "_swiglu_layout_allowed", lambda _m: True)
    assert i8f._swiglu_eligible(ff)
    assert i8f._prepare_swiglu(ff)
    fused, parts, down_name, *_ = ff.__dict__[i8f._SWIGLU_ATTR]
    assert [m for _n, m in parts] == [
        ff.w1,
        ff.w3,
        ff.w2,
    ]  # the wrappers, so a swapped layer is noticed
    assert torch.equal(fused.weight, torch.cat([ff.w1.base_layer.weight, ff.w3.base_layer.weight]))
    assert i8f._lora_off_base(ff.w2) is None  # adapter on: PEFT's forward
    ff.w2._disable_adapters = True
    assert i8f._lora_off_base(ff.w2) is ff.w2.base_layer
    plain = torch.nn.Linear(4, 4)
    assert i8f._lora_off_base(plain) is plain


def test_gelu_mlp_and_flux_single_block_are_eligible_over_lora_layers(monkeypatch):
    """FLUX.1's int8 GELU MLP and single-stream block fusions declined PEFT layers, so a LoRA on the MLP left the
    removed-LoRA render on the stock MLP (4/255 off a plain load on B200). They now judge the base Linears; the
    forwards run fused only while every adapter is off."""
    from diffusers.models.attention import FeedForward

    monkeypatch.setattr(i8f, "_plain_int8_weight", lambda _w: True)
    ff = FeedForward(64, activation_fn = "gelu-approximate").eval()
    assert i8f._ff_eligible(ff)
    _inject(ff, ("net.0.proj", "net.2"))
    assert i8f._ff_eligible(ff)
    ff.net[2].merge()  # merged: only PEFT's forward knows to unmerge
    assert not i8f._ff_eligible(ff)
    fmod = pytest.importorskip("diffusers.models.transformers.transformer_flux")
    blk = fmod.FluxSingleTransformerBlock(64, 2, 32).eval()
    assert i8f._flux_single_eligible(blk)
    _inject(blk, ("proj_mlp", "proj_out"))
    assert i8f._flux_single_eligible(blk)


def _flux_single_finalize(monkeypatch, blk):
    """``_finalize`` on a CPU block: the CUDA probes pass, the int8 weight check reads plain."""
    monkeypatch.setattr(i8f, "_plain_int8_weight", lambda _w: True)
    monkeypatch.setattr(i8f, "ensure_intmm_module", lambda: object())
    monkeypatch.setattr(i8f, "resident_cuda_device", lambda _m: torch.device("cuda", 0))
    monkeypatch.setattr(i8f, "_device_ok", lambda _i: True)
    monkeypatch.setattr(i8f, "_act_quant_device_ok", lambda _i: False)
    monkeypatch.setattr(i8f, "_op", lambda: None)
    monkeypatch.setattr(i8f, "_has_rotated", lambda _t: False)
    assert i8f._finalize(blk) == 1
    assert i8f.is_installed(blk)


@pytest.mark.parametrize("lora", [False, True])
def test_flux_single_fused_forward_fallback_traces_in_one_graph(monkeypatch, lora):
    """diffusers marks FluxSingleTransformerBlock allow_in_graph, so Dynamo cannot trace ``type(self).forward``. The
    fused forward's fallback (a LoRA adapter on, CPU, few rows) hit that, and Studio's compile guard then ran the
    whole load eager: LoRA-on renders and every render after a removal came out of the eager forward."""
    fmod = pytest.importorskip("diffusers.models.transformers.transformer_flux")
    torch.manual_seed(0)
    blk = fmod.FluxSingleTransformerBlock(64, 2, 32).eval()
    if lora:
        _inject(blk, ("proj_mlp", "proj_out"))
    args = (torch.randn(1, 24, 64), torch.randn(1, 8, 64), torch.randn(1, 64))
    with torch.no_grad():
        want = type(blk).forward(blk, *args)
        _flux_single_finalize(monkeypatch, blk)
        torch._dynamo.reset()
        got = torch.compile(blk, backend = "eager", fullgraph = True)(*args)
    try:
        for g, w in zip(got, want):
            assert torch.equal(g, w)
    finally:
        i8f.uninstall(blk)
        torch._dynamo.reset()
    assert "forward" not in blk.__dict__ and i8f._FLUX_STOCK_ATTR not in blk.__dict__
