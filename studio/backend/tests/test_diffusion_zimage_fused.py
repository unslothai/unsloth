# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

from core.inference import diffusion_zimage_fused as zf

torch = pytest.importorskip("torch")
zmod = pytest.importorskip("diffusers.models.transformers.transformer_z_image")


def _ready() -> bool:
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
        return False
    from core.inference.diffusion_qwenimage21_rope import inductor_addcmul_is_fma
    return inductor_addcmul_is_fma()


needs_cuda = pytest.mark.skipif(
    not _ready(), reason = "needs CUDA (not ROCm) and inductor's fma addcmul lowering"
)


@pytest.fixture(autouse = True)
def _restore(monkeypatch):
    monkeypatch.delenv(zf.ZIMAGE_FUSED_ENV, raising = False)
    yield
    zf.uninstall()


def test_stock_processor_fingerprint_matches_installed_diffusers():
    assert (
        zf._stock_digest(zmod.ZSingleStreamAttnProcessor)
        in zf._FINGERPRINTS["ZSingleStreamAttnProcessor.__call__"]
    )


def test_disabled_and_wrong_model_are_noops(monkeypatch):
    assert zf.install(torch.nn.Linear(4, 4)) == {"real_rope": False, "fused_qkv": 0}
    monkeypatch.setenv(zf.ZIMAGE_FUSED_ENV, "0")
    assert zf.install_modules(torch.nn.Linear(4, 4)) == {"real_rope": False, "fused_qkv": 0}


def test_fuse_linears_rejects_mismatched_parts():
    a, b = torch.nn.Linear(8, 8, bias = False), torch.nn.Linear(8, 8, bias = True)
    assert zf._fuse_linears([a, b]) is None
    assert zf._fuse_linears([a, torch.nn.Linear(4, 8, bias = False)]) is None


def test_fuse_linears_plain_bf16_matches_and_shares_storage():
    parts = [torch.nn.Linear(16, 8, bias = False) for _ in range(3)]
    x = torch.randn(5, 16)
    # one GEMM over stacked weights: split GEMMs can round differently on some BLAS
    ref = torch.nn.functional.linear(x, torch.cat([p.weight for p in parts]))
    fused = zf._fuse_linears(parts)
    assert zf._share_storage(fused, parts)
    assert torch.equal(fused(x), ref)
    assert (
        parts[1].weight.data_ptr() == fused.weight.data_ptr() + 8 * 16 * fused.weight.element_size()
    )


class _Holder(torch.nn.Module):
    def __init__(self, parts):
        super().__init__()
        self.parts = torch.nn.ModuleList(parts)


def test_fuse_linears_rotated_parts_share_one_rotation():
    from core.inference.diffusion_convrot import (
        build_convrot_hadamard,
        is_rotated_linear,
        rotate_convrot_activation,
        rotate_linears_,
    )

    torch.manual_seed(0)
    parts = [torch.nn.Linear(64, 8, bias = False) for _ in range(3)]
    holder = _Holder(parts)
    rotate_linears_(holder, [f"parts.{i}" for i in range(3)], 16)
    x = torch.randn(5, 64)
    fused = zf._fuse_linears(parts)
    assert is_rotated_linear(fused) and fused.convrot_groupsize == 16
    assert zf._share_storage(fused, parts)
    xr = rotate_convrot_activation(x, build_convrot_hadamard(16), 16)
    assert torch.equal(
        fused(x), torch.nn.functional.linear(xr, torch.cat([p.weight for p in parts]))
    )
    assert torch.allclose(fused(x), torch.cat([p(x) for p in parts], dim = -1), atol = 1e-5)


def test_fuse_linears_refuses_parts_that_cannot_share_a_rotation():
    from core.inference.diffusion_convrot import rotate_linears_

    mixed = [torch.nn.Linear(64, 8, bias = False) for _ in range(3)]
    rotate_linears_(_Holder(mixed), ["parts.0"], 16)
    assert zf._fuse_linears(mixed) is None
    groups = [torch.nn.Linear(64, 8, bias = False) for _ in range(2)]
    holder = _Holder(groups)
    rotate_linears_(holder, ["parts.0"], 16)
    rotate_linears_(holder, ["parts.1"], 64)
    assert zf._fuse_linears(groups) is None


def _block(quant: str):
    torch.manual_seed(0)
    blk = (
        zmod.ZImageTransformerBlock(0, 384, 4, 4, 1e-5, True, modulation = True)
        .cuda()
        .to(torch.bfloat16)
        .eval()
    )
    for p in blk.parameters():
        p.data.normal_(0, 0.05)
    if quant == "int8_convrot":
        from core.inference.diffusion_convrot import rotate_linears_, warm_rotation_cache

        names = [
            n
            for n, m in blk.named_modules()
            if isinstance(m, torch.nn.Linear) and "adaLN" not in n and m.in_features % 64 == 0
        ]
        rotate_linears_(blk, names, 64)
        warm_rotation_cache(blk, "cuda", torch.bfloat16)
    if quant in ("int8", "int8_convrot"):
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

        config = Int8DynamicActivationInt8WeightConfig(set_inductor_config = False)
        if quant == "int8_convrot":
            try:  # torchao <= 0.17 defaults to the legacy tensor
                config = Int8DynamicActivationInt8WeightConfig(version = 2, set_inductor_config = False)
            except TypeError:
                pass
        quantize_(
            blk,
            config,
            filter_fn = lambda m, fqn: isinstance(m, torch.nn.Linear) and "adaLN" not in fqn,
        )
    return blk


def _inputs(seq = 96):
    g = torch.Generator(device = "cpu").manual_seed(1)
    x = torch.randn(1, seq, 384, generator = g).cuda().to(torch.bfloat16)
    mask = torch.ones(1, seq, dtype = torch.bool).cuda()
    ang = torch.rand(1, seq, 48, generator = g) * 6.28
    freqs = torch.polar(torch.ones_like(ang), ang).to(torch.complex64).cuda()
    adaln = torch.randn(1, 256, generator = g).cuda().to(torch.bfloat16)
    return x, mask, freqs, adaln


@needs_cuda
@pytest.mark.parametrize("quant", ["bf16", "int8", "int8_convrot"])
def test_compiled_block_stays_within_the_compile_floor(quant):
    # Fusion moves bf16 roundings, so the bar is stock's eager gap, not bit identity.
    if quant != "bf16":
        pytest.importorskip("torchao.quantization")
    blk = _block(quant)
    if quant == "int8_convrot":
        from core.inference.diffusion_convrot import is_rotated_linear
        assert is_rotated_linear(blk.attention.to_q)
    if quant != "bf16" and type(blk.attention.to_q.weight).__name__ != "Int8Tensor":
        pytest.skip(
            "this torchao's int8 config builds the legacy tensor, which keeps the stock projections"
        )
    x, mask, freqs, adaln = _inputs()
    if quant == "int8_convrot":
        from core.inference.diffusion_convrot import is_rotated_linear

        with torch.no_grad(), torch._inductor.config.patch(emulate_precision_casts = True):
            eager = blk(x, mask, freqs, adaln)
            torch._dynamo.reset()
            ref = torch.compile(blk)(x, mask, freqs, adaln)
            res = zf.install_modules(blk)
            assert res["fused_qkv"] == 1
            assert is_rotated_linear(zf._qkv_intact(blk.attention))
            torch._dynamo.reset()
            out = torch.compile(blk)(x, mask, freqs, adaln)
        floor = (ref != eager).sum().item()
        assert (out != eager).sum().item() <= 1.1 * floor + 16
        assert (out.float() - eager.float()).abs().max().item() <= 2 * (
            ref.float() - eager.float()
        ).abs().max().item() + 1e-6
        return
    with torch.no_grad():
        eager = blk(x, mask, freqs, adaln)
        torch._dynamo.reset()
        ref = torch.compile(blk)(x, mask, freqs, adaln)
        res = zf.install_modules(blk)
        assert res["fused_qkv"] == 1
        torch._dynamo.reset()
        out = torch.compile(blk)(x, mask, freqs, adaln)
    floor = (ref != eager).sum().item()
    assert (out != eager).sum().item() <= 1.1 * floor + 16
    assert (out.float() - eager.float()).abs().max().item() <= 2 * (
        ref.float() - eager.float()
    ).abs().max().item() + 1e-6


@needs_cuda
def test_eager_calls_keep_the_stock_processor():
    blk = _block("bf16")
    x, mask, freqs, adaln = _inputs()
    with torch.no_grad():
        ref = blk(x, mask, freqs, adaln)
        zf.install_modules(blk)
        out = blk(x, mask, freqs, adaln)
    assert torch.equal(out, ref)


@needs_cuda
def test_wrapped_projection_falls_back_to_stock_projections():
    blk = _block("bf16")
    zf.install_modules(blk)
    attn = blk.attention
    assert zf._qkv_intact(attn) is not None
    attn.to_k = torch.nn.Sequential(attn.to_k)  # stand-in for a LoRA wrapper
    assert zf._qkv_intact(attn) is None


def test_baked_lora_switched_off_takes_the_fused_qkv(monkeypatch):
    # Baked LoRA wrappers must not block the fused QKV while every adapter is off.
    from peft import LoraConfig, inject_adapter_in_model

    from core.inference import diffusion_int8_fused

    torch.manual_seed(0)
    blk = (
        zmod.ZImageTransformerBlock(0, 384, 4, 4, 1e-5, True, modulation = True)
        .to(torch.bfloat16)
        .eval()
    )
    inject_adapter_in_model(
        LoraConfig(r = 4, lora_alpha = 4, target_modules = ["to_q", "to_k", "to_v"]),
        blk,
        adapter_name = "a",
    )
    blk.to(torch.bfloat16)
    attn = blk.attention
    parts = (attn.to_q, attn.to_k, attn.to_v)
    want = torch.cat([p.base_layer.weight.detach().clone() for p in parts])
    monkeypatch.setattr(diffusion_int8_fused, "resident_cuda_cards", lambda _root: [0])
    monkeypatch.setitem(zf._FUSION, 0, None)
    assert zf.install_modules(blk)["fused_qkv"] == 1
    fused = attn.__dict__[zf._QKV_ATTR][0]
    assert torch.equal(fused.weight, want)
    assert (
        parts[0].base_layer.weight.untyped_storage().data_ptr()
        == fused.weight.untyped_storage().data_ptr()
    )
    assert zf._qkv_intact(attn) is None  # adapters on: the LoRA terms need the separate projections
    for p in parts:
        p._disable_adapters = True
    assert zf._qkv_intact(attn) is fused
    parts[1]._disable_adapters = False
    assert zf._qkv_intact(attn) is None


class ZImageTransformer2DModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.lin(x)


def test_kill_switch_on_a_later_load_restores_the_processor(monkeypatch):
    cls = zmod.ZSingleStreamAttnProcessor
    stock = cls.__dict__["__call__"]
    zf.install(ZImageTransformer2DModel())
    assert getattr(cls.__dict__["__call__"], "__unsloth_zimage_fused__", False)
    monkeypatch.setenv(zf.ZIMAGE_FUSED_ENV, "0")
    assert zf.install(ZImageTransformer2DModel()) == {"real_rope": False, "fused_qkv": 0}
    assert cls.__dict__["__call__"] is stock


def test_model_unload_restores_the_process_global_patches(monkeypatch):
    from core.inference import diffusion
    from core.inference import diffusion_qwenimage21_rope as q21
    from core.inference import diffusion_qwenimage_rope as qr

    qmod = pytest.importorskip("diffusers.models.transformers.transformer_qwenimage")
    monkeypatch.setattr(q21, "inductor_addcmul_is_fma", lambda: True)
    monkeypatch.setattr(q21, "_addcmul_lowering", lambda: (True, False))
    monkeypatch.setattr(q21, "_FUSION", {})
    monkeypatch.setattr(q21, "probe_fusion", lambda dev: ("x", "x"))
    # diffusers without ROPE_PER_DEVICE patches apply_rotary_emb_qwen.
    table = getattr(qmod, "ROPE_PER_DEVICE", None)

    def slots():
        return {
            "table": None if table is None else table["cuda"],
            "global": qmod.apply_rotary_emb_qwen,
            "zimage": zmod.ZSingleStreamAttnProcessor.__dict__["__call__"],
        }

    stock = slots()
    try:
        assert qr._patch_table(0) and zf._patch_class()
        patched = slots()
        expect = {"table"} if table is not None else {"global"}
        assert {k for k in stock if patched[k] is not stock[k]} == expect | {"zimage"}
        for name in ("clear_gpu_cache", "release_pinned_host_memory", "reclaim_host_memory"):
            monkeypatch.setattr(diffusion, name, lambda *a, **k: None)
        backend = diffusion.DiffusionBackend()
        backend._state = diffusion._LoadState(object(), None, "r", "b", "cpu", "float32", False)
        backend._unload_locked()
        assert backend._state is None
        assert all(v is stock[k] for k, v in slots().items())
    finally:
        qr.uninstall()


def test_uninstall_cancels_the_deferred_module_install(monkeypatch):
    fired = []
    monkeypatch.setattr(zf, "install_modules", lambda t, *a, **k: fired.append(t))
    model = ZImageTransformer2DModel()
    zf.install(model)
    assert "zimage_fused" in model.__dict__["_unsloth_first_call_hooks"]
    zf.uninstall(model)
    model(torch.randn(2, 4))
    assert fired == [] and not model._forward_pre_hooks


def test_feedforward_fingerprint_matches_installed_diffusers():
    assert zf._stock_digest(zmod.FeedForward) is not None
    from core.inference.diffusion_qwenimage21_rope import _digest
    assert _digest(zmod.FeedForward.forward) in zf._FF_FINGERPRINTS


def _shared_as_modules(monkeypatch, calls):
    """Fakes every Linear as swapped rotated int8; the shared quant runs the plain modules."""
    from core.inference import diffusion_int8_gemm as g8

    monkeypatch.setattr(zf, "_swapped_rotated", lambda lin: True)

    def shared(x, linears):
        calls.append(len(linears))
        return [m(x) for m in linears]

    monkeypatch.setattr(g8, "shared_rotq_linears", shared)

    def swiglu_down(down, gate, value):
        calls.append("swiglu")
        return down(torch.nn.functional.silu(gate) * value)

    monkeypatch.setattr(g8, "_swiglu_down", swiglu_down)


@pytest.mark.parametrize("compiled", [False, True])
def test_shared_qkv_and_w1_w3_match_stock(monkeypatch, compiled):
    torch.manual_seed(0)
    blk = zmod.ZImageTransformerBlock(0, 64, 2, 2, 1e-5, True, modulation = True).eval()
    seq = 24
    x = torch.randn(1, seq, 64)
    mask = torch.ones(1, seq, dtype = torch.bool)
    ang = torch.rand(1, seq, 16) * 6.28
    freqs = torch.polar(torch.ones_like(ang), ang).to(torch.complex64)
    adaln = torch.randn(1, 64)
    with torch.no_grad():
        ref = blk(x, mask, freqs, adaln)
    calls: list = []
    _shared_as_modules(monkeypatch, calls)
    assert zf._patch_class() and zf._patch_ff()
    with torch.no_grad():
        if compiled:
            torch._dynamo.reset()
            out = torch.compile(blk, backend = "eager", fullgraph = True)(x, mask, freqs, adaln)
            torch._dynamo.reset()
        else:
            out = blk(x, mask, freqs, adaln)
    assert torch.equal(out, ref)
    # Eager runs only the MLP's shared w1 / w3 quant; the processor and SwiGLU w2 run stock.
    assert sorted(map(str, calls)) == (["2", "3", "swiglu"] if compiled else ["2"])
    zf.uninstall()
    assert not getattr(zmod.FeedForward.__dict__["forward"], zf._FF_MARK, False)


@pytest.mark.parametrize(
    "case, compiled, rotations",
    [
        ("plain", False, 6),
        ("plain", True, 4),
        ("lora", False, 6),
        ("lora", True, 4),
        ("streamed", False, 7),
        ("streamed", True, 7),
        ("unrotated", True, 7),
    ],
)
def test_a_radeon_block_rotates_each_input_once(monkeypatch, case, compiled, rotations):
    from core.inference import diffusion_native_quant as nq
    from core.inference import diffusion_native_w8a8_rdna as rdna

    counted = {"rotq": 0}

    def rotq(x, group):
        counted["rotq"] += 1
        return rdna.reference_rotq(x, group)

    state = {"devices": {}, "on": {None: True}, "broken": None, "rotq": rotq}
    monkeypatch.setattr(rdna, "_STATE", {**state, "mm": rdna.reference_mm})
    monkeypatch.setattr(rdna, "prepare", lambda device = None: True)
    cls = nq.native_linear_class()
    monkeypatch.setattr(cls, "_rdna_on", lambda self, x: bool(self._rdna))

    torch.manual_seed(0)
    dim, seq = 768, 24
    blk = zmod.ZImageTransformerBlock(0, dim, 6, 6, 1e-5, True, modulation = True).eval()
    attn, ff = blk.attention, blk.feed_forward

    def native(lin):
        rot_group = 0 if case == "unrotated" else 256
        layer = cls(lin, nq.NATIVE_INT8, act_int8 = True, rot_group = rot_group)
        layer._rdna = True
        return layer

    for parent, name in ((attn, "to_q"), (attn, "to_k"), (attn, "to_v"), (attn.to_out, "0")):
        setattr(parent, name, native(getattr(parent, name)))
    for name in ("w1", "w2", "w3"):
        setattr(ff, name, native(getattr(ff, name)))
    if case == "lora":
        peft = pytest.importorskip("peft")
        from core.inference.diffusion_lora_files import _native_layers_as_linears

        cfg = peft.LoraConfig(target_modules = ["to_q", "to_v", "w1"], init_lora_weights = False)
        with _native_layers_as_linears(blk):
            peft.inject_adapter_in_model(cfg, blk)
    if case == "streamed":
        attn.to_v.register_forward_pre_hook(lambda module, args: None)
        ff.w3.register_forward_pre_hook(lambda module, args: None)
    x, adaln = torch.randn(1, seq, dim), torch.randn(1, 256)
    ang = torch.rand(1, seq, dim // 12) * 6.28
    freqs = torch.polar(torch.ones_like(ang), ang).to(torch.complex64)
    args = (x, torch.ones(1, seq, dtype = torch.bool), freqs, adaln)
    with torch.no_grad():
        ref = blk(*args)
        assert counted["rotq"] == 7
        assert zf._patch_class() and zf._patch_ff()
        run = torch.compile(blk, backend = "eager", fullgraph = True) if compiled else blk
        run(*args)
        counted["rotq"] = 0
        out = run(*args)
    torch._dynamo.reset()
    assert counted["rotq"] == rotations and torch.equal(out, ref)


def test_unswapped_feedforward_runs_stock(monkeypatch):
    from core.inference import diffusion_int8_gemm as g8

    def boom(*a, **k):
        raise AssertionError("shared quant reached without swapped Linears")

    monkeypatch.setattr(g8, "shared_rotq_linears", boom)
    assert zf._patch_ff()
    ff = zmod.FeedForward(16, 32)
    x = torch.randn(3, 16)
    with torch.no_grad():
        assert torch.equal(ff(x), ff.w2(torch.nn.functional.silu(ff.w1(x)) * ff.w3(x)))


def test_shared_count_skips_densely_fused_and_unswapped(monkeypatch):
    blk = zmod.ZImageTransformerBlock(0, 64, 2, 2, 1e-5, True, modulation = True).eval()
    cls = zmod.ZSingleStreamAttnProcessor
    assert zf._shared_count(blk, cls) == 0
    monkeypatch.setattr(zf, "_swapped_rotated", lambda lin: True)
    assert zf._shared_count(blk, cls) == 1
    blk.attention.__dict__[zf._QKV_ATTR] = object()  # the dense fused QKV took this module
    assert zf._shared_count(blk, cls) == 0


def test_swiglu_kill_switch_keeps_the_separate_w2_quant(monkeypatch):
    calls: list = []
    _shared_as_modules(monkeypatch, calls)
    monkeypatch.setenv(zf.ZIMAGE_SWIGLU_ENV, "0")
    assert zf._patch_ff()
    ff = zmod.FeedForward(16, 32)
    x = torch.randn(3, 16)
    with torch.no_grad():
        assert torch.equal(ff(x), ff.w2(torch.nn.functional.silu(ff.w1(x)) * ff.w3(x)))
    assert calls == [2]
    monkeypatch.setattr(
        torch.compiler, "is_compiling", lambda: True
    )  # the fusion engages only while tracing
    with torch.no_grad():
        ff(x)
    assert calls == [2, 2]
    monkeypatch.delenv(zf.ZIMAGE_SWIGLU_ENV)
    assert zf._patch_ff()  # a later load re-reads the switch
    with torch.no_grad():
        ff(x)
    assert calls == [2, 2, 2, "swiglu"]


def test_swiglu_fusion_engages_only_while_compiling(monkeypatch):
    """Eager must not fuse SwiGLU: stock rounds the silu * mul product to bf16 before w2."""
    calls: list = []
    _shared_as_modules(monkeypatch, calls)
    monkeypatch.delenv(zf.ZIMAGE_SWIGLU_ENV, raising = False)
    assert zf._patch_ff() and zf._SWIGLU_OK["on"]
    ff = zmod.FeedForward(16, 32)
    x = torch.randn(3, 16)
    ref = ff.w2(torch.nn.functional.silu(ff.w1(x)) * ff.w3(x))
    with torch.no_grad():
        assert torch.equal(ff(x), ref)
    assert "swiglu" not in calls
    calls.clear()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with torch.no_grad():
        ff(x)
    assert calls == [2, "swiglu"]
    zf.uninstall()


def test_load_log_reports_mlp_sharing_and_swiglu(monkeypatch):
    from core.inference import diffusion_convrot_quant as cq
    from core.inference import diffusion_int8_fused

    blk = zmod.ZImageTransformerBlock(0, 64, 2, 2, 1e-5, True, modulation = True).eval()
    monkeypatch.setattr(zf, "_swapped_rotated", lambda lin: True)
    monkeypatch.setattr(diffusion_int8_fused, "resident_cuda_cards", lambda _root: [0])
    monkeypatch.setitem(zf._FUSION, 0, None)
    monkeypatch.delenv(zf.ZIMAGE_SWIGLU_ENV, raising = False)
    lines: list = []

    class Log:
        def info(self, fmt, *args):
            lines.append(fmt % args)

    for probed, want in ((True, "on (compiled path only)"), (False, "off (card probe)")):
        monkeypatch.setitem(cq._SWIGLU_DEVICE, 0, probed)
        monkeypatch.setattr(cq, "rotquant_swiglu_enabled", lambda: True)
        lines.clear()
        zf.install_modules(blk, Log(), fuse_qkv = False)
        assert (
            "1 share one ConvRot" in lines[-1]
            and "1 MLP(s) share the w1 / w3 act quant" in lines[-1]
        )
        assert lines[-1].endswith("SwiGLU-fused w2 quant " + want)
    monkeypatch.setenv(zf.ZIMAGE_SWIGLU_ENV, "0")
    zf.install_modules(blk, Log(), fuse_qkv = False)
    assert lines[-1].endswith("SwiGLU-fused w2 quant off (switch or FeedForward gating differs)")
    zf.uninstall()
