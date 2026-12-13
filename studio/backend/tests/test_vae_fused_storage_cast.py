# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LTX-2.5 low-RAM VAE: fused passes run on layerwise-cast (bf16 stored, float32 run) convs, and the untiled /
tiled decode planners price the float32 activations, not the bf16 weights."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")  # the cast hook is a diffusers hook

import torch.nn.functional as F

import core.inference.diffusion_vae_fused as fz
import core.inference.video_ltx25_lowram as lr
from core.inference import video_vae_untiled as U


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv3d(4, 4, 3, padding = 1)
        self.norm = torch.nn.LayerNorm(4)

    def forward(self, x):
        return self.conv(x)


def _hooked_block():
    torch.manual_seed(0)
    block = _Block().to(torch.bfloat16)
    pipe = type("P", (), {})()
    pipe.vae = block
    lr.upcast_compute_(pipe, torch.float32)
    assert block.conv.weight.dtype is torch.bfloat16 and block.norm.weight.dtype is torch.float32
    return block


def _fast(block):
    # what the fused passes do: read the conv weight directly, skipping the conv's own forward (and its hook)
    def fast(x):
        return F.conv3d(x, block.conv.weight, block.conv.bias, 1, 1)

    return fast


def test_hooked_conv_runs_fused_not_stock(monkeypatch):
    monkeypatch.delenv("UNSLOTH_VAE_FUSED_STORAGE_CAST", raising = False)
    block = _hooked_block()
    x = torch.randn(1, 4, 3, 5, 6)
    ref = block(x)  # stock: the hook casts per call
    fz._guard(block, _fast(block), fz._stock_forward(block), "conv", None)
    out = block(x)
    assert not getattr(block, "_unsloth_vae_fused_failed", False)
    assert out.dtype is torch.float32
    torch.testing.assert_close(out, ref, rtol = 0, atol = 0)
    # the stored weights are back at bf16 after the call
    assert block.conv.weight.dtype is torch.bfloat16 and block.conv.bias.dtype is torch.bfloat16


def test_kill_switch_keeps_the_stock_fallback(monkeypatch):
    monkeypatch.setenv("UNSLOTH_VAE_FUSED_STORAGE_CAST", "0")
    block = _hooked_block()
    x = torch.randn(1, 4, 3, 5, 6)
    ref = block(x)
    fz._guard(block, _fast(block), fz._stock_forward(block), "conv", None)
    torch.testing.assert_close(block(x), ref, rtol = 0, atol = 0)
    assert block._unsloth_vae_fused_failed


def test_weights_restored_when_the_fused_call_raises(monkeypatch):
    monkeypatch.delenv("UNSLOTH_VAE_FUSED_STORAGE_CAST", raising = False)
    block = _hooked_block()

    def boom(x):
        assert block.conv.weight.dtype is torch.float32  # cast for the call
        raise RuntimeError("fused kernel failed")

    fz._guard(block, boom, fz._stock_forward(block), "conv", None)
    out = block(torch.randn(1, 4, 3, 5, 6))
    assert out.dtype is torch.float32 and block._unsloth_vae_fused_failed
    assert block.conv.weight.dtype is torch.bfloat16 and block.conv.bias.dtype is torch.bfloat16


def test_unhooked_module_is_untouched():
    block = _Block()
    calls = []

    def fast(x):
        calls.append(block.conv.weight.dtype)
        return block.conv(x)

    fz._guard(block, fast, fz._stock_forward(block), "conv", None)
    block(torch.randn(1, 4, 3, 5, 6))
    assert calls == [torch.float32] and not getattr(block, "_unsloth_vae_fused_failed", False)


def _tiny_ltx2():
    from diffusers import AutoencoderKLLTX2Video

    from core.inference.video_ltx2 import _VIDEO_VAE_CONFIG

    torch.manual_seed(0)
    cfg = dict(_VIDEO_VAE_CONFIG)
    cfg.update(
        latent_channels = 16, block_out_channels = (32, 64, 128, 128), decoder_block_out_channels = (32, 64, 64, 128),
        layers_per_block = (1, 1, 1, 1, 1), decoder_layers_per_block = (1, 1, 1, 1, 1),
    )  # fmt: skip
    return AutoencoderKLLTX2Video(**cfg).eval()


def test_ltx2_decoder_fused_on_the_lowram_route_matches_dense_float32(monkeypatch):
    """The fused LTX-2 modules on a cast-hooked decoder (bf16 stored, float32 run) against the same fused modules on
    the same weights held at float32: the per-call cast is the only difference, so the decode is bit-identical."""
    monkeypatch.delenv("UNSLOTH_VAE_FUSED_STORAGE_CAST", raising = False)
    monkeypatch.setattr(fz, "runtime_ok", lambda: True)
    vae = _tiny_ltx2().to(torch.bfloat16)
    dense = _tiny_ltx2()
    dense.load_state_dict({k: t.float() for k, t in vae.state_dict().items()})
    pipe = type("P", (), {})()
    pipe.vae = vae
    lr.upcast_compute_(pipe, torch.float32)
    z = torch.randn(1, 16, 3, 3, 4)
    outs = []
    for m in (dense, vae):
        assert fz.install_ltx2_vae(m, None) > 0
        fz.ENGAGED.clear()
        with torch.no_grad():
            outs.append(m.decoder(z, None, causal = False))
        failed = [
            n for n, mod in m.named_modules() if getattr(mod, "_unsloth_vae_fused_failed", False)
        ]
        # norm_out's fused pass needs CUDA (its CPU reference recurses into the patched forward): stock on CPU
        assert failed in ([], ["decoder.norm_out"])
    assert fz.ENGAGED.get("storage_cast", 0) > 0
    assert outs[1].dtype is torch.float32
    torch.testing.assert_close(outs[1], outs[0], rtol = 0, atol = 0)
    assert all(
        p.dtype is torch.bfloat16
        for m in vae.decoder.modules()
        if isinstance(m, torch.nn.Conv3d)
        for p in m.parameters()
    )


def test_decoder_itemsize_is_the_compute_dtype_on_the_lowram_route(monkeypatch):
    monkeypatch.delenv("UNSLOTH_VIDEO_VAE_COMPUTE_ITEMSIZE", raising = False)
    vae = _tiny_ltx2().to(torch.bfloat16)
    assert U._decoder_itemsize(vae) == 2  # plain bf16: unchanged
    pipe = type("P", (), {})()
    pipe.vae = vae
    lr.upcast_compute_(pipe, torch.float32)
    assert (
        next(vae.decoder.parameters()).dtype is torch.bfloat16
    )  # the stored weight still reads 2 bytes
    assert U._decoder_itemsize(vae) == 4
    shape = (1, 128, 16, 16, 24)
    fam = "ltx-2.5"
    if U.untiled_decode_bytes(fam, shape, 2) is not None:
        assert U.untiled_decode_bytes(
            fam, shape, U._decoder_itemsize(vae)
        ) == 2 * U.untiled_decode_bytes(fam, shape, 2)
    from core.inference.video_ltx2_vae_tiles import _itemsize

    assert _itemsize(vae) == 4
    monkeypatch.setenv("UNSLOTH_VIDEO_VAE_COMPUTE_ITEMSIZE", "0")
    assert U._decoder_itemsize(vae) == 2


def test_float32_and_fp16_decoders_unchanged():
    assert U._decoder_itemsize(_tiny_ltx2()) == 4
    assert U._decoder_itemsize(_tiny_ltx2().half()) == 2


def test_a_compiled_unhooked_guard_does_not_recompile_on_its_second_call(monkeypatch):
    """Before: the first traced call filled the wrapper's lazy hook list, failing the guard on it, so every guarded
    module recompiled the enclosing graph on its second call."""
    monkeypatch.delenv("UNSLOTH_VAE_FUSED_STORAGE_CAST", raising = False)
    import torch._dynamo

    torch.manual_seed(0)
    ref_block = _Block()
    block = _Block()
    block.load_state_dict(ref_block.state_dict())
    # never called eagerly: the first call is the traced one
    fz._guard(block, _fast(block), fz._stock_forward(block), "conv", None)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    compiled = torch.compile(block, backend = backend, fullgraph = True, dynamic = False)
    x = torch.randn(1, 4, 3, 5, 6)
    with torch.inference_mode():
        ref = ref_block(x)
        outs = [compiled(x) for _ in range(3)]
    torch._dynamo.reset()
    assert len(graphs) == 1
    for out in outs:
        torch.testing.assert_close(out, ref, rtol = 0, atol = 0)
