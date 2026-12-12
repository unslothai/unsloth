# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 eager paths drop spent activations before the next wide op: the fused encoder's shortcut after its
residual add, the fused ViT decoder's Q / K / V and FC1 projection before the next block, and the row-modulated
block's attention output before its MLP. Outputs stay bit-identical to the stock forward."""

from __future__ import annotations

import copy
import sys
import types
import weakref
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for p in (_BACKEND, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("accelerate")

from core.inference import video_minimax_h3_vae as H  # noqa: E402
from core.inference import video_minimax_h3_rowmod as R  # noqa: E402


def _tiny_vae():
    import diffusers

    cls = getattr(diffusers, "AutoencoderKLMiniMaxH3", None)
    if cls is None:
        pytest.skip("diffusers without AutoencoderKLMiniMaxH3")
    torch.manual_seed(0)
    vae = cls(
        block_out_channels = (16, 32),
        layers_per_block = 2,
        spatial_downsample_factors = (2, 2),
        temporal_downsample_factors = (2, 1),
        norm_num_groups = 8,
        latent_channels = 8,
        decoder_num_layers = 3,
        decoder_num_attention_heads = 2,
        decoder_attention_head_dim = 16,
        decoder_num_register_tokens = 2,
        decoder_ffn_mult = 2,
        decoder_rope_dim_ratio = 0.75,
        clip_length = 9,
        token_drop = 1,
    ).eval()
    with torch.no_grad():
        for name, p in vae.named_parameters():
            if name.endswith("scale1") or name.endswith("scale2"):
                p.normal_(0, 0.5)
            elif name.endswith("bias"):
                p.normal_(0, 0.1)
    return vae


def _alive(refs):
    return sum(r() is not None for r in refs)


def test_fused_encoder_releases_each_shortcut_before_the_next_conv(monkeypatch):
    vae = _tiny_vae()
    fast = copy.deepcopy(vae)
    assert H._install_encoder(fast, fp16 = False)
    shortcuts, stale = [], []
    add, conv = H.add_residual, H._causal_conv

    def spy_add(out, out_bias, res, res_bias):
        shortcuts.append(weakref.ref(res))
        return add(out, out_bias, res, res_bias)

    def spy_conv(*args, **kwargs):
        stale.append(_alive(shortcuts))
        return conv(*args, **kwargs)

    monkeypatch.setattr(H, "add_residual", spy_add)
    monkeypatch.setattr(H, "_causal_conv", spy_conv)
    x = torch.randn(1, 3, 9, 24, 40)
    with torch.no_grad():
        ref = vae.encoder(x)
        got = fast.encoder(x)
    assert not getattr(fast.encoder, "_unsloth_fast_failed", False)
    assert len(shortcuts) == 4
    assert stale and max(stale) == 0, f"a spent shortcut was still alive at a later conv: {stale}"
    torch.testing.assert_close(got, ref, rtol = 1e-4, atol = 1e-4)


def test_fused_decoder_drops_qkv_and_the_wide_projection_before_the_next_block():
    vae = _tiny_vae()
    fast = copy.deepcopy(vae)
    assert H._install_decoder(fast)
    spent, seen = [], []

    def keep(_m, _args, out):
        spent.append(weakref.ref(out))

    def check(_m, _args):
        seen.append(_alive(spent))

    for block in fast.decoder.transformer_blocks:
        for lin in (block.attn.to_q, block.attn.to_k, block.attn.to_v, block.ff.net[0].proj):
            lin.register_forward_hook(keep)
        # every Q / K / V and every earlier FC1 output must be gone when FC1 / FC2 run
        block.ff.net[0].proj.register_forward_pre_hook(check)
    z = torch.randn(1, 8, 3, 4, 5)
    with torch.no_grad():
        ref = vae.decoder(z)
        got = fast.decoder(z)
    assert not getattr(fast.decoder, "_unsloth_fast_failed", False)
    assert len(seen) == len(fast.decoder.transformer_blocks)
    assert max(seen) == 0, f"spent Q / K / V or FC1 outputs alive at FC1: {seen}"
    torch.testing.assert_close(got, ref, rtol = 1e-4, atol = 1e-4)


def _image_block():
    import _minimax_h3_image_tiny as tiny

    from core.inference import diffusion_minimax_h3_image as h3i

    cfg = h3i.transformer_config_from_native(tiny.TINY_TRANSFORMER_NATIVE)
    torch.manual_seed(0)
    model = h3i.transformer_class()(**cfg).eval()
    tiny.randomize(model, 0)
    return model


@pytest.mark.parametrize("batch", [1, 3])
def test_row_mod_block_frees_the_attention_output_before_its_mlp(batch):
    from core.inference import diffusion_minimax_h3_image_batch as B

    model = _image_block()
    block = model.transformer_blocks[0]
    assert R.matches_stock_block(block)
    hidden = int(model.config.hidden_size)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(batch, 9, hidden, generator = g)
    temb = torch.randn(6, block.adaln_proj.linear.in_features, generator = g)
    idx = torch.randint(0, 6, (9,), generator = g)
    rope = model.rope(torch.randn(9, 3, generator = g).double())
    attn_refs, at_ff = [], []
    h1 = block.attn.register_forward_hook(lambda _m, _a, out: attn_refs.append(weakref.ref(out)))
    h2 = block.ff.register_forward_pre_hook(lambda _m, _a: at_ff.append(_alive(attn_refs)))
    with torch.no_grad():
        want = block(x, temb, idx, rope)
        fwd = B._batched_row_mod_block_forward if batch > 1 else R._row_mod_block_forward
        attn_refs.clear(), at_ff.clear()
        got = types.MethodType(fwd, block)(x, temb, idx, rope)
    h1.remove(), h2.remove()
    assert at_ff == [0], "the attention output was still alive when the MLP ran"
    assert torch.equal(want, got)
