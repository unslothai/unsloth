# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The fp16 strided processor shares only the input to H3-Image's overflow-safe linears."""

import pytest

torch = pytest.importorskip("torch")


class _Base:
    _attention_backend = None
    _parallel_config = None


def _apply_rotary_emb(*args):
    raise AssertionError("no positions in this test")


@pytest.mark.parametrize("rows", [32, 35])
def test_fp16_shared_input_preserves_projected_rows(monkeypatch, rows):
    pytest.importorskip("torchao.kernel.intmm")
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_
    from torchao.quantization.quantize_ import common
    from core.inference import diffusion_convrot as rotation
    from core.inference import diffusion_minimax_h3_image as h
    from core.inference import video_minimax_h3_attn as attention

    torch.manual_seed(45)
    model = torch.nn.Module()
    a = torch.nn.Module()
    model.transformer_blocks = torch.nn.ModuleList([a])
    a.heads, a.fused_projections = 4, False
    a.norm_q = a.norm_k = torch.nn.Identity()
    a.to_out = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    names = ("to_q", "to_k", "to_v")
    for name in names:
        setattr(a, name, torch.nn.Linear(256, 256, bias = name != "to_k"))
    quantize_(model, Int8DynamicActivationInt8WeightConfig(version = 2))
    for name in names:
        rotation._install_rotation(getattr(a, name), 256)
    assert h.wrap_row_multiple(a, names) == 3
    assert h.int8_blocks_rescale_in_float32(model) == 3
    proc = attention.strided_processor_class(_Base)()
    proc._unsloth_native_default = True
    calls, products = [], []
    real = common._choose_quant_func_and_quantize_tensor

    def count(x, *args, **kwargs):
        calls.append(tuple(x.shape))
        return real(x, *args, **kwargs)

    def capture(q, k, v, **kwargs):
        products.append((q, k, v))
        return v

    monkeypatch.setattr(common, "_choose_quant_func_and_quantize_tensor", count)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", capture)
    monkeypatch.setenv(attention.SHARED_QKV_ENV, "1")
    with torch.no_grad():
        x = torch.randn(1, rows, 256).half() * 512
        monkeypatch.setenv(attention.SHARED_QKV_ENV, "0")
        proc(a, x)
        assert len(calls) == 3
        calls.clear()
        monkeypatch.setenv(attention.SHARED_QKV_ENV, "1")
        proc(a, x)
        assert calls == [(((rows + 31) // 32) * 32, 256)]
        for ref, got in zip(*products):
            assert torch.equal(ref, got) and torch.isfinite(got).all()
        calls.clear()
        monkeypatch.setattr(a.to_v.inner, "convrot_groupsize", 64)
        proc(a, x)
        assert len(calls) == 3
        calls.clear()
        monkeypatch.setattr(a.to_v.inner, "convrot_groupsize", 256)
        seen = []
        a.to_v.inner.register_forward_hook(lambda *_: seen.append(True))
        proc(a, x)
        assert seen == [True] and len(calls) == 3
