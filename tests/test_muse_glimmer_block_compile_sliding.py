# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Muse Glimmer / Muse Spark sliding layers route through block compile's prechecked sliding fast paths."""

import importlib.util
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

_PATH = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_block_compile.py")
_SPEC = importlib.util.spec_from_file_location("_u_block_compile_muse_sliding", _PATH)
M = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = M
_SPEC.loader.exec_module(M)


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in (
        "UNSLOTH_BLOCK_COMPILE",
        "UNSLOTH_COMPILE_DISABLE",
        "UNSLOTH_FORCE_FLOAT32",
        "UNSLOTH_BLOCK_SLIDING_KERNEL",
    ):
        monkeypatch.delenv(key, raising = False)


def _muse_layer(
    cls_name = "MuseGlimmerTextAttention",
    window = 64,
    head_dim = 128,
    local = True,
):
    attn_cls = type(
        cls_name,
        (torch.nn.Module,),
        {
            "is_local_attention": local,
            "sliding_window": window if local else None,
            "is_causal": True,
            "training": True,
            "head_dim": head_dim,
        },
    )
    attn = attn_cls()
    layer = torch.nn.Module()
    layer.self_attn = attn
    return layer, attn


def _window_mask(length, window, *real):
    i = torch.arange(length)
    band = (i <= i[:, None]) & (i > i[:, None] - window)
    return torch.stack([band & (i >= start) & (i < end) for start, end in real])[:, None]


@pytest.mark.parametrize("cls_name", ["MuseGlimmerTextAttention", "MuseSparkTextAttention"])
def test_sliding_window_and_precheck_cover_muse_text_attention(monkeypatch, cls_name):
    scans = []
    monkeypatch.setattr(M, "_BAND_CHECK", [lambda mask, S, w: scans.append((S, w)) or True])
    monkeypatch.setattr(M, "_band_kernel_ready", lambda layer, h: True)

    layer, _ = _muse_layer(cls_name = cls_name, window = 64, head_dim = 128, local = True)
    assert M._sliding_window(layer) == 64

    short = torch.zeros(1, 1, 32, 32, dtype = torch.bool)
    long = torch.zeros(1, 1, 96, 96, dtype = torch.bool)
    hidden = torch.zeros(1, 96, 16, dtype = torch.bfloat16)
    M._precheck_band(layer, 32, (), {"attention_mask": short}, hidden[:, :32])
    M._precheck_band(layer, 96, (long,), {}, hidden)
    assert short._unsloth_block_band is True and short._unsloth_block_long_band is False
    assert long._unsloth_block_band is False and long._unsloth_block_long_band is True
    assert scans == [(32, 64), (96, 64)]

    full_layer, _ = _muse_layer(cls_name = cls_name, window = 64, head_dim = 128, local = False)
    assert M._sliding_window(full_layer) is None


def test_non_muse_or_vision_local_attention_is_not_routed():
    vision_layer, vision_attn = _muse_layer(
        cls_name = "MuseGlimmerVisionAttention", window = 64, head_dim = 64, local = True
    )
    neomme_layer, neomme_attn = _muse_layer(
        cls_name = "NeoMMEAttention", window = 64, head_dim = 64, local = True
    )
    assert M._sliding_window(vision_layer) is None
    assert M._sliding_window(neomme_layer) is None
    assert not M._is_block_sliding_router_module(vision_attn)
    assert not M._is_block_sliding_router_module(neomme_attn)


def test_stacked_zoo_routers_unwrap_to_plain_sdpa_and_route_muse_glimmer(monkeypatch):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    band_mod = types.ModuleType("fake_band_muse")
    band_mod._mask_is_plain_band = lambda mask, S, w: True
    gemma_mod = types.ModuleType("fake_gemma4_flash_muse")
    muse_mod = types.ModuleType("fake_muse_banded_muse")

    calls = {"plain": 0, "gemma_router": 0, "muse_router": 0}

    def plain_sdpa(module, q, k, v, mask, **kw):
        calls["plain"] += 1
        return "plain", None

    def gemma_router(module, q, k, v, mask, **kw):
        calls["gemma_router"] += 1
        return plain_sdpa(module, q, k, v, mask, **kw)

    def muse_router(module, q, k, v, mask, **kw):
        calls["muse_router"] += 1
        return gemma_router(module, q, k, v, mask, **kw)

    gemma_router._unsloth_gemma4_flash = True
    gemma_router.__module__ = gemma_mod.__name__
    gemma_mod._ORIG_SDPA = [plain_sdpa]

    muse_router._unsloth_gemma4_flash = True
    muse_router._unsloth_muse_glimmer_banded = True
    muse_router.__module__ = muse_mod.__name__
    muse_mod._ORIG_SDPA = [gemma_router]

    for mod in (band_mod, gemma_mod, muse_mod):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(M, "_BAND_MODULE", band_mod.__name__)
    monkeypatch.setattr(M, "_FLASH_MODULE", gemma_mod.__name__)
    monkeypatch.setattr(M, "_MUSE_BAND_MODULE", muse_mod.__name__)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", muse_router)

    M._gemma4_router_hook()
    wrapped = ALL_ATTENTION_FUNCTIONS["sdpa"]
    assert wrapped is not muse_router and wrapped._unsloth_block_band
    assert wrapped._unsloth_muse_glimmer_banded and wrapped._unsloth_gemma4_flash

    _, attn = _muse_layer("MuseGlimmerTextAttention", window = 32, head_dim = 16, local = True)
    q = torch.randn(1, 4, 32, 16, dtype = torch.bfloat16)
    kv = torch.randn(1, 2, 32, 16, dtype = torch.bfloat16)
    short_mask = torch.ones(1, 1, 32, 32, dtype = torch.bool).tril()
    short_mask._unsloth_block_band = True

    kernel_calls = []
    monkeypatch.setattr(
        M,
        "_band_kernel_attention",
        lambda q, k, v, w, s: kernel_calls.append((q.shape, k.shape, w, s)) or "interval_kernel",
    )
    monkeypatch.setattr(M, "_band_kernel_checked", lambda q: True)

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    M._IN_BLOCK[0] = M._FULL
    try:
        # 1. S <= window: causal GQA SDPA without 16x KV repeat or 4D mask.
        out, _ = wrapped(attn, q, kv, kv, short_mask, scaling = 0.25)
        want = torch.nn.functional.scaled_dot_product_attention(
            q, kv, kv, is_causal = True, scale = 0.25, enable_gqa = True
        ).transpose(1, 2)
        torch.testing.assert_close(out, want)

        # 2. S > window with verified long band: O(S * w) interval kernel.
        ql = torch.randn(1, 4, 96, 16, dtype = torch.bfloat16)
        kvl = torch.randn(1, 2, 96, 16, dtype = torch.bfloat16)
        long_mask = torch.ones(1, 1, 96, 96, dtype = torch.bool)
        long_mask._unsloth_block_long_band = True
        assert wrapped(attn, ql, kvl, kvl, long_mask, scaling = 0.25)[0] == "interval_kernel"
        assert kernel_calls == [(ql.shape, kvl.shape, 32, 0.25)]

        # 3. Declined band falls straight to plain_sdpa without tracing zoo's eager routers.
        long_mask._unsloth_block_long_band = False
        assert wrapped(attn, ql, kvl, kvl, long_mask, scaling = 0.25)[0] == "plain"
        assert calls == {"plain": 1, "gemma_router": 0, "muse_router": 0}
    finally:
        M._IN_BLOCK[0] = M._OFF


def test_muse_glimmer_padded_batches_attach_segments(monkeypatch):
    layer, _ = _muse_layer("MuseGlimmerTextAttention", window = 8, head_dim = 16, local = True)
    monkeypatch.setattr(M, "_segments_supported", lambda *args: True)
    hidden = torch.zeros(2, 20, 4, dtype = torch.bfloat16)
    # Row 0 is left-padded by 6 tokens, row 1 is right-padded to 14 tokens.
    mask = _window_mask(20, 8, (6, 20), (0, 14))
    mask._unsloth_block_band = False
    mask._unsloth_block_long_band = False
    out_kwargs = M._segment_mask(layer, hidden, {"attention_mask": mask})
    view = out_kwargs["attention_mask"]
    assert view is not mask and view.data_ptr() == mask.data_ptr()
    assert view._unsloth_block_segments.tolist() == [0, 6, 20, 40]


@pytest.mark.skipif(
    not M._torch_supported(), reason = "decoder layers are compiled from torch 2.7 on"
)
def test_tiny_muse_glimmer_block_compile_engages_gqa_flash_and_keeps_graphs(monkeypatch):
    pytest.importorskip("triton")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "MuseGlimmerTextConfig"):
        pytest.skip("this transformers has no Muse Glimmer")
    pytest.importorskip("unsloth_zoo")
    from torch._dynamo.testing import CompileCounter
    from transformers.models.muse_glimmer import modeling_muse_glimmer
    from unsloth.models import _block_compile as B
    from unsloth.models.muse_glimmer import muse_glimmer_causal_lm

    MuseGlimmerForCausalLM = muse_glimmer_causal_lm()

    name = "create_sliding_window_causal_mask"
    builder = torch.compile(getattr(modeling_muse_glimmer, name), backend = "eager", dynamic = True)
    monkeypatch.setattr(modeling_muse_glimmer, name, builder)

    config = transformers.MuseGlimmerTextConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        sliding_window = 16,
        layer_types = [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        layer_rope_theta = [10000.0, 10000.0, 10000.0, 0.0],
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
        attn_implementation = "sdpa",
    )

    torch.manual_seed(0)
    ref_model = MuseGlimmerForCausalLM(config).float().train()
    torch._dynamo.reset()
    model = MuseGlimmerForCausalLM(config).float().train()
    model.load_state_dict(ref_model.state_dict())

    sdpa_records = []
    real_sdpa = torch.nn.functional.scaled_dot_product_attention

    def spy_sdpa(
        q,
        k,
        v,
        attn_mask = None,
        dropout_p = 0.0,
        is_causal = False,
        scale = None,
        enable_gqa = False,
    ):
        sdpa_records.append((k.shape[1], attn_mask is None, bool(is_causal), bool(enable_gqa)))
        return real_sdpa(
            q,
            k,
            v,
            attn_mask = attn_mask,
            dropout_p = dropout_p,
            is_causal = is_causal,
            scale = scale,
            enable_gqa = enable_gqa,
        )

    # Another test file may have hooked the shared router from its own copy of this module.
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    router = ALL_ATTENTION_FUNCTIONS["sdpa"]
    if getattr(router, "_unsloth_block_band", False) and B._BAND_CHECK[0] is None:
        monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", router.__wrapped__)

    counter, real_compile = CompileCounter(), torch.compile
    with monkeypatch.context() as patch:
        patch.setattr(B, "_CUDAGRAPH_MODE", "off")
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(
            torch,
            "compile",
            lambda fn, **kwargs: real_compile(fn, backend = counter, fullgraph = False, dynamic = None),
        )
        B.patch_block_compile(model)

    # At seq_len == sliding_window (16), create_sliding_window_causal_mask builds a 4D (B, 1, 16, 16) mask.
    ids = torch.randint(3, 64, (2, 16))
    am = torch.ones_like(ids)
    ref_loss = ref_model(input_ids = ids, attention_mask = am, labels = ids, use_cache = False).loss
    ref_loss.backward()

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy_sdpa)
    loss = model(input_ids = ids, attention_mask = am, labels = ids, use_cache = False).loss
    loss.backward()
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", real_sdpa)

    torch.testing.assert_close(loss, ref_loss, rtol = 1e-5, atol = 1e-5)
    for (n1, p1), (_, p2) in zip(ref_model.named_parameters(), model.named_parameters()):
        if p1.grad is not None:
            torch.testing.assert_close(p2.grad, p1.grad, rtol = 1e-4, atol = 1e-4, msg = n1)

    # Every layer (3 sliding + 1 full) ran native 2-KV-head GQA causal SDPA with mask=None, not 4-head repeat_kv + 4D mask.
    assert len(sdpa_records) == 4
    assert all(rec == (2, True, True, True) for rec in sdpa_records), sdpa_records

    # Padded batches followed by unpadded batches settle flags without recompiling new graphs.
    torch._dynamo.reset()
    model2 = MuseGlimmerForCausalLM(config).float().train()
    with monkeypatch.context() as patch:
        patch.setattr(B, "_CUDAGRAPH_MODE", "off")
        patch.setattr(torch.cuda, "is_available", lambda: True)
        B.patch_block_compile(model2)

    start_frames = counter.frame_count

    def step(lengths):
        L = max(lengths)
        m = (torch.arange(L)[None] < torch.tensor(lengths)[:, None]).long()
        x = torch.randint(3, 64, (2, L)) * m
        y = x.masked_fill(m == 0, -100)
        model2.zero_grad()
        model2(input_ids = x, attention_mask = m, labels = y, use_cache = False).loss.backward()

    for lengths in ([16, 11], [14, 16]):
        step(lengths)
    before = counter.frame_count
    assert before > start_frames
    for lengths in ([16, 16], [15, 12], [14, 14]):
        step(lengths)
    torch._dynamo.reset()
    assert counter.frame_count == before
