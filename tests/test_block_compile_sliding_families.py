# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import importlib.util
import inspect
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

_PATH = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_block_compile.py")
_SPEC = importlib.util.spec_from_file_location("_u_block_compile_sliding_families", _PATH)
M = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = M
_SPEC.loader.exec_module(M)


@pytest.fixture(autouse = True)
def _clean_sliding_env(monkeypatch):
    for key in (
        "UNSLOTH_BLOCK_COMPILE",
        "UNSLOTH_COMPILE_DISABLE",
        "UNSLOTH_FORCE_FLOAT32",
        "UNSLOTH_BLOCK_SLIDING",
        "UNSLOTH_BLOCK_MUSE_SLIDING",
        "UNSLOTH_BLOCK_SLIDING_KERNEL",
    ):
        monkeypatch.delenv(key, raising = False)


def _clean_router(monkeypatch, block_compile):
    """Another test file's copy of _block_compile may have left its router installed."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    zoo = importlib.import_module(block_compile._FLASH_MODULE)
    monkeypatch.setattr(zoo, "_ORIG_SDPA", [None])
    monkeypatch.setattr(block_compile, "_BAND_CHECK", [None])
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", sdpa_attention_forward)
    zoo.patch_gemma4_flash_sliding()


def _window_mask(length, window, *real):
    idx = torch.arange(length)
    band = (idx <= idx[:, None]) & (idx > idx[:, None] - window)
    return torch.stack([band & (idx >= start) & (idx < end) for start, end in real])[:, None]


def _make_attn(
    cls_name,
    *,
    config = None,
    **attrs,
):
    cls = type(cls_name, (torch.nn.Module,), {"is_causal": True, "training": True})
    attn = cls()
    if config is not None:
        attn.config = config
    for key, value in attrs.items():
        setattr(attn, key, value)
    layer = torch.nn.Module()
    layer.self_attn = attn
    return layer, attn


def test_sliding_window_resolution_across_decoder_conventions_and_exclusions(monkeypatch):
    cfg = types.SimpleNamespace(
        sliding_window = 64,
        layer_types = ["sliding_attention", "full_attention"],
        attn_logit_softcapping = None,
    )

    olmo_slide, olmo_attn = _make_attn(
        "Olmo3Attention",
        config = cfg,
        attention_type = "sliding_attention",
        sliding_window = 64,
        head_dim = 128,
    )
    olmo_full, olmo_full_attn = _make_attn(
        "Olmo3Attention",
        config = cfg,
        attention_type = "full_attention",
        sliding_window = None,
        head_dim = 128,
    )
    assert M._sliding_window(olmo_slide) == 64
    assert M._is_block_sliding_router_module(olmo_attn)
    assert M._sliding_window(olmo_full) is None
    assert not M._is_block_sliding_router_module(olmo_full_attn)

    # Cohere2 sets self.sliding_window = None on full_attention layers while config.sliding_window = 64.
    cohere_slide, cohere_attn = _make_attn(
        "Cohere2Attention", config = cfg, sliding_window = 64, head_dim = 128
    )
    cohere_full, cohere_full_attn = _make_attn(
        "Cohere2Attention", config = cfg, sliding_window = None, head_dim = 128
    )
    assert M._sliding_window(cohere_slide) == 64
    assert M._is_block_sliding_router_module(cohere_attn)
    assert M._sliding_window(cohere_full) is None
    assert not M._is_block_sliding_router_module(cohere_full_attn)

    # Exaone4 sets self.sliding_window = 64 on every layer and gates via self.is_sliding.
    exa_slide, exa_attn = _make_attn(
        "Exaone4Attention",
        config = cfg,
        is_sliding = True,
        sliding_window = 64,
        head_dim = 128,
    )
    exa_full, exa_full_attn = _make_attn(
        "Exaone4Attention",
        config = cfg,
        is_sliding = False,
        sliding_window = 64,
        head_dim = 128,
    )
    assert M._sliding_window(exa_slide) == 64
    assert M._is_block_sliding_router_module(exa_attn)
    assert M._sliding_window(exa_full) is None
    assert not M._is_block_sliding_router_module(exa_full_attn)

    # Mistral / Ministral3 / Phi3 keep sliding_window on config rather than self.sliding_window.
    mistral_cfg = types.SimpleNamespace(sliding_window = 48, attn_logit_softcapping = None)
    mistral_layer, mistral_attn = _make_attn(
        "MistralAttention", config = mistral_cfg, layer_idx = 0, head_dim = 128
    )
    phi3_off_layer, phi3_off_attn = _make_attn(
        "Phi3Attention",
        config = types.SimpleNamespace(sliding_window = None),
        layer_idx = 0,
        head_dim = 128,
    )
    mixed_cfg_slide, mixed_cfg_slide_attn = _make_attn(
        "Ministral3Attention", config = cfg, layer_idx = 0, head_dim = 128
    )
    mixed_cfg_full, mixed_cfg_full_attn = _make_attn(
        "Ministral3Attention", config = cfg, layer_idx = 1, head_dim = 128
    )
    assert M._sliding_window(mistral_layer) == 48
    assert M._is_block_sliding_router_module(mistral_attn)
    assert M._sliding_window(phi3_off_layer) is None
    assert not M._is_block_sliding_router_module(phi3_off_attn)
    assert M._sliding_window(mixed_cfg_slide) == 64
    assert M._is_block_sliding_router_module(mixed_cfg_slide_attn)
    assert M._sliding_window(mixed_cfg_full) is None
    assert not M._is_block_sliding_router_module(mixed_cfg_full_attn)
    assert M._layer_kind(mixed_cfg_slide) != M._layer_kind(mixed_cfg_full)

    # Gemma3n text sliding layers qualify under SDPA.
    g3n_layer, g3n_attn = _make_attn(
        "Gemma3nTextAttention",
        config = cfg,
        layer_type = "sliding_attention",
        is_sliding = True,
        sliding_window = 32,
        head_dim = 256,
    )
    assert M._sliding_window(g3n_layer) == 32
    assert M._is_block_sliding_router_module(g3n_attn)

    # Exclusions: softcapping, sinks, non-causal, vision/encoder/NeoMME, and use_sliding_window=False.
    for bad_layer, bad_attn in (
        _make_attn(
            "Gemma2Attention",
            sliding_window = 64,
            attn_logit_softcapping = 50.0,
            head_dim = 256,
        ),
        _make_attn(
            "GptOssAttention",
            sliding_window = 64,
            sinks = torch.zeros(4),
            head_dim = 64,
        ),
        _make_attn(
            "DiffusionGemmaDecoderTextAttention",
            sliding_window = 64,
            is_causal = False,
            head_dim = 128,
        ),
        _make_attn(
            "Qwen2VisionAttention",
            sliding_window = 64,
            head_dim = 64,
        ),
        _make_attn(
            "Qwen2Attention",
            config = types.SimpleNamespace(sliding_window = 64, use_sliding_window = False),
            head_dim = 128,
        ),
    ):
        assert M._sliding_window(bad_layer) is None
        assert not M._is_block_sliding_router_module(bad_attn)

    monkeypatch.setattr(M, "_BLOCK_SLIDING", False)
    assert not M._is_block_sliding_router_module(olmo_attn)
    # The switch is for the families added here: Gemma 4 keeps its route.
    _, gemma4 = _make_attn("Gemma4TextAttention", is_sliding = True, sliding_window = 32)
    assert M._is_block_sliding_router_module(gemma4)


@pytest.mark.parametrize(
    "cls_name,attrs",
    [
        ("Olmo3Attention", {"attention_type": "sliding_attention", "sliding_window": 32}),
        ("Cohere2Attention", {"sliding_window": 32}),
        ("Exaone4Attention", {"is_sliding": True, "sliding_window": 32}),
        (
            "MistralAttention",
            {"config": types.SimpleNamespace(sliding_window = 32, _attn_implementation = "sdpa")},
        ),
        ("Gemma3nTextAttention", {"is_sliding": True, "sliding_window": 32}),
    ],
)
def test_compiled_router_dispatches_causal_interval_and_segments_for_sliding_families(
    monkeypatch, cls_name, attrs
):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    band_mod = types.ModuleType("fake_band_families")
    band_mod._mask_is_plain_band = lambda mask, S, w: True
    flash_mod = types.ModuleType("fake_flash_families")
    plain_calls, interval_calls, segment_calls = [], [], []

    def plain_sdpa(module, q, k, v, mask, **kw):
        plain_calls.append(mask)
        return "plain", None

    def zoo_router(module, q, k, v, mask, **kw):
        return plain_sdpa(module, q, k, v, mask, **kw)

    zoo_router._unsloth_gemma4_flash = True
    zoo_router.__module__ = flash_mod.__name__
    flash_mod._ORIG_SDPA = [plain_sdpa]

    monkeypatch.setitem(sys.modules, band_mod.__name__, band_mod)
    monkeypatch.setitem(sys.modules, flash_mod.__name__, flash_mod)
    monkeypatch.setattr(M, "_BAND_MODULE", band_mod.__name__)
    monkeypatch.setattr(M, "_FLASH_MODULE", flash_mod.__name__)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", zoo_router)

    M._gemma4_router_hook()
    wrapped = ALL_ATTENTION_FUNCTIONS["sdpa"]

    layer, attn = _make_attn(cls_name, head_dim = 16, **attrs)
    assert M._sliding_window(layer) == 32

    monkeypatch.setattr(M, "_segments_supported", lambda *args: True)
    hidden = torch.zeros(2, 20, 4, dtype = torch.bfloat16)
    padded = _window_mask(20, 32, (4, 20), (0, 14))
    padded._unsloth_block_band = False
    padded._unsloth_block_long_band = False
    seg_view = M._segment_mask(layer, hidden, {"attention_mask": padded})["attention_mask"]
    assert seg_view._unsloth_block_segments.tolist() == [0, 4, 20, 40]

    monkeypatch.setattr(
        M,
        "_band_kernel_attention",
        lambda q, k, v, w, s: interval_calls.append((q.shape[2], w, s)) or "interval",
    )
    monkeypatch.setattr(
        M,
        "_segment_attention",
        lambda q, k, v, seg, w, s: segment_calls.append((seg.tolist(), w)) or "segment",
    )
    monkeypatch.setattr(M, "_band_kernel_checked", lambda q: True)

    q_short = torch.randn(1, 4, 24, 16, dtype = torch.bfloat16)
    kv_short = torch.randn(1, 1, 24, 16, dtype = torch.bfloat16)
    short_mask = torch.ones(1, 1, 24, 24, dtype = torch.bool).tril()
    M._precheck_band(layer, 24, (), {"attention_mask": short_mask})
    assert short_mask._unsloth_block_band is True

    q_long = torch.randn(1, 4, 64, 16, dtype = torch.bfloat16)
    kv_long = torch.randn(1, 1, 64, 16, dtype = torch.bfloat16)
    long_mask = torch.ones(1, 1, 64, 64, dtype = torch.bool)
    monkeypatch.setattr(M, "_band_kernel_ready", lambda l, h: True)
    M._precheck_band(layer, 64, (), {"attention_mask": long_mask}, hidden)
    assert long_mask._unsloth_block_long_band is True

    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    M._IN_BLOCK[0] = M._FULL
    try:
        out, _ = wrapped(attn, q_short, kv_short, kv_short, short_mask, scaling = 0.25)
        want = torch.nn.functional.scaled_dot_product_attention(
            q_short, kv_short, kv_short, is_causal = True, scale = 0.25, enable_gqa = True
        ).transpose(1, 2)
        torch.testing.assert_close(out, want)

        q_seg = torch.randn(2, 4, 20, 16, dtype = torch.bfloat16)
        kv_seg = torch.randn(2, 1, 20, 16, dtype = torch.bfloat16)
        assert wrapped(attn, q_seg, kv_seg, kv_seg, seg_view, scaling = 0.25)[0] == "segment"
        assert segment_calls == [([0, 4, 20, 40], 32)]

        assert wrapped(attn, q_long, kv_long, kv_long, long_mask, scaling = 0.25)[0] == "interval"
        assert interval_calls == [(64, 32, 0.25)]
        assert plain_calls == []
    finally:
        M._IN_BLOCK[0] = M._OFF


def test_padded_rows_without_a_head_dim_keep_their_mask():
    layer, attn = _make_attn("Dots3NoteTextAttention", sliding_window = 32)
    assert M._is_block_sliding_router_module(attn) and not hasattr(attn, "head_dim")
    padded = _window_mask(20, 32, (4, 20), (0, 14))
    padded._unsloth_block_band = padded._unsloth_block_long_band = False
    kwargs = {"attention_mask": padded}
    hidden = torch.zeros(2, 20, 4, dtype = torch.bfloat16)
    assert M._segment_mask(layer, hidden, kwargs) is kwargs


@pytest.mark.skipif(
    not M._torch_supported(), reason = "decoder layers are compiled from torch 2.7 on"
)
def test_olmo3_block_compile_uses_unmasked_gqa_sdpa_and_matches_gradients(monkeypatch):
    pytest.importorskip("triton")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Olmo3Config"):
        pytest.skip(reason = "this transformers has no Olmo3")
    pytest.importorskip("unsloth_zoo")
    from torch._dynamo.testing import CompileCounter
    from transformers.models.olmo3 import modeling_olmo3
    from unsloth.models import _block_compile as B

    # Simulate patch_transformers_masks(): compiled create_sliding_window_causal_mask always returns a 4D bool mask.
    orig_sw = modeling_olmo3.create_sliding_window_causal_mask
    sig = inspect.signature(orig_sw).parameters
    embed_kw = "inputs_embeds" if "inputs_embeds" in sig else "input_embeds"

    def materialised_sliding_mask(**kwargs):
        embeds = kwargs[embed_kw]
        bsz, seq = embeds.shape[:2]
        window = kwargs["config"].sliding_window
        am = kwargs.get("attention_mask")
        idx = torch.arange(seq, device = embeds.device)
        band = (idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - window)
        if isinstance(am, torch.Tensor) and am.dim() == 2:
            valid = am.bool()
            mask = band[None, None] & valid[:, None, None, :]
            own = torch.eye(seq, dtype = torch.bool, device = embeds.device)[None, None]
            empty = ~mask.any(dim = -1, keepdim = True)
            return torch.where(empty, own, mask)
        return band[None, None].expand(bsz, 1, seq, seq).contiguous()

    monkeypatch.setattr(
        modeling_olmo3, "create_sliding_window_causal_mask", materialised_sliding_mask
    )

    config = transformers.Olmo3Config(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 1,
        head_dim = 8,
        sliding_window = 16,
        layer_types = [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
        attn_implementation = "sdpa",
    )

    torch.manual_seed(0)
    ref_model = transformers.Olmo3ForCausalLM(config).float().train()
    torch._dynamo.reset()
    model = transformers.Olmo3ForCausalLM(config).float().train()
    model.load_state_dict(ref_model.state_dict())

    _clean_router(monkeypatch, B)
    counter, real_compile = CompileCounter(), torch.compile
    with monkeypatch.context() as patch:
        patch.setattr(B, "_CUDAGRAPH_MODE", "off")
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(
            torch,
            "compile",
            lambda fn, **kw: real_compile(fn, backend = counter, fullgraph = False, dynamic = None),
        )
        B.patch_block_compile(model)

    ids = torch.randint(3, 64, (2, 12))
    am = torch.ones_like(ids)
    ref_loss = ref_model(input_ids = ids, attention_mask = am, labels = ids, use_cache = False).loss
    ref_loss.backward()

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

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy_sdpa)
    loss = model(input_ids = ids, attention_mask = am, labels = ids, use_cache = False).loss
    loss.backward()
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", real_sdpa)

    torch.testing.assert_close(loss, ref_loss, rtol = 1e-5, atol = 1e-5)
    for (n1, p1), (_, p2) in zip(ref_model.named_parameters(), model.named_parameters()):
        if p1.grad is not None:
            torch.testing.assert_close(p2.grad, p1.grad, rtol = 1e-4, atol = 1e-4, msg = n1)

    # All 4 layers (3 sliding + 1 full) must run unmasked GQA SDPA (kv_heads=1, no 4x repeat_kv, is_causal=True).
    assert len(sdpa_records) == 4
    assert all(rec == (1, True, True, True) for rec in sdpa_records), sdpa_records


@pytest.mark.skipif(
    not M._torch_supported(), reason = "decoder layers are compiled from torch 2.7 on"
)
@pytest.mark.parametrize("length,padding,route", [(12, 4, "segments"), (24, 0, "interval")])
def test_every_sliding_layer_of_a_compiled_olmo3_takes_the_fast_route(
    monkeypatch, length, padding, route
):
    pytest.importorskip("triton")
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Olmo3Config"):
        pytest.skip(reason = "this transformers has no Olmo3")
    pytest.importorskip("unsloth_zoo")
    from unsloth.models import _block_compile as B

    window = 16
    config = transformers.Olmo3Config(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 1,
        head_dim = 8,
        sliding_window = window,
        layer_types = ["sliding_attention"] * 3 + ["full_attention"],
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
        attn_implementation = "sdpa",
    )
    torch.manual_seed(0)
    ref_model = transformers.Olmo3ForCausalLM(config).to(torch.bfloat16).train()
    torch._dynamo.reset()
    model = transformers.Olmo3ForCausalLM(config).to(torch.bfloat16).train()
    model.load_state_dict(ref_model.state_dict())

    routes = []

    def attend(name, q, k, v, mask, scale):
        routes.append(name)
        k, v = (x.repeat_interleave(q.shape[1] // k.shape[1], 1) for x in (k, v))
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, mask, scale = scale)
        return out.transpose(1, 2).contiguous()

    def band(size):
        return _window_mask(size, window, (0, size))

    @torch.compiler.disable
    def segments(q, k, v, bounds, _window, scale):
        batch, size = q.shape[0], q.shape[2]
        owner = torch.bucketize(torch.arange(batch * size), bounds.long(), right = True)
        owner = owner.view(batch, size)
        same = owner[:, :, None] == owner[:, None, :]
        return attend("segments", q, k, v, same[:, None] & band(size), scale)

    @torch.compiler.disable
    def interval(q, k, v, _window, scale):
        return attend("interval", q, k, v, band(q.shape[2]), scale)

    monkeypatch.setattr(B, "_segments_supported", lambda *args: True)
    monkeypatch.setattr(B, "_segment_attention", segments)
    monkeypatch.setattr(B, "_band_kernel_ready", lambda *args: True)
    monkeypatch.setattr(B, "_band_kernel_checked", lambda q: True)
    monkeypatch.setattr(B, "_band_kernel_attention", interval)
    _clean_router(monkeypatch, B)
    real_compile = torch.compile
    with monkeypatch.context() as patch:
        patch.setattr(B, "_CUDAGRAPH_MODE", "off")
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(torch, "compile", lambda fn, **kw: real_compile(fn, backend = "eager"))
        B.patch_block_compile(model)

    ids = torch.randint(3, 64, (2, length))
    mask = torch.ones_like(ids)
    mask[0, :padding] = 0
    batch = dict(
        input_ids = ids,
        attention_mask = mask,
        labels = ids.masked_fill(mask == 0, -100),
        use_cache = False,
    )
    ref_loss = ref_model(**batch).loss
    ref_loss.backward()
    model(**batch)  # the first call of a layer may run it twice (the trial)
    routes.clear()
    loss = model(**batch).loss
    assert routes == [route] * 3
    loss.backward()
    torch.testing.assert_close(loss, ref_loss)
    for (name, want), got in zip(ref_model.named_parameters(), model.parameters()):
        torch.testing.assert_close(got.grad, want.grad, msg = name)


@pytest.mark.parametrize(
    "types, graphs",
    [
        (["full_attention"] * 4, 1),
        (["linear_attention", "full_attention"] * 2, 1),
        (["sliding_attention", "full_attention"] * 2, 4),
    ],
)
def test_layers_share_a_graph_where_no_layer_slides(types, graphs):
    # Reading layer_idx in a compiled layer guards on it: Qwen3.5 and Qwen4 compiled every attention layer alone.
    from torch._dynamo.testing import CompileCounter

    config = type("Config", (), {"layer_types": types, "sliding_window": 8})()
    count = CompileCounter()

    def forward(self, x):
        return x * 2 if M._module_sliding_window(self) is None else x * 3

    cls = type("FamilyAttention", (torch.nn.Module,), {"forward": forward})
    layers = []
    for index in range(4):
        layer = cls()
        layer.config, layer.layer_idx = config, index
        layers.append(torch.compile(layer, backend = count))
    torch._dynamo.reset()
    out = [layer(torch.ones(2)).tolist() for layer in layers]
    assert out == [[3.0, 3.0] if "sliding" in kind else [2.0, 2.0] for kind in types]
    assert count.frame_count == graphs
