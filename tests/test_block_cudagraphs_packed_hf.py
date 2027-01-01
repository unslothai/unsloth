# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import sys
import types
import weakref

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.utils import hf_packed_attention as hpa

_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models"
)


def _load():
    spec = importlib.util.spec_from_file_location(
        "_ublock_compile_cg_packed_hf_moe", os.path.join(_DIR, "_block_compile.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bc = _load()


class _Layer(torch.nn.Module):
    pass


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_BLOCK_CUDAGRAPHS"):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(bc, "_CUDAGRAPH_STATE", bc._new_cudagraph_state())
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "auto")
    monkeypatch.setattr(bc, "_SHAPE_PAYBACK", 0.0)
    monkeypatch.setattr(bc, "_auto_platform_reason", lambda: None)
    monkeypatch.setattr(bc, "_BUCKETS_PER_OCTAVE", 4)
    monkeypatch.setattr(bc, "_PACKED_GRAPHS", True)
    monkeypatch.setattr(bc, "_HF_PACKED_GRAPHS", True)
    for key in bc.BUCKET_STATS:
        monkeypatch.setitem(bc.BUCKET_STATS, key, 0)
    monkeypatch.setattr(hpa, "_STATIC_ROWS", [])
    monkeypatch.delenv("UNSLOTH_HF_PACKED_STATIC", raising = False)
    bc._WRAPPED_CLASSES.add(_Layer)


def test_kwarg_names_agree():
    assert bc._HF_VARLEN_KWARG == hpa.BLOCK_VARLEN_KWARG


@pytest.mark.parametrize("docs, bucket", [(1, 4), (3, 4), (4, 4), (5, 8), (9, 16)])
def test_static_cu_seqlens_pad_to_the_document_bucket(monkeypatch, docs, bucket):
    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", bc)
    lengths = torch.arange(1, docs + 1)
    cu = torch.cat([torch.zeros(1, dtype = torch.int32), lengths.cumsum(0).to(torch.int32)])
    out = hpa._static_cu_seqlens(cu)
    assert out.numel() == bucket + 1
    assert torch.equal(out[: cu.numel()], cu)
    # Appended documents are empty: every entry past the real ones repeats the total.
    assert (out[cu.numel() :] == cu[-1]).all()


def test_static_layout_refuses_when_padded_documents_overflow_int32(monkeypatch):
    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", bc)
    from unsloth.utils.attention_dispatch import _varlen_backward_overflows_int32

    # 2100 documents fit the int32 backward; padded to their bucket they do not.
    docs, total, n_heads, head_dim = 2100, 16384, 32, 128
    assert not _varlen_backward_overflows_int32(docs, total, n_heads, head_dim)
    cu = torch.arange(docs + 1, dtype = torch.int32) * (total // docs)
    padded = hpa._static_cu_seqlens(cu)
    assert _varlen_backward_overflows_int32(padded.numel() - 1, total, n_heads, head_dim)
    assert hpa._static_layout(cu, total, n_heads, head_dim) is None
    small = torch.tensor([0, 64, 128], dtype = torch.int32)
    assert torch.equal(hpa._static_layout(small, 128, 32, 128), hpa._static_cu_seqlens(small))


def _static_varlen(total = 128, docs = 4):
    cu = torch.zeros(docs + 1, dtype = torch.int32)
    hpa._STATIC_ROWS.append(weakref.ref(cu))
    return cu, (cu, torch.empty(total, dtype = torch.uint8))


def test_block_varlen_static_recognises_only_registered_rows():
    cu, varlen = _static_varlen()
    assert hpa.block_varlen_static(varlen)
    assert not hpa.block_varlen_static((cu.clone(), varlen[1]))
    assert not hpa.block_varlen_static(None)
    assert not hpa.block_varlen_static("leave")


def _hf_kwargs(varlen, **extra):
    return {
        "packed_seq_lengths": torch.tensor([60, 40, 28], dtype = torch.int32),
        bc._HF_VARLEN_KWARG: varlen,
        **extra,
    }


def test_hf_static_row_is_graphable(monkeypatch):
    monkeypatch.setitem(sys.modules, bc._PACKED_MODULE, hpa)
    cu, varlen = _static_varlen()
    kwargs = _hf_kwargs(varlen)
    assert bc._packed_kwargs(kwargs)
    assert bc._packed_graphable(kwargs)
    assert bc._graph_key(torch.empty(1, 128, 8), kwargs) == (1, 128, 8, 5)
    assert bc._auto_call_reason(_Layer(), torch.empty(1, 128, 8), (), kwargs) != (
        "packed / padding-free rows"
    )


def test_hf_dynamic_row_is_not_graphable(monkeypatch):
    monkeypatch.setitem(sys.modules, bc._PACKED_MODULE, hpa)
    cu = torch.zeros(4, dtype = torch.int32)
    kwargs = _hf_kwargs((cu, torch.empty(61, dtype = torch.uint8)))
    assert bc._packed_kwargs(kwargs)
    assert not bc._packed_graphable(kwargs)
    assert (
        bc._auto_call_reason(_Layer(), torch.empty(1, 128, 8), (), kwargs)
        == "packed / padding-free rows"
    )


@pytest.mark.parametrize("extra", ["cu_seq_lens_q", "cu_seqlens"])
def test_hf_static_row_with_flash_kwargs_is_not_graphable(monkeypatch, extra):
    monkeypatch.setitem(sys.modules, bc._PACKED_MODULE, hpa)
    _, varlen = _static_varlen()
    kwargs = _hf_kwargs(varlen, **{extra: torch.zeros(5, dtype = torch.int32)})
    assert not bc._packed_graphable(kwargs)


def test_hf_packed_graphs_kill_switch(monkeypatch):
    monkeypatch.setitem(sys.modules, bc._PACKED_MODULE, hpa)
    _, varlen = _static_varlen()
    kwargs = _hf_kwargs(varlen)
    monkeypatch.setattr(bc, "_HF_PACKED_GRAPHS", False)
    assert not bc._packed_graphable(kwargs)
    hidden = torch.empty(1, 128, 8)
    plain = {"packed_seq_lengths": kwargs["packed_seq_lengths"]}
    assert bc._hf_static_varlen(_Layer(), hidden, plain) is plain


def test_hf_varlen_inputs_replace_the_flash_kwargs(monkeypatch):
    _, varlen = _static_varlen()
    calls = []
    stub = types.SimpleNamespace(
        BLOCK_VARLEN_KWARG = hpa.BLOCK_VARLEN_KWARG,
        block_varlen_static = hpa.block_varlen_static,
        block_varlen_kwargs = lambda layer, hidden, kwargs: calls.append(1) or stub.result,
        result = varlen,
    )
    monkeypatch.setitem(sys.modules, bc._PACKED_MODULE, stub)
    hidden = torch.empty(1, 128, 8)
    kwargs = {"packed_seq_lengths": torch.tensor([60, 68], dtype = torch.int32)}
    flash = {
        "cu_seq_lens_q": torch.tensor([0, 60, 128], dtype = torch.int32),
        "cu_seq_lens_k": torch.tensor([0, 60, 128], dtype = torch.int32),
        "max_length_q": 68,
        "max_length_k": 68,
    }
    out = bc._hf_static_varlen(_Layer(), hidden, {**kwargs, **flash})
    assert (
        out[bc._HF_VARLEN_KWARG] is varlen
        and out["packed_seq_lengths"] is kwargs["packed_seq_lengths"]
    )
    # Flash-only kwargs leave a static sdpa / flex row: they would otherwise refuse its graphs.
    assert not set(flash) & set(out)
    assert bc._packed_graphable(out) if bc._PACKED_MODULE in sys.modules else True
    stub.result = exact = (torch.zeros(3, dtype = torch.int32), varlen[1])
    out = bc._hf_static_varlen(_Layer(), hidden, {**kwargs, **flash})
    assert not set(flash) & set(out) and out[bc._HF_VARLEN_KWARG] is exact
    assert not bc._packed_graphable(out)
    stub.result = varlen
    hybrid = _Layer()
    hybrid.linear_attn = torch.nn.Identity()
    out = bc._hf_static_varlen(hybrid, hidden, {**kwargs, **flash})
    assert set(flash) <= set(out) and out[bc._HF_VARLEN_KWARG] is varlen
    stub.result = "leave"
    out = bc._hf_static_varlen(_Layer(), hidden, {**kwargs, **flash})
    assert set(flash) <= set(out) and out[bc._HF_VARLEN_KWARG] == "leave"
    assert not bc._packed_graphable(out)
    stub.result = None
    assert bc._hf_static_varlen(_Layer(), hidden, kwargs) is kwargs


@pytest.mark.parametrize("mode, joins", [("auto", False), ("on", True)])
def test_rocm_joins_varlen_inputs_only_for_forced_graphs(monkeypatch, mode, joins):
    # Auto mode records no graphs on ROCm, and joining inputs before the trial raised peak memory.
    monkeypatch.setattr(bc, "is_rocm_torch", lambda _torch: True)
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", mode)
    varlen = object()
    packed = types.SimpleNamespace(
        BLOCK_VARLEN_KWARG = bc._HF_VARLEN_KWARG,
        block_varlen_static = lambda value: value is varlen,
        block_varlen_kwargs = lambda layer, hidden_states, kwargs: varlen,
    )
    monkeypatch.setitem(sys.modules, bc._PACKED_MODULE, packed)
    kwargs = {"packed_seq_lengths": torch.tensor([3, 5])}
    out = bc._hf_static_varlen(_Layer(), torch.zeros(1, 8, 4), kwargs)
    assert (out.get(bc._HF_VARLEN_KWARG) is varlen) == joins
    assert (out is kwargs) != joins


class _Attention(torch.nn.Module):
    head_dim = 64
    is_causal = True
    attention_dropout = 0.0
    config = types.SimpleNamespace(
        attn_logit_softcapping = None, _attn_implementation = "flex_attention"
    )


def _gpu_probes(
    monkeypatch,
    varlen = True,
    static = True,
):
    # ROCm never takes the static layout; these cases describe a CUDA build.
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(hpa, "_varlen_in_graph_eager", lambda *a: varlen)
    from unsloth.utils import attention_dispatch

    monkeypatch.setattr(attention_dispatch, "_packed_static_ok_eager", lambda *a: static)
    monkeypatch.setattr(attention_dispatch, "_packed_static_layout", lambda total: total == 128)


@pytest.mark.parametrize(
    "case, ok",
    [
        ("plain", True),
        ("unbucketed", False),
        ("fp32", False),
        ("head_dim", False),
        ("softcap", False),
        ("dropout", False),
        ("probe", False),
        ("static_probe", False),
        ("env_off", False),
        ("sdpa", False),  # sdpa blocks: opt-in only (unmeasured)
        ("sdpa_env_on", True),
    ],
)
def test_static_row_ok(monkeypatch, case, ok):
    _gpu_probes(monkeypatch, varlen = case != "probe", static = case != "static_probe")
    attention = _Attention().train()
    if case == "softcap":
        attention.config = types.SimpleNamespace(attn_logit_softcapping = 50.0)
    if case == "dropout":
        attention.attention_dropout = 0.1
    if case == "env_off":
        monkeypatch.setenv("UNSLOTH_HF_PACKED_STATIC", "0")
    if case.startswith("sdpa"):
        attention.config = types.SimpleNamespace(
            attn_logit_softcapping = None, _attn_implementation = "sdpa"
        )
    if case == "sdpa_env_on":
        monkeypatch.setenv("UNSLOTH_HF_PACKED_STATIC", "1")
    hidden = torch.empty(1, 100 if case == "unbucketed" else 128, 8)
    dtype = torch.float32 if case == "fp32" else torch.bfloat16
    head_dim = 512 if case == "head_dim" else 64
    assert hpa._static_row_ok(attention, {}, hidden, dtype, head_dim, 8, 2, 512) is ok


def test_static_row_ok_off_on_rocm(monkeypatch):
    _gpu_probes(monkeypatch)
    monkeypatch.setattr(torch.version, "hip", "7.1")
    hidden = torch.empty(1, 128, 8)
    assert (
        hpa._static_row_ok(_Attention().train(), {}, hidden, torch.bfloat16, 64, 8, 2, 512) is False
    )


# Setup checks (the 44-token packed-row self-check) never decide block graphs.


def _harness(monkeypatch, forced = False):
    calls = []

    def fake_compile(fn, **kwargs):
        tag = "graphs" if kwargs.get("options", {}).get("triton.cudagraphs") else "plain"

        def run(*args, **kw):
            calls.append(tag)
            return fn(*args, **kw)

        return run

    monkeypatch.setattr(torch, "compile", fake_compile)
    monkeypatch.setattr(bc, "_auto_static_reason", lambda layer, hs: None)
    monkeypatch.setattr(bc, "_auto_time", lambda call, device: (call(), 3e-3, 1e-3))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (40 * 2**30, 80 * 2**30))
    marked = [None]
    stub = types.SimpleNamespace(
        packed_row_static = lambda cu: marked[0] is not None and marked[0]() is cu
    )
    monkeypatch.setitem(sys.modules, bc._DISPATCH_MODULE, stub)

    class PackedDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, **kwargs):
            return self.proj(hidden_states)

    options = dict(bc._COMPILE_OPTIONS)
    if forced:
        options["triton.cudagraphs"] = True
    bc._wrap(PackedDecoderLayer, options)
    layers = torch.nn.ModuleList([PackedDecoderLayer(), PackedDecoderLayer()]).train()
    return layers, calls, marked


def _step(
    layers,
    calls,
    marked,
    total,
    docs,
    static = True,
):
    calls.clear()
    cu = torch.zeros(docs + 1, dtype = torch.int32)
    marked[0] = weakref.ref(cu) if static else None
    kwargs = {bc._PACKED_BLOCK_KWARG: (cu, torch.empty(total, dtype = torch.uint8))}
    h = torch.randn(1, total, 8, requires_grad = True)
    for layer in layers:
        h = layer(h, **kwargs)
    h.sum().backward()
    return list(calls)


def test_quiet_setup_check_leaves_auto_probing(monkeypatch):
    layers, calls, marked = _harness(monkeypatch)
    with bc.graphs_quiet():
        assert _step(layers, calls, marked, 44, 2, static = False) == ["plain", "plain"]
    auto = bc._CUDAGRAPH_STATE["auto"]
    assert auto["phase"] == "probe" and auto["why"] is None
    for layout in [(128, 4), (160, 8), (128, 8), (192, 4), (128, 4), (160, 8), (128, 4), (192, 8)]:
        seen = _step(layers, calls, marked, *layout)
    assert bc._CUDAGRAPH_STATE["auto"]["phase"] == "on"
    assert seen == ["graphs", "graphs"]


def test_unquiet_unbucketed_row_still_turns_auto_off(monkeypatch):
    layers, calls, marked = _harness(monkeypatch)
    _step(layers, calls, marked, 44, 2, static = False)
    auto = bc._CUDAGRAPH_STATE["auto"]
    assert auto["phase"] == "off" and auto["why"] == "packed / padding-free rows"


def test_quiet_setup_check_keeps_forced_graphs(monkeypatch):
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "on")
    layers, calls, marked = _harness(monkeypatch, forced = True)
    with bc.graphs_quiet():
        assert _step(layers, calls, marked, 44, 2, static = False) == ["plain", "plain"]
    assert bc._CUDAGRAPH_STATE["off"] is None
    assert _step(layers, calls, marked, 128, 4) == ["graphs", "graphs"]


def test_packing_self_check_runs_quiet(monkeypatch):
    from unsloth.models import rl

    entered = []

    class Quiet:
        def __enter__(self):
            entered.append(bc._AUTO_QUIET[0])

        def __exit__(self, *exc):
            return False

    monkeypatch.setitem(
        sys.modules,
        "unsloth.models._block_compile",
        types.SimpleNamespace(graphs_quiet = Quiet),
    )
    transformers = pytest.importorskip("transformers")
    config = transformers.Qwen3Config(
        vocab_size = 97,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        max_position_embeddings = 128,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(config)
    seen = []
    model.model.layers[0].register_forward_pre_hook(lambda m, a: seen.append(len(entered)))
    assert rl._packing_honored(model.model, None, packed_lengths = True) in (True, False)
    assert entered and seen and all(n >= 1 for n in seen)


@pytest.fixture
def compiled_backbone(monkeypatch):
    from torch._dynamo.testing import CompileCounter

    transformers = pytest.importorskip("transformers")
    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", bc)
    counter, real = CompileCounter(), torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn = None, **kw: real(fn, backend = counter))
    config = transformers.Qwen3Config(
        vocab_size = 97,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 3,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        max_position_embeddings = 128,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    torch._dynamo.reset()
    backbone = transformers.Qwen3ForCausalLM(config).model
    layer = type(backbone.layers[0])
    monkeypatch.setattr(layer, "forward", layer.forward)
    bc._wrap(layer, dict(bc._COMPILE_OPTIONS))
    norm = real(backbone.norm.forward, backend = counter)
    monkeypatch.setattr(backbone.norm, "forward", norm)
    yield backbone, counter
    bc._WRAPPED_CLASSES.discard(layer)
    torch._dynamo.reset()


def test_packing_self_check_compiles_one_block_per_kind(compiled_backbone):
    from unsloth.models import rl

    backbone, counter = compiled_backbone
    assert bc.compiled_block_kinds(backbone) == [backbone.layers[0]]
    assert rl._packing_honored(backbone, None, packed_lengths = True)
    assert counter.frame_count == 1
    assert not any(block._forward_hooks for block in backbone.layers)
    assert not bc._QUIET_STOCK[0] and not bc._AUTO_QUIET[0]
    backbone.train()
    backbone(input_ids = torch.randint(10, 90, (1, 44)), use_cache = False)
    assert counter.frame_count > 1


@pytest.mark.parametrize("broken", ["compiled", "uncompiled"])
def test_packing_self_check_finds_an_attention_that_ignores_documents(
    compiled_backbone, monkeypatch, broken
):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from unsloth.models import rl

    real = ALL_ATTENTION_FUNCTIONS["sdpa"]
    dropped = []

    def attend(module, query, key, value, attention_mask, **kwargs):
        if torch.compiler.is_compiling() == (broken == "compiled"):
            dropped.append(broken)
            attention_mask = torch.ones(44, 44, dtype = torch.bool).tril()[
                : query.shape[2], : query.shape[2]
            ]
        return real(module, query, key, value, attention_mask, **kwargs)

    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", attend)
    backbone, _ = compiled_backbone
    assert not rl._packing_honored(backbone, None, packed_lengths = True)


def test_packing_self_check_reads_borders_the_model_keeps_only_during_its_forward(
    compiled_backbone, monkeypatch
):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from unsloth.models import rl

    real, document = ALL_ATTENTION_FUNCTIONS["sdpa"], [None]

    def attend(module, query, key, value, attention_mask, **kwargs):
        total = query.shape[2]
        mask = torch.ones(total, total, dtype = torch.bool).tril()
        if document[0] is not None:
            mask = mask & (document[0][:, None] == document[0][None])
        return real(module, query, key, value, mask, **kwargs)

    def enter(module, args, kwargs):
        lengths = kwargs["packed_seq_lengths"].long()
        document[0] = torch.repeat_interleave(torch.arange(len(lengths)), lengths)

    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", attend)
    backbone, counter = compiled_backbone
    backbone.register_forward_pre_hook(enter, with_kwargs = True)
    backbone.register_forward_hook(lambda *_: document.__setitem__(0, None))
    assert rl._packing_honored(backbone, None, packed_lengths = True)
    assert counter.frame_count == 1


def test_packing_self_check_reads_gemma3n_blocks(monkeypatch):
    transformers = pytest.importorskip("transformers")
    from unsloth.models import rl

    config = transformers.Gemma3nTextConfig(
        vocab_size = 128,
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 4,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        layer_types = ["sliding_attention", "full_attention"] * 2,
        vocab_size_per_layer_input = 128,
        hidden_size_per_layer_input = 16,
        num_kv_shared_layers = 2,
        laurel_rank = 8,
        activation_sparsity_pattern = [0.0] * 4,
    )
    torch.manual_seed(0)
    backbone = transformers.Gemma3nForCausalLM(config).float().model
    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", bc)
    layer = type(backbone.layers[0])
    bc._WRAPPED_CLASSES.add(layer)
    try:
        assert len(bc.compiled_block_kinds(backbone)) == 2
        assert rl._packing_honored(backbone, None, packed_lengths = True)
    finally:
        bc._WRAPPED_CLASSES.discard(layer)


# A static packed row's BlockMask is checked once, then its traced attention runs varlen.


def _doc_mask_mod(
    lengths,
    window = None,
    cross = False,
):
    segment = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))

    def mask_mod(b, h, q, kv):
        keep = (kv <= q) & ((segment[q] == segment[kv]) | cross)
        if window is not None:
            keep = keep & (kv > q - window)
        return keep

    return mask_mod


def _block_mask(mask_mod, total):
    flex = pytest.importorskip("torch.nn.attention.flex_attention")
    try:
        return flex.create_block_mask(mask_mod, 1, None, total, total, device = "cpu")
    except Exception as error:
        pytest.skip(reason = f"this torch build has no CPU flex BlockMask support: {error}")


@pytest.mark.parametrize(
    "window, mod_window, cross, expected",
    [
        (None, None, False, True),
        (8, 8, False, True),
        (None, None, True, False),  # documents see each other
        (8, None, False, False),  # sliding layer without its window
        (None, 8, False, False),
    ],
)
def test_block_mask_check(monkeypatch, window, mod_window, cross, expected):
    monkeypatch.setattr(hpa, "_BLOCK_MASK_CHECK", {})
    lengths = [20, 30, 14, 64]
    total = sum(lengths)
    cu = torch.tensor([0, 20, 50, 64, 128], dtype = torch.int32)
    mask = _block_mask(_doc_mask_mod(lengths, mod_window, cross), total)
    assert hpa._block_mask_is_block_causal(mask, cu, total, window) is expected
    assert hpa._block_mask_is_block_causal(mask, cu, total, window) is expected


def test_block_mask_check_declines_other_masks(monkeypatch):
    monkeypatch.setattr(hpa, "_FLEX_CHECK_MAX_TOKENS", 64)
    cu = torch.tensor([0, 64, 128], dtype = torch.int32)
    assert not hpa._block_mask_is_block_causal(
        torch.ones(1, 1, 128, 128, dtype = torch.bool), cu, 128
    )
    mask = _block_mask(_doc_mask_mod([64, 64]), 128)
    assert not hpa._block_mask_is_block_causal(mask, cu, 128)  # past the dense check cap


def test_flex_wrapper_eager_calls_keep_flex(monkeypatch):
    seen = []
    monkeypatch.setattr(hpa, "_ORIG_FLEX", [lambda *a, **k: seen.append(k) or ("flex", None)])
    q = torch.zeros(1, 2, 8, 16)
    out = hpa._flex_packed_varlen(
        None, q, q, q, None, scaling = 0.25, **{hpa.BLOCK_VARLEN_KWARG: (None, None)}
    )
    assert out == ("flex", None)
    assert seen == [{"scaling": 0.25}]


def test_static_flex_row_is_not_refused_for_flex(monkeypatch):
    monkeypatch.setitem(sys.modules, bc._PACKED_MODULE, hpa)
    _, varlen = _static_varlen()
    mask = _block_mask(_doc_mask_mod([64, 64]), 128)
    kwargs = _hf_kwargs(varlen, attention_mask = mask)
    reason = bc._auto_call_reason(_Layer(), torch.empty(1, 128, 8), (), kwargs)
    assert reason not in ("flex attention", "packed / padding-free rows")
    plain = {"packed_seq_lengths": kwargs["packed_seq_lengths"], "attention_mask": mask}
    assert bc._auto_call_reason(_Layer(), torch.empty(1, 128, 8), (), plain) == (
        "packed / padding-free rows"
    )
    assert bc._auto_call_reason(_Layer(), torch.empty(1, 128, 8), (), {"attention_mask": mask}) == (
        "flex attention"
    )


# When flash varlen serves a flex row, its BlockMask and doc count stay out of the compiled block.


class _FlexAttention(_Attention):
    layer_idx = 0

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(8, 8)

    def forward(
        self,
        hidden_states,
        attention_mask = None,
        **kwargs,
    ):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        q = self.proj(hidden_states).view(1, -1, 2, 4).transpose(1, 2)
        attend = ALL_ATTENTION_FUNCTIONS["flex_attention"]
        out, _ = attend(self, q, q, q, attention_mask, scaling = 0.5, **kwargs)
        return out.transpose(1, 2).reshape(hidden_states.shape)


def _flex_blocks(monkeypatch, takes_varlen = True):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if "flex_attention" not in ALL_ATTENTION_FUNCTIONS:
        pytest.skip(reason = "this transformers has no flex_attention entry")
    graphs, masks, real = [], [], torch.compile

    def flex(module, q, k, v, attention_mask, **kwargs):
        masks.append(attention_mask)
        return v * 2, None

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    monkeypatch.setattr(torch, "compile", lambda fn, **k: real(fn, backend = backend))
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", "off")
    monkeypatch.setitem(sys.modules, bc._PACKED_MODULE, hpa)
    monkeypatch.setattr(hpa, "_ORIG_FLEX", [flex])
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "flex_attention", hpa._flex_packed_varlen)
    window = None if takes_varlen else hpa._NO_WINDOW
    monkeypatch.setattr(hpa, "_static_window", lambda *a: window)
    monkeypatch.setattr(hpa, "_varlen_in_graph", lambda *a: True)
    monkeypatch.setattr(
        hpa,
        "_flash_varlen",
        lambda q, k, v, cu, longest, scale, window: v.cumsum(2) + cu[-1] - longest,
    )

    def prepared(layer, hidden_states, kwargs):
        lengths = kwargs["packed_seq_lengths"]
        cu = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)]).to(torch.int32)
        carrier = torch.empty(int(lengths.max()), dtype = torch.uint8)
        torch._dynamo.maybe_mark_dynamic(cu, 0)
        torch._dynamo.maybe_mark_dynamic(carrier, 0)
        return cu, carrier

    monkeypatch.setattr(hpa, "block_varlen_kwargs", prepared)

    class FlexDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _FlexAttention()

        def forward(
            self,
            hidden_states,
            attention_mask = None,
            **kwargs,
        ):
            return hidden_states + self.self_attn(hidden_states, attention_mask, **kwargs)

    torch._dynamo.reset()
    bc._wrap(FlexDecoderLayer, dict(bc._COMPILE_OPTIONS))
    return FlexDecoderLayer().train(), graphs, masks


def _flex_row(
    layer,
    lengths,
    mask_mod = None,
    **collated,
):
    total = sum(lengths)
    mask = _block_mask(mask_mod or _doc_mask_mod(lengths), total)
    h = torch.randn(1, total, 8, requires_grad = True)
    lengths = torch.tensor(lengths, dtype = torch.int32)
    out = layer(h, attention_mask = mask, packed_seq_lengths = lengths, **collated)
    out.sum().backward()
    return mask


def test_one_document_row_reuses_the_graphs_of_a_padded_row(monkeypatch):
    layer, graphs, masks = _flex_blocks(monkeypatch)
    _flex_row(layer, [60, 40, 28])
    first = len(graphs)
    assert first
    # One document: transformers builds its mask from other functions.
    _flex_row(layer, [100], mask_mod = lambda b, h, q, kv: kv <= q)
    _flex_row(layer, [50, 30])
    assert len(graphs) == first and not masks


def _trl_flash_kwargs(lengths):
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype = torch.int32)
    longest = max(lengths)
    return dict(cu_seq_lens_q = cu, cu_seq_lens_k = cu, max_length_q = longest, max_length_k = longest)


@pytest.mark.parametrize("first_static", [True, False])
def test_collator_flash_kwargs_do_not_compile_a_row_again(monkeypatch, first_static):
    layer, graphs, masks = _flex_blocks(monkeypatch)
    static = [first_static]
    monkeypatch.setattr(hpa, "block_varlen_static", lambda varlen: static[0])
    _flex_row(layer, [60, 40, 28], **_trl_flash_kwargs([60, 40, 28]))
    first = len(graphs)
    assert first
    static[0] = False
    for lengths in ([50, 30], [70, 20, 6], [100]):
        _flex_row(layer, lengths, **_trl_flash_kwargs(lengths))
    assert len(graphs) == first and not masks


def test_block_that_stays_on_flex_gets_its_real_mask(monkeypatch):
    layer, graphs, masks = _flex_blocks(monkeypatch, takes_varlen = False)
    monkeypatch.setattr(hpa, "_BLOCK_MASK_WANTED", [False])
    for lengths in ([60, 40, 28], [50, 30]):
        mask = _flex_row(layer, lengths)
        assert masks and all(type(m).__name__ == "BlockMask" for m in masks)
        assert masks[0].shape[-1] == mask.shape[-1]
        masks.clear()
    assert hpa._BLOCK_MASK_WANTED[0]


class _CudaHidden(torch.Tensor):
    is_cuda = True


@pytest.mark.parametrize(
    "case, taken",
    [
        ("unbucketed", True),
        ("one_document", True),
        ("window", True),
        ("too_long", False),
        ("env_off", False),
        ("no_kernel", False),  # T4, RTX 20: below sm80
        ("image", False),  # its tokens see each other both ways
        ("window_missing", False),
    ],
)
def test_flex_row_outside_the_bucket_layout_runs_varlen(monkeypatch, case, taken):
    _gpu_probes(monkeypatch)
    monkeypatch.setattr(hpa, "_ORIG_FLEX", [lambda *a, **k: None])
    monkeypatch.setattr(hpa, "_BLOCK_PREP", {})
    monkeypatch.setattr(hpa, "_BLOCK_MASK_CHECK", {})
    monkeypatch.setattr(hpa, "_torch_varlen", lambda device: object())
    monkeypatch.setattr(hpa, "_sdpa_policy_requested", lambda *a: False)
    if case == "env_off":
        monkeypatch.setenv("UNSLOTH_HF_PACKED_FLEX_VARLEN", "0")
    if case == "too_long":
        monkeypatch.setattr(hpa, "_FLEX_EXACT_MAX_TOKENS", 64)
    if case == "no_kernel":
        monkeypatch.setattr(hpa, "_torch_varlen", lambda device: None)
    lengths = [100] if case == "one_document" else [40, 60]
    attention = _Attention().train()
    attention.sliding_window = 16 if case.startswith("window") else None
    mask_mod = _doc_mask_mod(lengths, 16 if case == "window" else None)
    if case == "image":
        image = lambda index: (index >= 50) & (index < 60)
        text = mask_mod
        mask_mod = lambda b, h, q, kv: text(b, h, q, kv) | (image(q) & image(kv))
    attention.config = types.SimpleNamespace(
        attn_logit_softcapping = None,
        _attn_implementation = "flex_attention",
        num_attention_heads = 8,
        num_key_value_heads = 2,
    )
    layer = types.SimpleNamespace(self_attn = attention)
    hidden = torch.empty(1, 100, 8, dtype = torch.bfloat16).as_subclass(_CudaHidden)
    kwargs = {
        "packed_seq_lengths": torch.tensor(lengths, dtype = torch.int32),
        "attention_mask": _block_mask(mask_mod, 100),
    }
    varlen = hpa.block_varlen_kwargs(layer, hidden, kwargs)
    assert isinstance(varlen, tuple) is taken
    if taken:
        assert varlen[0].tolist() == [0, *torch.tensor(lengths).cumsum(0).tolist()]
        assert varlen[1].numel() == max(lengths) and not hpa.block_varlen_static(varlen)


def _packed_row(total = 100):
    ids = torch.arange(total)[None]
    lengths = torch.tensor([total], dtype = torch.int32)
    return dict(input_ids = ids, labels = ids, position_ids = ids, packed_seq_lengths = lengths)


def _stock_block(attention, packs_itself = False):
    def forward(self, hidden_states, **kwargs):
        return hidden_states

    if packs_itself:
        forward.__module__ = "unsloth.models.llama"
    cls = type(f"{attention}DecoderLayer", (torch.nn.Module,), {"forward": forward})
    layer = cls()
    if attention is not None:
        layer.self_attn = torch.nn.Module()
        layer.self_attn.config = types.SimpleNamespace(_attn_implementation = attention)
    return layer


def _stock_model(monkeypatch, *layers):
    monkeypatch.setitem(sys.modules, bc._PACKED_MODULE, hpa)
    monkeypatch.setattr(bc, "_packed_rows_graphable_here", lambda: True)
    monkeypatch.setattr(torch, "compile", lambda fn, **k: fn)
    model = torch.nn.Module().train()
    model.config = types.SimpleNamespace(pad_token_id = 7)
    model.layers = torch.nn.ModuleList(layers)
    monkeypatch.setattr(bc, "_layers", lambda m: [(layer, True) for layer in m.layers])
    return model


def _compile_blocks(*layers):
    for layer in layers:
        bc._wrap(type(layer), dict(bc._COMPILE_OPTIONS))


def _is_padded(model):
    out = bc.bucket_training_inputs(model, _packed_row())
    lengths = out["packed_seq_lengths"].tolist()
    assert (out["input_ids"].shape[1], lengths) in ((100, [100]), (112, [100, 12]))
    return len(lengths) == 2


@pytest.mark.parametrize(
    "layers, moe, pads",
    [
        (["sdpa"], False, False),
        (["sdpa"], True, True),
        (["flex_attention"], False, True),
        (["flex_attention", "sdpa"], False, False),
        ([None, "sdpa"], True, False),  # Qwen3.5 MoE: a linear attention layer has no static layout
        (["unsloth"], False, True),
    ],
)
def test_a_row_is_padded_only_where_its_layers_can_record_it(monkeypatch, layers, moe, pads):
    """Gemma 4, one row a batch: the pad was a second document, so every layer compiled again without it."""
    layers = [_stock_block(a, packs_itself = a == "unsloth") for a in layers]
    if moe:
        layers[0].experts = torch.nn.Module()
    bc._set_block_peers(layers)
    model = _stock_model(monkeypatch, *layers)
    _compile_blocks(*layers)
    assert [_is_padded(model) for _ in range(2)] == [pads, pads]


def test_padding_follows_the_attention_mode(monkeypatch):
    layer = _stock_block("sdpa")
    model = _stock_model(monkeypatch, layer)
    _compile_blocks(layer)
    for mode, pads in (("sdpa", False), ("flex_attention", True), ("sdpa", False)):
        layer.self_attn.config._attn_implementation = mode
        assert _is_padded(model) == pads


def test_padding_follows_layers_found_or_compiled_after_the_first_row(monkeypatch):
    layer = _stock_block("sdpa")
    model = _stock_model(monkeypatch, layer)
    assert _is_padded(model)
    _compile_blocks(layer)
    assert not _is_padded(model)
    # PEFT wraps the same layers in another model.
    wrapped = torch.nn.Module().train()
    wrapped.config, wrapped.layers = model.config, model.layers
    assert not _is_padded(wrapped)


@pytest.mark.parametrize("mode", ["auto", "on"])
@pytest.mark.parametrize("moe_loaded_last", [False, True])
def test_padding_asks_the_model_of_the_row(monkeypatch, mode, moe_loaded_last):
    """auto["moe"] is of the model loaded last, and stays unset with UNSLOTH_BLOCK_CUDAGRAPHS=1."""
    monkeypatch.setattr(bc, "_CUDAGRAPH_MODE", mode)
    dense, moe = (
        _stock_model(monkeypatch, _stock_block("sdpa"), _stock_block("sdpa")) for _ in "ab"
    )
    moe.layers[1].experts = torch.nn.Module()
    for model in (dense, moe):
        bc._set_block_peers(list(model.layers))
        _compile_blocks(*model.layers)
    bc._CUDAGRAPH_STATE["auto"]["moe"] = mode == "auto" and moe_loaded_last
    assert [_is_padded(model) for model in (moe, dense, moe, dense)] == [True, False, True, False]


def _tiny_text_model(model_type, **extra):
    from transformers import AutoConfig, AutoModelForCausalLM

    sizes = dict(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        max_position_embeddings = 256,
        pad_token_id = 0,
    )
    try:
        config = AutoConfig.for_model(model_type, **{**sizes, **extra})
    except ValueError:
        pytest.skip(reason = f"this transformers has no {model_type}")
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(config, attn_implementation = "sdpa").float().train()


_MOE = dict(num_experts_per_tok = 2, moe_intermediate_size = 16)
_DENSE_FIRST = dict(**_MOE, n_routed_experts = 4, first_k_dense_replace = 1, n_group = 1, topk_group = 1)
_GEMMA4 = dict(
    hidden_size_per_layer_input = 8, vocab_size_per_layer_input = 128, num_kv_shared_layers = 0
)
_LINEAR = dict(layer_types = ["linear_attention", "full_attention"])


@pytest.mark.parametrize(
    "model_type, extra, pads",
    [
        ("llama", {}, False),
        ("gemma3_text", {}, False),
        ("gemma4_text", _GEMMA4, False),
        ("qwen3_5_text", _LINEAR, False),
        ("lfm2", dict(layer_types = ["conv", "full_attention"]), False),
        ("qwen3_moe", dict(**_MOE, num_experts = 4), True),
        ("glm4_moe", _DENSE_FIRST, True),
        (
            "qwen3_next",
            dict(**_MOE, **_LINEAR, num_experts = 4, shared_expert_intermediate_size = 16),
            False,
        ),
    ],
)
def test_rows_keep_their_length_only_where_transformers_layers_cannot_record(
    monkeypatch, model_type, extra, pads
):
    """A kept row must be one that a layer refuses: it gets the packed arguments and no static layout."""
    monkeypatch.setitem(sys.modules, bc._PACKED_MODULE, hpa)
    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", bc)
    monkeypatch.setattr(bc, "_packed_rows_graphable_here", lambda: True)
    monkeypatch.setattr(torch, "compile", lambda fn, **k: fn)
    model = _tiny_text_model(model_type, **extra)
    layers = [layer for layer, _ in bc._layers(model)]
    assert len(layers) == 2
    bc._set_block_peers(layers)
    for cls in {type(layer) for layer in layers}:
        monkeypatch.setattr(cls, "forward", cls.forward)
    _compile_blocks(*{type(layer): layer for layer in layers}.values())
    assert _is_padded(model) == pads

    refused = []

    def watch(layer, args, kwargs):
        attention = getattr(layer, "self_attn", None)
        mode = getattr(getattr(attention, "config", None), "_attn_implementation", None)
        static = attention is not None and hpa._static_enabled(
            mode, hpa._moe_block_static(layer, attention)
        )
        refused.append(bc._packed_kwargs(kwargs) and not static)

    for layer in layers:
        layer.register_forward_pre_hook(watch, with_kwargs = True)
    row = _packed_row()
    model(
        input_ids = row["input_ids"],
        position_ids = row["position_ids"],
        packed_seq_lengths = row["packed_seq_lengths"],
        use_cache = False,
    )
    assert len(refused) == 2 and any(refused) != pads
