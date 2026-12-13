# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Decode CUDA graphs for Qwen4 (qwen4_moe): linear-attention layers that size 3 state slots and fill only
some, plus full-attention StaticCompressedLayers holding the QSA indexer's compressed streams. Host
stand-in backend; the real-CUDA variant is gpu-marked."""

import contextlib
import os
import sys
import types

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)

import unsloth.models._generic_decode_graphs as GG

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_generic_decode_graphs import _Host  # noqa: E402
from real_accelerator import has_real_cuda  # noqa: E402


@pytest.fixture
def host(monkeypatch):
    backend = type("Host", (_Host,), {"graphs": []})
    monkeypatch.setattr(GG, "_BACKEND", backend)
    return backend


def test_linear_reason_ignores_unused_state_slots(host):
    # Qwen4 layout: 3 slots, slot 0 filled by prefill, slots 1-2 never used by this layer.
    conv, rec = torch.zeros(1, 2, 3), torch.zeros(1, 2, 4, 4)
    layer = types.SimpleNamespace(
        conv_states = {0: conv, 1: None, 2: None},
        recurrent_states = {0: rec, 1: None, 2: None},
        has_previous_state = {0: True, 1: False, 2: False},
        is_conv_states_initialized = {0: True, 1: False, 2: False},
        is_recurrent_states_initialized = {0: True, 1: False, 2: False},
    )
    assert GG._linear_reason(layer) is None
    # A used conv slot that has not taken its prefill is still refused.
    layer.conv_states[1] = torch.zeros(1, 2, 3)
    layer.is_conv_states_initialized[1] = True
    assert GG._linear_reason(layer) == "uninitialized layer"
    layer.has_previous_state[1] = True
    assert GG._linear_reason(layer) is None
    # Nothing used yet (before prefill).
    empty = types.SimpleNamespace(
        conv_states = {0: None},
        recurrent_states = {0: None},
        has_previous_state = {0: False},
        is_conv_states_initialized = {0: False},
        is_recurrent_states_initialized = {0: False},
    )
    assert GG._linear_reason(empty) == "uninitialized layer"


def test_compressed_states_listed():
    a, b = torch.zeros(1, 4, 8), torch.zeros(1, 4, 8)
    layer = types.SimpleNamespace(
        compressed_states = {"indexer": a}, compression_tails = {"indexer": b}
    )
    assert GG._compressed_states(layer) == [a, b]
    assert GG._compressed_states(types.SimpleNamespace()) == []


qwen4 = pytest.importorskip("transformers.models.qwen4_moe")
from transformers import cache_utils  # noqa: E402

if getattr(cache_utils, "StaticCompressedLayer", None) is None:
    pytest.skip("transformers without StaticCompressedLayer", allow_module_level = True)

host_only = pytest.mark.skipif(
    torch.cuda.is_available(), reason = "CPU stand-in: Triton GDN kernels on a CUDA host"
)


def _tiny():
    from transformers import Qwen4MoeForCausalLM
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    torch.manual_seed(0)
    config = Qwen4MoeTextConfig(
        vocab_size = 1000,
        hidden_size = 64,
        num_hidden_layers = 4,
        layer_types = ["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads = 4,
        num_key_value_heads = 1,
        head_dim = 16,
        linear_num_key_heads = 2,
        linear_num_value_heads = 4,
        linear_key_head_dim = 16,
        linear_value_head_dim = 16,
        linear_conv_kernel_dim = 4,
        num_experts = 4,
        num_experts_per_tok = 2,
        moe_intermediate_size = 32,
        shared_expert_intermediate_size = 32,
        hc_lowrank = 8,
        ple_embed_dim = 64,
        ple_layer_ids = [2],
        ngram_vocab_size_base = 2000,
        split_ngram_parts = 8,
        make_ngram_vocab_size_divisible_by = 8,
        indexer_n_heads = 2,
        indexer_head_dim = 16,
        indexer_budget = 4,
        indexer_compress_ratio = 4,
        max_position_embeddings = 1024,
        mtp_num_hidden_layers = 0,
        eos_token_id = 2,
        bos_token_id = 1,
    )
    return Qwen4MoeForCausalLM(config).float().eval()


@pytest.fixture(scope = "module")
def model():
    return _tiny()


def _ids(
    bsz,
    length = 9,
    pads = (),
    seed = 1,
):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, 1000, (bsz, length), generator = g)
    mask = torch.ones_like(ids)
    for row, pad in enumerate(pads):
        ids[row, :pad] = 0
        mask[row, :pad] = 0
    return ids, mask


def _compressed(layer):
    # Read here, not via the module helper, so the replay tests fail on behaviour where it is missing.
    out = []
    for name in ("compressed_states", "compression_tails"):
        streams = layer.__dict__.get(name) or {}
        out.extend(streams[k] for k in sorted(streams) if isinstance(streams[k], torch.Tensor))
    return out


def _states(cache):
    out = []
    for layer in cache.layers:
        if type(layer) is cache_utils.LinearAttentionLayer:
            out.extend(GG._linear_states(layer))
        out.extend(_compressed(layer))
    return out


def _generate(model, ids, mask, graphs, new, trace):
    from unsloth.models import vision

    def hook(module, args, kwargs, output):
        cache = kwargs.get("past_key_values")
        if cache is None:
            cache = kwargs.get("cache")
        if cache is not None:
            trace.append([t.clone() for t in _states(cache)])

    handle = model.register_forward_hook(hook, with_kwargs = True)
    scope = vision._GraphDecodeSteps(model) if graphs else contextlib.nullcontext()
    try:
        with torch.inference_mode(), scope:
            return model.generate(
                input_ids = ids,
                attention_mask = mask,
                max_new_tokens = new,
                min_new_tokens = new,
                do_sample = False,
                cache_implementation = "static",
                pad_token_id = 0,
                disable_compile = True,
            )
    finally:
        handle.remove()


@host_only
@pytest.mark.parametrize("bsz,pads", [(1, ()), (3, (3, 0, 5))])
def test_qwen4_decode_replays_with_eager_tokens_and_states(host, model, bsz, pads):
    model.__dict__.pop(GG._ATTR, None)
    ids, mask = _ids(bsz, pads = pads)
    new = 40
    eager_trace, graph_trace = [], []
    eager = _generate(model, ids, mask, False, new, eager_trace)
    graphed = _generate(model, ids, mask, True, new, graph_trace)
    s = GG.stats(model)
    assert torch.equal(eager, graphed), s
    assert s["captures"] == 1 and s["validations"] == 1 and s["replays"] == new - 2, s
    assert s["refusals"] == {}, s
    assert len(eager_trace) == len(graph_trace) == new
    for step, (a, b) in enumerate(zip(eager_trace, graph_trace)):
        assert len(a) == len(b) > 0
        for x, y in zip(a, b):
            assert torch.equal(x, y), f"state differs after step {step}"


@host_only
def test_qwen4_cache_reason(host, model):
    from transformers import StaticCache

    cache = StaticCache(config = model.config, max_cache_len = 32)
    assert any(type(l) is cache_utils.StaticCompressedLayer for l in cache.layers)
    assert GG._cache_reason(cache) == "uninitialized layer"
    ids, mask = _ids(1)
    with torch.inference_mode():
        model(input_ids = ids, attention_mask = mask, past_key_values = cache, use_cache = True)
    # Unused linear state slots stay False after prefill; the layer is still ready.
    assert any(
        not all(l.has_previous_state.values())
        for l in cache.layers
        if type(l) is cache_utils.LinearAttentionLayer
    )
    compressed = [l for l in cache.layers if type(l) is cache_utils.StaticCompressedLayer]
    assert compressed and _compressed(compressed[0])
    assert GG._cache_reason(cache) is None
    compressed[0].record_past = True
    assert GG._cache_reason(cache) == "compressed layer recording its past"
    compressed[0].record_past = False


@host_only
def test_qwen4_snapshot_restores_compression_tail(host, model, monkeypatch):
    # Not vacuous: without the compressed streams in the snapshot, an undone replay advances the tail twice.
    real = GG._snapshot

    def without_compressed(cache, rows = True):
        host_part, device = real(cache, rows)
        skip = {id(t) for layer in cache.layers for t in GG._compressed_states(layer)}
        return host_part, [entry for entry in device if id(entry[0]) not in skip]

    monkeypatch.setattr(GG, "_snapshot", without_compressed)
    model.__dict__.pop(GG._ATTR, None)
    ids, mask = _ids(1)
    eager_trace, graph_trace = [], []
    _generate(model, ids, mask, False, 12, eager_trace)
    _generate(model, ids, mask, True, 12, graph_trace)
    assert any(
        not torch.equal(x, y) for a, b in zip(eager_trace, graph_trace) for x, y in zip(a, b)
    )


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda() or torch.version.hip is not None, reason = "NVIDIA CUDA")
def test_real_capture_matches_eager_qwen4(monkeypatch):
    import unsloth.models._decode_graphs as G

    monkeypatch.setattr(G, "ENABLED", True)
    dtype = torch.float16 if torch.cuda.get_device_capability()[0] < 8 else torch.bfloat16
    model = _tiny().to(dtype).cuda()
    model.__dict__.pop(GG._ATTR, None)
    ids, mask = _ids(2, pads = (3, 0))
    ids, mask = ids.cuda(), mask.cuda()
    eager_trace, graph_trace = [], []
    eager = _generate(model, ids, mask, False, 48, eager_trace)
    graphed = _generate(model, ids, mask, True, 48, graph_trace)
    s = GG.stats(model)
    assert torch.equal(eager, graphed), s
    assert s["captures"] == 1 and s["replays"] == 46 and not s["refusals"], s
    assert s["check"]["mismatches"] == 0, s
