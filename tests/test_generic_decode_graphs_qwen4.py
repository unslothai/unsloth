# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
    # Independent of GG._compressed_states, so the replay tests catch a helper that drops streams.
    out = []
    for name in ("compressed_states", "compression_tails"):
        streams = layer.__dict__.get(name) or {}
        out.extend(streams[k] for k in sorted(streams) if isinstance(streams[k], torch.Tensor))
    return out


def _states(cache):
    out = []
    for layer in cache.layers:
        out.append(torch.as_tensor(layer.get_seq_length()).clone().cpu())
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


@host_only
def test_qwen4_cache_with_compressed_streams_is_not_kept(host, model):
    # A kept cache makes the next call's prefill take the allocated-stream branch of the indexer update, a
    # Dynamo recompile of the compiled attention; the call ends without keeping graphs or cache.
    from transformers import StaticCache

    cache = StaticCache(config = model.config, max_cache_len = 32)
    ids, mask = _ids(1)
    with torch.inference_mode():
        model(input_ids = ids, attention_mask = mask, past_key_values = cache, use_cache = True)
    model.__dict__.pop(GG._ATTR, None)
    state = GG._state(model)
    state.graphs["key"] = object()
    state.cache_sig = (id(cache),)
    model.__dict__["_unsloth_generic_call_cache"] = cache
    GG.end(model, keep = True)
    assert state.kept is None and not state.graphs
    model.__dict__.pop(GG._ATTR, None)


def _host_table(model, host, monkeypatch):
    """Stands the PLE n-gram table in for one kept in host RAM: its lookup cannot be recorded (as a real
    capture refuses the host copy), and only it counts as a host parameter."""
    tables = [m.ngram_embedding for m in model.modules() if hasattr(m, "ngram_embedding")]
    assert len(tables) == 1
    table = tables[0]
    real = table.forward

    def lookup(ids):
        if host.recording:
            raise RuntimeError(
                "Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned."
            )
        return real(ids)

    monkeypatch.setattr(table, "forward", lookup)
    monkeypatch.setattr(GG, "_is_host_param", lambda p: p is table.weight, raising = False)
    return table


@host_only
@pytest.mark.parametrize("bsz,pads", [(1, ()), (3, (3, 0, 5))])
def test_qwen4_host_ngram_table_replays(host, model, monkeypatch, bsz, pads):
    # transformers keeps Qwen4's PLE n-gram table off the GPU (_no_placement_params): every decode step looks
    # its rows up on the host. The rows are looked up before the replay, so the step still records.
    model.__dict__.pop(GG._ATTR, None)
    _host_table(model, host, monkeypatch)
    ids, mask = _ids(bsz, pads = pads)
    new = 24
    eager_trace, graph_trace = [], []
    eager = _generate(model, ids, mask, False, new, eager_trace)
    graphed = _generate(model, ids, mask, True, new, graph_trace)
    s = GG.stats(model)
    assert torch.equal(eager, graphed), s
    assert s["captures"] == 1 and s["validations"] == 1 and s["replays"] == new - 2, s
    assert s["refusals"] == {} and s["check"]["mismatches"] == 0, s
    for step, (a, b) in enumerate(zip(eager_trace, graph_trace)):
        for x, y in zip(a, b):
            assert torch.equal(x, y), f"state differs after step {step}"
    model.__dict__.pop(GG._ATTR, None)


@host_only
@pytest.mark.parametrize("on_card", [False, True])
@pytest.mark.parametrize("bsz,pads", [(1, ()), (3, (3, 0, 5))])
def test_qwen4_frozen_ngram_table_replays(host, model, bsz, pads, on_card):
    # GGUF and large checkpoints load the table as unsloth_zoo's parameter-free class, whose host read cannot be
    # recorded either: its rows are looked up before the replay too. A table on the card is read inside the graph.
    frozen = pytest.importorskip("unsloth_zoo.frozen_table_store")
    (module,) = [m for m in model.modules() if hasattr(m, "ngram_embedding")]
    real = module.ngram_embedding

    class Store:
        num_rows = real.num_embeddings

        def resident_on(self, device):
            return on_card

        def gather(
            self,
            ids,
            dtype = None,
            host_ids = None,
        ):
            if host.recording and not on_card:
                raise RuntimeError("a host read cannot be recorded")
            return torch.nn.functional.embedding(ids, real.weight).to(dtype)

    table = frozen.UnslothFrozenTableEmbedding(
        real.num_embeddings, real.embedding_dim, dtype = real.weight.dtype
    )
    table.frozen_table_store = Store()
    ids, mask = _ids(bsz, pads = pads)
    new = 24
    eager = _generate(model, ids, mask, False, new, [])
    for name in (GG._ATTR, GG._NGRAM_MODULES):
        model.__dict__.pop(name, None)
    module.ngram_embedding = table
    try:
        graphed = _generate(model, ids, mask, True, new, [])
        s = GG.stats(model)
        outside = GG._host_ngram_modules(model)
        first = GG._fingerprint(model)
        table.frozen_table_store = Store()
        other = GG._fingerprint(model)
    finally:
        module.ngram_embedding = real
        for name in (GG._ATTR, GG._NGRAM_MODULES):
            model.__dict__.pop(name, None)
    assert torch.equal(eager, graphed), s
    assert s["captures"] == 1 and s["validations"] == 1 and s["replays"] == new - 2, s
    assert s["refusals"] == {} and s["check"]["mismatches"] == 0, s
    assert outside == ([] if on_card else [module])
    assert first is not None and (on_card or other != first)  # another table re-captures


@host_only
def test_qwen4_host_ngram_rows_are_validated(host, model, monkeypatch):
    # Rows that differ from the forward's own lookup fail validation: the key stays eager, tokens unchanged.
    model.__dict__.pop(GG._ATTR, None)
    _host_table(model, host, monkeypatch)
    real = getattr(GG, "_host_ngram_rows", None)
    if real is None:
        pytest.fail("no host n-gram rows: the step cannot record a host table lookup")

    def wrong(modules, ids, cache):
        rows = real(modules, ids, cache)
        return None if rows is None else tuple(r + 1 for r in rows)

    monkeypatch.setattr(GG, "_host_ngram_rows", wrong)
    ids, mask = _ids(1)
    eager = _generate(model, ids, mask, False, 12, [])
    graphed = _generate(model, ids, mask, True, 12, [])
    s = GG.stats(model)
    assert torch.equal(eager, graphed), s
    assert s["replays"] == 0 and s["refusals"].get("validation mismatch"), s
    model.__dict__.pop(GG._ATTR, None)


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda() or torch.version.hip is not None, reason = "NVIDIA CUDA")
def test_real_capture_host_ngram_table_qwen4(monkeypatch):
    import unsloth.models._decode_graphs as G

    monkeypatch.setattr(G, "ENABLED", True)
    dtype = torch.float16 if torch.cuda.get_device_capability()[0] < 8 else torch.bfloat16
    model = _tiny().to(dtype).cuda()
    for m in model.modules():
        if hasattr(m, "ngram_embedding"):
            m.ngram_embedding.cpu()
    assert {p.device.type for p in model.parameters()} == {"cuda", "cpu"}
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
    for a, b in zip(eager_trace, graph_trace):
        for x, y in zip(a, b):
            assert torch.equal(x, y)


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


class _HostEmbedding(torch.nn.Module):
    """Offloaded input embedding: meta weight, rows on the decoder's device; lookups raise while recording."""

    def __init__(self, real, host):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.empty_like(real.weight, device = "meta"), requires_grad = False
        )
        self.table = real.weight.detach().clone()
        self.host = host
        self.calls = 0
        self._unsloth_offload_hooks_installed = True

    def forward(self, ids):
        if self.host.recording:
            raise RuntimeError("Cannot copy between CPU and CUDA tensors during CUDA graph capture")
        self.calls += 1
        return torch.nn.functional.embedding(ids, self.table)


@host_only
@pytest.mark.parametrize("ngram", [False, True])
@pytest.mark.parametrize("bsz,pads", [(1, ()), (3, (3, 0, 5))])
def test_qwen4_offloaded_input_embedding_replays(host, model, monkeypatch, bsz, pads, ngram):
    real = model.get_input_embeddings()
    model.__dict__.pop(GG._ATTR, None)
    ids, mask = _ids(bsz, pads = pads)
    new = 24
    eager = _generate(model, ids, mask, False, new, [])
    if ngram:
        _host_table(model, host, monkeypatch)
    embedding = _HostEmbedding(real, host)
    model.set_input_embeddings(embedding)
    monkeypatch.setattr(type(model), "device", property(lambda self: torch.device("cpu")))
    try:
        graphed = _generate(model, ids, mask, True, new, [])
        s = GG.stats(model)
    finally:
        model.set_input_embeddings(real)
        model.__dict__.pop(GG._ATTR, None)
    assert torch.equal(eager, graphed), s
    assert s["captures"] == 1 and s["validations"] == 1 and s["replays"] == new - 2, s
    assert s["refusals"] == {} and s["check"]["mismatches"] == 0, s
    assert "forward" not in embedding.__dict__ and embedding.calls > 0
