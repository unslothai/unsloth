# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A layer-streamed LTX-2.5 batched encode (``encode_rows``: K prompts, one worker request) uploads each Gemma 4
decoder layer once for all K prompts, not once per prompt. Every prompt still runs its own batch-1 forward, so each
row equals its solo encode bit for bit. One prompt, the non-streamed path and the kill switch keep the per-prompt
loop."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from core.inference import video_ltx25_te_worker as worker

MAX_LEN = 12
PROMPTS = ["a cat on a sofa", "a dog in the snow", "rain on a window", "a red kite"]


def _tokenize(text, max_len = MAX_LEN):
    codes = [1 + (ord(c) % 31) for c in text][:max_len]
    ids = torch.zeros(1, max_len, dtype = torch.long)
    mask = torch.zeros(1, max_len, dtype = torch.long)
    ids[0, max_len - len(codes) :] = torch.tensor(codes)
    mask[0, max_len - len(codes) :] = 1
    return SimpleNamespace(input_ids = ids, attention_mask = mask)


def _model(
    width = 8,
    layers = 3,
    hf_outputs = True,
):
    """Gemma 4 layout in miniature. Tokens mix across the sequence, so a row's batch shape could matter.
    ``hf_outputs``: hidden states only when asked, plus ``last_hidden_state`` (the transformers contract)."""

    class Layer(torch.nn.Module):
        def __init__(self, scaled):
            super().__init__()
            self.proj = torch.nn.Linear(width, width)
            if scaled:
                self.register_buffer("gain", torch.full((width,), 0.75))

        def forward(self, h, mask):
            mixed = (h * mask[..., None]).mean(dim = 1, keepdim = True)
            h = torch.tanh(self.proj(h + mixed)) * mask[..., None]
            return h * self.gain if hasattr(self, "gain") else h

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            language = torch.nn.Module()
            language.embed_tokens = torch.nn.Embedding(32, width)
            language.layers = torch.nn.ModuleList(Layer(i == 1) for i in range(layers))
            language.norm = torch.nn.LayerNorm(width)
            inner = torch.nn.Module()
            inner.language_model = language
            inner.vision_tower = torch.nn.Linear(width, width)
            self.model = inner
            self.dtype = torch.float32

        def forward(
            self,
            input_ids,
            attention_mask,
            output_hidden_states,
            use_cache = None,
        ):
            language = self.model.language_model
            h = language.embed_tokens(input_ids)
            states = [h]
            for layer in language.layers:
                h = layer(h, attention_mask)
                states.append(h)
            last = language.norm(h)
            states[-1] = last
            if not hf_outputs:
                return SimpleNamespace(hidden_states = tuple(states))
            return SimpleNamespace(
                last_hidden_state = last,
                hidden_states = tuple(states) if output_hidden_states else None,
            )

    return Model().eval()


class _Count:
    """Counts decoder-layer onloads (``_Onload.add`` on one streamed layer)."""

    def __init__(self, monkeypatch, layers):
        self.layer_ids = {id(layer) for layer in layers}
        self.layer_onloads = 0
        real_add = worker._Onload.add

        def add(
            onload,
            modules,
            recurse = True,
        ):
            if len(modules) == 1 and id(modules[0]) in self.layer_ids:
                self.layer_onloads += 1
            return real_add(onload, modules, recurse)

        monkeypatch.setattr(worker._Onload, "add", add)


def _solo(model, config, text):
    return worker._run_encode(model, dict(config), _tokenize(text), "cpu", None)


def _batch(
    model,
    config,
    prompts,
    stream = True,
):
    parts = worker._stream_parts(model) if stream else None
    return worker._run_encode(model, config, [_tokenize(p) for p in prompts], "cpu", parts)


@pytest.fixture(autouse = True)
def _defaults(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LTX25_TE_STREAM_BATCH", raising = False)
    monkeypatch.setattr(worker, "_empty_accelerator_cache", lambda device: None)


def _host_ptrs(model):
    return {id(t): t.data_ptr() for t in list(model.parameters()) + list(model.buffers())}


@pytest.mark.parametrize("compact", [False, True])
def test_streamed_batch_uploads_each_layer_once_and_every_row_equals_its_solo_encode(
    monkeypatch, compact
):
    model = _model()
    config = {"_compact": compact}
    solos = [_solo(model, config, p) for p in PROMPTS]
    host = _host_ptrs(model)
    count = _Count(monkeypatch, worker._stream_parts(model)[2])
    embeds, masks = _batch(model, config, PROMPTS)

    assert count.layer_onloads == 3  # one per layer for all 4 prompts, not 3 * 4
    assert config["_stream_stats"]["stream_rows"] == 4
    assert config["_stream_stats"]["layer_onloads"] == 3
    for (embed, mask), (solo_embed, solo_mask) in zip(zip(embeds, masks), solos):
        assert embed.device.type == "cpu" and embed.dtype == solo_embed.dtype
        assert embed.shape == solo_embed.shape and torch.equal(embed, solo_embed)
        assert torch.equal(mask, solo_mask)
    # every weight is back on its host storage, and no hook is left behind
    assert _host_ptrs(model) == host
    for layer in model.model.language_model.layers:
        assert not layer._forward_pre_hooks and not layer._forward_hooks


def test_lookahead_still_uploads_each_layer_once_and_waits_for_it(monkeypatch):
    """With the copy-stream lookahead the shared layers stay correct (a missed readiness wait reads NaN)."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "_ltx25_te_prefetch_sim", Path(__file__).with_name("test_video_ltx25_te_prefetch.py")
    )
    sibling = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sibling)
    _SimUploads = sibling._SimUploads

    model = _model()
    config = {}
    solos = [_solo(model, config, p) for p in PROMPTS]
    log = []
    sim = _SimUploads(log)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(worker, "_lookahead_ops", lambda device: sim)
    embeds, _masks = _batch(model, config, PROMPTS)
    assert sim.uploads == 3 and config["_stream_stats"]["prefetched_layers"] == 3
    assert sim.max_live == 2 and sim.live_uploads() == 0
    for embed, (solo_embed, _m) in zip(embeds, solos):
        assert torch.equal(embed, solo_embed)


def test_one_prompt_keeps_the_per_prompt_forward(monkeypatch):
    model = _model()
    config = {}
    solo = _solo(model, config, PROMPTS[0])
    count = _Count(monkeypatch, worker._stream_parts(model)[2])
    monkeypatch.setattr(
        worker,
        "_forward_rows_streamed",
        lambda *a, **k: pytest.fail("one prompt took the row path"),
    )
    embeds, masks = _batch(model, config, PROMPTS[:1])
    assert count.layer_onloads == 3 and "stream_rows" not in config["_stream_stats"]
    assert torch.equal(embeds[0], solo[0]) and torch.equal(masks[0], solo[1])


def test_the_non_streamed_path_is_unchanged(monkeypatch):
    model = _model()
    config = {}
    solos = [_solo(model, config, p) for p in PROMPTS]
    monkeypatch.setattr(
        worker,
        "_forward_rows_streamed",
        lambda *a, **k: pytest.fail("non-streamed took the row path"),
    )
    embeds, _masks = _batch(model, config, PROMPTS, stream = False)
    assert "stream_rows" not in config["_stream_stats"]
    for embed, (solo_embed, _m) in zip(embeds, solos):
        assert torch.equal(embed, solo_embed)


def test_kill_switch_streams_every_layer_once_per_prompt(monkeypatch):
    model = _model()
    config = {}
    solos = [_solo(model, config, p) for p in PROMPTS]
    count = _Count(monkeypatch, worker._stream_parts(model)[2])
    monkeypatch.setenv("UNSLOTH_LTX25_TE_STREAM_BATCH", "0")
    embeds, _masks = _batch(model, config, PROMPTS)
    assert count.layer_onloads == 3 * 4 and "stream_rows" not in config["_stream_stats"]
    for embed, (solo_embed, _m) in zip(embeds, solos):
        assert torch.equal(embed, solo_embed)


def test_a_model_without_the_transformers_outputs_declines_to_the_per_prompt_loop(monkeypatch):
    model = _model(hf_outputs = False)
    config = {}
    solos = [_solo(model, config, p) for p in PROMPTS]
    count = _Count(monkeypatch, worker._stream_parts(model)[2])
    embeds, _masks = _batch(model, config, PROMPTS)
    # the declined attempt streamed once (3), the rerun once per prompt (12)
    assert count.layer_onloads == 3 + 12 and "stream_rows" not in config["_stream_stats"]
    assert config["_stream_stats"]["layer_onloads"] == 12
    for embed, (solo_embed, _m) in zip(embeds, solos):
        assert torch.equal(embed, solo_embed)


def test_a_failing_row_raises_its_own_error_without_hanging_and_restores_the_weights(monkeypatch):
    model = _model()
    host = _host_ptrs(model)
    layer = model.model.language_model.layers[1]
    calls = []

    def boom(module, args):
        calls.append(1)
        if len(calls) == 3:  # the third prompt at layer 1
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    handle = layer.register_forward_pre_hook(boom)
    try:
        with pytest.raises(torch.OutOfMemoryError):
            _batch(model, {}, PROMPTS)
    finally:
        handle.remove()
    assert _host_ptrs(model) == host
    for each in model.model.language_model.layers:
        assert not each._forward_pre_hooks and not each._forward_hooks


def test_a_failed_batch_frees_every_row_state_without_the_cycle_collector():
    """The OOM retry runs right after the failure: no row's live state may wait on a ``gc`` pass."""
    model = _model()
    layer = model.model.language_model.layers[1]
    refs = []

    def boom(module, args):
        refs.append(weakref.ref(args[0]))
        if len(refs) == 3:
            raise torch.OutOfMemoryError("CUDA out of memory (simulated)")

    handle = layer.register_forward_pre_hook(boom)
    gc.collect()
    gc.disable()
    try:
        try:
            _batch(model, {}, PROMPTS)
        except torch.OutOfMemoryError:
            pass
        else:
            pytest.fail("the simulated out of memory error was swallowed")
        assert [ref() is None for ref in refs] == [True] * len(refs)
    finally:
        gc.enable()
        handle.remove()


def test_real_gemma4_unified_rows_equal_solo_encodes(monkeypatch):
    """The real transformers Gemma 4 forward (sliding + full attention, KV sharing): rows match solo encodes."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4UnifiedForConditionalGeneration"):
        pytest.skip("transformers without Gemma 4 Unified")
    config = transformers.Gemma4UnifiedConfig(
        text_config = dict(
            vocab_size = 64,
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 6,
            num_attention_heads = 2,
            num_key_value_heads = 1,
            head_dim = 16,
            sliding_window = 4,
            layer_types = ["sliding_attention", "sliding_attention", "full_attention"] * 2,
            num_kv_shared_layers = 2,
            max_position_embeddings = 128,
        )
    )
    torch.manual_seed(0)
    model = transformers.Gemma4UnifiedForConditionalGeneration(config).to(torch.bfloat16).eval()
    for compact in (False, True):
        cfg = {"_compact": compact}
        solos = [_solo(model, cfg, p) for p in PROMPTS]
        count = _Count(monkeypatch, worker._stream_parts(model)[2])
        embeds, masks = _batch(model, cfg, PROMPTS)
        monkeypatch.undo()
        monkeypatch.setattr(worker, "_empty_accelerator_cache", lambda device: None)
        assert count.layer_onloads == 6 and cfg["_stream_stats"]["stream_rows"] == 4
        for embed, (solo_embed, solo_mask), mask in zip(embeds, solos, masks):
            assert embed.dtype == torch.bfloat16 and torch.equal(embed, solo_embed)
            assert torch.equal(mask, solo_mask)
