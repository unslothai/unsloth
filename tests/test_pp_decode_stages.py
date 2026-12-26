# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Unsloth's one-token decode step cut between pipeline stages: a stage before the last hands on the residual stream,
the next one starts from it in place of an embedding. Same bits as the uncut step."""

import contextlib
import types

import pytest
import torch

from unsloth.models import llama as llama_module

HIDDEN, HEADS, LAYERS, ROWS, PAST = 32, 4, 4, 3, 5


def _model(dtype):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        hidden_size = HIDDEN,
        intermediate_size = 64,
        num_hidden_layers = LAYERS,
        num_attention_heads = HEADS,
        num_key_value_heads = 2,
        vocab_size = 64,
        max_position_embeddings = 128,
    )
    config.torch_dtype = dtype
    return LlamaForCausalLM(config).to(dtype)


def _attention(
    self,
    hidden_states,
    past_key_value,
    position_ids,
    do_prefill = False,
    attention_mask = None,
    rotary_seq_len = None,
):
    """Stands in for the GPU attention: depends on the layer's weights, its cache and the positions."""
    keys, values = past_key_value
    out = self.o_proj(self.q_proj(hidden_states)) + keys.mean() * position_ids[..., None]
    grown = torch.cat([keys, keys[:, :, -1:]], dim = 2)
    return out.to(hidden_states.dtype), (grown, values)


def _mlp(
    self,
    X,
    temp_gate = None,
    temp_up = None,
    **kwargs,
):
    return self(X)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cut", [1, 2, 3])
def test_a_decode_step_cut_between_stages_matches_the_whole_step(cut, dtype, monkeypatch):
    monkeypatch.setattr(llama_module, "onload_offloaded", lambda layer: None)
    monkeypatch.setattr(llama_module, "release_offloaded", lambda onloaded: None)
    monkeypatch.setattr(llama_module, "per_layer_device", lambda layer: (torch.device("cpu"), 0))
    monkeypatch.setattr(llama_module, "DEVICE_COUNT", 1)
    model = _model(dtype)
    step = llama_module._LlamaModel_fast_forward_inference(_attention, _mlp)
    past = [
        tuple(torch.randn(ROWS, 2, PAST, HIDDEN // HEADS, dtype = dtype) for _ in range(2))
        for _ in range(LAYERS)
    ]
    ids = torch.tensor([[3], [7], [11]])
    positions = torch.full((ROWS, 1), PAST)
    decoder = model.model

    def view(embed, layers, norm):
        body = types.SimpleNamespace(
            embed_tokens = embed, layers = list(layers), norm = norm, rotary_emb = None
        )
        return types.SimpleNamespace(config = model.config, max_seq_length = 128, model = body)

    with torch.no_grad():
        whole = step(view(decoder.embed_tokens, decoder.layers, decoder.norm), ids, past, positions)
        first = step(
            view(decoder.embed_tokens, decoder.layers[:cut], None), ids, past[:cut], positions
        )
        assert first.last_hidden_state.dtype == dtype
        last = step(
            view(lambda _: first.last_hidden_state.clone(), decoder.layers[cut:], decoder.norm),
            ids,
            past[cut:],
            positions,
        )
    assert torch.equal(last.last_hidden_state, whole.last_hidden_state)
    cache = [*first.past_key_values, *last.past_key_values]
    assert len(cache) == LAYERS and all(
        torch.equal(a[0], b[0]) for a, b in zip(cache, whole.past_key_values)
    )


def test_the_driver_takes_the_step_with_the_arguments_of_unsloths_generate():
    """Unsloth's prepare_inputs_for_generation always passes cache_position: it kept the fast step from ever running."""
    from unsloth.models import pp_driver

    model = _model(torch.float32)
    cache = pp_driver._pipeline_cache_class()(
        types.SimpleNamespace(parts = types.SimpleNamespace(decoder = model.model), dropped_caches = []),
        0,
    )
    cache.length = PAST
    given = llama_module._fast_prepare_inputs_for_generation(
        model,
        torch.ones(ROWS, PAST + 1, dtype = torch.long),
        attention_mask = torch.ones(ROWS, PAST + 1, dtype = torch.long),
        past_key_values = cache,
        use_cache = True,
    )
    assert given["cache_position"] is not None and given["input_ids"].shape == (ROWS, 1)
    told = []
    driver = types.SimpleNamespace(
        fast_step = True,
        told_slow = False,
        numbers = iter([1]),
        dropped_records = [],
        dropped_caches = [],
        _taken = lambda dropped: [],
        _adapters = dict,
        _autocast = lambda: (False, None),
        _tell = told.append,
        _drop = lambda dropped: None,
        stats = dict.fromkeys(("forwards", "microbatches", "decode_steps", "fast_decode_steps"), 0),
        _one_pass = contextlib.nullcontext,
        _decode_stage = lambda message: torch.zeros(ROWS, 1, HIDDEN),
    )
    kwargs = {k: v for k, v in given.items() if k not in ("past_key_values", "cache", "use_cache")}
    with torch.no_grad():
        assert pp_driver.PipelineDriver._decode(driver, cache, kwargs) is not None
        assert driver.stats["fast_decode_steps"] == 1 and cache.length == PAST + 1
        # What the step does not know takes the whole forward.
        assert (
            pp_driver.PipelineDriver._decode(
                driver, cache, {**kwargs, "token_type_ids": kwargs["input_ids"]}
            )
            is None
        )


def test_a_stage_reads_like_a_model_for_captured_steps():
    """What _decode_graphs reads of a model: this stage's weights only, and hidden states for the token."""
    from unsloth.models import _decode_graphs, pp_driver

    model = _model(torch.float32)
    decoder, layers = model.model, model.model.layers
    views = []
    for start, end in ((0, 2), (2, LAYERS)):
        stage = types.SimpleNamespace(
            start = start, end = end, is_first = start == 0, is_last = end == LAYERS
        )
        parts = types.SimpleNamespace(inner = model, decoder = decoder, layers = layers)
        driver = types.SimpleNamespace(view = None, stage = stage, parts = parts)
        views.append(pp_driver.PipelineDriver._stage_view(driver))
        assert driver.view is views[-1]
    first, last = ({id(p) for p in view.parameters()} for view in views)
    assert not first & last
    assert first | last == {id(p) for p in decoder.parameters()}
    assert _decode_graphs._host_embedding(views[0]) is None
    entry = _decode_graphs._host_embedding(views[1])
    entry.hidden = torch.ones(ROWS, 1, HIDDEN)
    assert entry(torch.zeros(ROWS, 1, dtype = torch.long)) is entry.hidden
    # Freed with the model's own decode memory before training.
    assert list(_decode_graphs._states(model)) == [_decode_graphs._state(views[1])]


def test_a_stage_knows_the_padding_and_positions_without_reading_the_gpu(monkeypatch):
    """Every stage gets the token's mask on the processor: a step with padding takes the padded graph and asks the GPU
    for nothing, and the padding stays on the GPU for the whole generate."""
    from unsloth.models import _decode_graphs, pp_driver

    model = _model(torch.float32)
    decoder = model.model
    stage = types.SimpleNamespace(
        start = 0, end = LAYERS, is_first = True, is_last = True, device = torch.device("cpu")
    )
    given = []

    def step(
        view,
        ids,
        past,
        positions,
        attention_mask = None,
    ):
        given.append((positions, attention_mask))
        return types.SimpleNamespace(
            last_hidden_state = torch.zeros(ROWS, 1, HIDDEN), past_key_values = past
        )

    held = types.SimpleNamespace(value = [None] * LAYERS, advance_fast = lambda kept: None)
    driver = types.SimpleNamespace(
        stage = stage,
        parts = types.SimpleNamespace(inner = model, decoder = decoder, layers = decoder.layers),
        model = model,
        view = None,
        graphs = None,
        is_driver = True,
        caches = {0: (held,)},
        _decode_step = lambda: step,
        _real_world = contextlib.nullcontext,
        _watch_kv = lambda on: None,
        _agree_on_decode = lambda: None,
    )
    driver._stage_view = lambda: pp_driver.PipelineDriver._stage_view(driver)
    monkeypatch.setattr(_decode_graphs, "enabled", lambda: False)
    mask = torch.ones(ROWS, PAST + 1, dtype = torch.long)
    for padding in (0, 2):
        mask[0, :padding] = 0
        positions = mask.cumsum(-1)[:, -1:] - 1
        message = {
            "table": torch.cat([torch.full((ROWS, 1), 7), positions, mask], dim = 1),
            "cache": (0, PAST),
            "autocast": (False, torch.bfloat16),
            "inference": False,
        }
        pp_driver.PipelineDriver._decode_stage(driver, message)
        got, kept = given[-1]
        assert got._unsloth_position_bound == got._unsloth_position_end == PAST + 1
        assert kept._unsloth_full is (padding == 0) and torch.equal(kept, mask)
    before = getattr(_decode_graphs._TLS, "call", None)
    pp_driver.PipelineDriver._generation(driver, True, 32)
    assert _decode_graphs._TLS.call == {} and _decode_graphs.MAX_LEN_HINT == 32
    pp_driver.PipelineDriver._generation(driver, False, None)
    assert _decode_graphs._TLS.call is before and driver.graphs is None


@pytest.mark.parametrize("swapped", [None, 0, 1])
def test_all_stages_take_the_one_token_step_or_none(swapped, monkeypatch, capsys):
    """offload_layers can put layers of one stage alone into host RAM: that stage has no one-token step, so the other
    one must not ask it for one."""
    from unsloth.models import pp_driver

    drivers = []
    for rank in range(2):
        layers = types.SimpleNamespace(_unsloth_block_swap = object() if rank == swapped else None)
        driver = types.SimpleNamespace(
            decode_step = object(),
            parts = types.SimpleNamespace(layers = layers),
            control = "control",
            _real_world = contextlib.nullcontext,
            told_slow = False,
            is_driver = rank == 1,
        )
        driver._decode_step = lambda d = driver: pp_driver.PipelineDriver._decode_step(d)
        drivers.append(driver)
    answers = [
        (d._decode_step() is not None, d.parts.layers._unsloth_block_swap is not None)
        for d in drivers
    ]

    def gather(found, mine, group):
        assert group == "control" and mine in answers
        found[:] = answers

    dist = types.SimpleNamespace(get_world_size = lambda group: 2, all_gather_object = gather)
    monkeypatch.setattr(pp_driver, "_dist", lambda: dist)
    for driver in drivers:
        pp_driver.PipelineDriver._agree_on_decode(driver)
    assert [d.fast_step for d in drivers] == [swapped is None] * 2
    assert capsys.readouterr().out.count("offload_layers") == (swapped is not None)
