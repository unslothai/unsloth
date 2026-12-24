# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""A full static sliding window written as a ring during CUDA-graph decode (_generic_decode_graphs._ring_update):
the same window contents and attention as transformers' rolling window, no full-window copy per token, and an
ordered cache whenever anything else reads it."""

import contextlib
import os
import sys
import types

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models._generic_decode_graphs as GG
from unsloth.models import vision

from transformers import AutoModelForCausalLM
from transformers import cache_utils

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_generic_decode_graphs import GEMMA3, _Host, _fresh, _ids  # noqa: E402

pytestmark = pytest.mark.skipif(
    not GG._rolling_update_classes(), reason = "no rolling static sliding layer"
)


def test_imports_this_tree():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(GG.__file__).startswith(here)


@pytest.fixture
def host(monkeypatch):
    backend = type("Host", (_Host,), {"graphs": []})
    monkeypatch.setattr(GG, "_BACKEND", backend)
    return backend


def _layer(cls, window):
    try:
        return cls(max_cache_len = 64, sliding_window = window)
    except TypeError:
        return cls(sliding_window = window)


def _ordered(layer, t):
    ring = layer.__dict__.get(GG._RING)
    if ring is None:
        return t
    size = t.shape[-2]
    return t.index_select(-2, torch.remainder(torch.arange(size) + ring, size))


def _attend(q, k, v):
    return torch.softmax(q @ k.transpose(-1, -2) / k.shape[-1] ** 0.5, -1) @ v


@pytest.mark.parametrize("prompt", [3, 11])
def test_ring_layer_holds_the_rolled_window(host, monkeypatch, prompt):
    cls, counter = GG._rolling_update_classes()[0]
    original = cls.__dict__["update"]
    ring_update = GG._ring_update(original, counter)
    window = 6
    rolled, ring = _layer(cls, window), _layer(cls, window)
    rolls = []
    real_roll = torch.Tensor.roll
    monkeypatch.setattr(
        torch.Tensor, "roll", lambda t, *a, **k: rolls.append(1) or real_roll(t, *a, **k)
    )
    g = torch.Generator().manual_seed(0)
    position = expected = 0
    # Prefill, one-token steps for several wraps, a multi-token step in the middle, then more steps.
    for q_len in [prompt] + [1] * 17 + [2] + [1] * 9:
        k, v, q = (torch.randn(2, 1, q_len, 4, generator = g) for _ in range(3))
        kwargs = {"cache_position": torch.arange(position, position + q_len)}
        a = original(rolled, k, v, kwargs)
        rolls_before = len(rolls)
        b = ring_update(ring, k, v, kwargs)
        if position == 0:
            ring.__dict__[GG._RING] = torch.zeros(1, dtype = torch.long)
            ring.__dict__[GG._RING_FROM] = prompt + window
        on = q_len == 1 and position >= prompt + window
        # Ring steps move no window rows; the rest are transformers' own update on an ordered window.
        assert (len(rolls) == rolls_before) == on or not (position >= window and q_len == 1)
        position += q_len
        assert ring.__dict__[counter] == rolled.__dict__[counter] == position
        for x, y in ((ring.keys, rolled.keys), (ring.values, rolled.values)):
            assert torch.equal(_ordered(ring, x), y)
        # A multi-token step puts the window back in order: the ring restarts at slot 0.
        expected = (expected + 1) % window if on else 0
        assert int(ring.__dict__[GG._RING]) == expected
        if not on:
            assert int(ring.__dict__[GG._RING]) == 0 and torch.equal(b[0], a[0])
        # Attention over the returned window is the rolled one up to summation order.
        torch.testing.assert_close(_attend(q, *b), _attend(q, *a), rtol = 1e-5, atol = 1e-6)
    GG._unrotate(ring)
    assert torch.equal(ring.keys, rolled.keys) and torch.equal(ring.values, rolled.values)
    assert int(ring.__dict__[GG._RING]) == 0


@pytest.fixture(scope = "module")
def gemma3():
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(
        GEMMA3, dtype = torch.float32, sliding_window = 8
    ).eval()


def _generate(
    model,
    ids,
    mask,
    graphs,
    new,
    scope_outside = False,
):
    scope = vision._GraphDecodeSteps(model) if graphs else contextlib.nullcontext()
    # generate() enters the graph scope outside inference mode, so end() runs after it exits.
    outer, inner = (
        (scope, torch.inference_mode()) if scope_outside else (torch.inference_mode(), scope)
    )
    with outer, inner:
        return model.generate(
            input_ids = ids,
            attention_mask = mask,
            max_new_tokens = new,
            min_new_tokens = new,
            do_sample = False,
            cache_implementation = "static",
            pad_token_id = 0,
            disable_compile = True,
            return_dict_in_generate = True,
        )


def _sliding(cache):
    return [l for l in cache.layers if type(l) in GG._SLIDING_LAYERS]


@pytest.mark.parametrize("scope_outside", [False, True])
@pytest.mark.parametrize("bsz,pad,length", [(1, 0, 3), (2, 2, 5), (1, 0, 12)])
def test_graphed_decode_uses_the_ring_and_matches_eager(
    host, gemma3, monkeypatch, bsz, pad, length, scope_outside
):
    window = gemma3.config.sliding_window
    new = 5 * window
    ids, mask = _ids(gemma3, bsz, length, pad)
    _fresh(gemma3)
    eager = _generate(gemma3, ids, mask, False, new)
    states, owned = [], []
    window_state = GG._window_state

    def recorder(cache):
        states.append(window_state(cache))
        # Fused writers that bypass layer.update (zoo gpt-oss) step aside for an instance `update`.
        owned.extend("update" in l.__dict__ for l in _sliding(cache) if GG._RING_FROM in l.__dict__)
        return states[-1]

    monkeypatch.setattr(GG, "_window_state", recorder)
    rolls = []
    real_roll = torch.Tensor.roll
    monkeypatch.setattr(
        torch.Tensor, "roll", lambda t, *a, **k: rolls.append(1) or real_roll(t, *a, **k)
    )
    graphed = _generate(gemma3, ids, mask, True, new, scope_outside)
    s = GG.stats(gemma3)
    assert torch.equal(eager.sequences, graphed.sequences)
    # Keys: filling (a prompt shorter than the window), rolling, ring.
    keys = 2 + (length < window)
    assert not s["refusals"] and s["captures"] == keys and s["validations"] == keys, s
    assert any("ring" in st for st in states) and any(True in st for st in states)
    # Rolls only between the window filling and lying past the prompt (eager warm-up of that key + replays).
    assert 0 < len(rolls) <= 2 * len(_sliding(graphed.past_key_values)) * 2 * (length + 1), len(
        rolls
    )
    # The returned cache is back in position order with the ring index at 0 and the class unpatched.
    for a, b in zip(_sliding(eager.past_key_values), _sliding(graphed.past_key_values)):
        torch.testing.assert_close(b.keys, a.keys, rtol = 1e-4, atol = 1e-5)
        torch.testing.assert_close(b.values, a.values, rtol = 1e-4, atol = 1e-5)
        assert int(b.__dict__[GG._RING]) == 0 and GG._RING_FROM not in b.__dict__
        assert "update" not in b.__dict__
    assert owned and all(owned)
    for cls, _ in GG._rolling_update_classes():
        assert not getattr(cls.__dict__["update"], "_unsloth_ring", False)


def test_ring_off_keeps_the_rolling_window(host, gemma3, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DECODE_SLIDING_RING", "0")
    ids, mask = _ids(gemma3, 1, 3)
    _fresh(gemma3)
    out = _generate(gemma3, ids, mask, True, 3 * gemma3.config.sliding_window)
    assert GG.stats(gemma3)["captures"] == 2
    assert all(GG._RING not in l.__dict__ for l in _sliding(out.past_key_values))


def test_chunked_attention_and_custom_masks_stay_rolling():
    chunked = types.SimpleNamespace(config = types.SimpleNamespace(attention_chunk_size = 8))
    assert not GG._ring_model_ok(chunked)
    typed = types.SimpleNamespace(
        config = types.SimpleNamespace(layer_types = ["chunked_attention", "full_attention"])
    )
    assert not GG._ring_model_ok(typed)
    sliding = types.SimpleNamespace(
        config = types.SimpleNamespace(layer_types = ["sliding_attention", "full_attention"])
    )
    assert GG._ring_model_ok(sliding)
    # A caller-built 4D or per layer type mask may mask any slot; transformers' step masks come from a 2D one.
    for caller_mask, ok in [
        (None, True),
        (torch.ones(1, 3), True),
        (torch.ones(1, 1, 3, 3), False),
        ({"sliding_attention": torch.ones(1, 1, 3, 3)}, False),
    ]:
        scope = vision._GraphDecodeSteps.__new__(vision._GraphDecodeSteps)
        scope.caller_mask = caller_mask
        holder = torch.nn.Module()
        GG.begin(holder, scope.caller_mask)
        assert GG._state(holder).ring_mask_ok is ok
        GG.end(holder)
    # Returned attention weights would have their key axis in ring slot order.
    holder = torch.nn.Module()
    GG.begin(holder, None, True)
    assert GG._state(holder).ring_mask_ok is False
    GG.end(holder)
    state = types.SimpleNamespace(ring_layers = [], ring_mask_ok = False)
    cls = GG._rolling_update_classes()[0][0]
    GG._ring_scope(True)
    try:
        layer = _layer(cls, 4)
        layer.update(
            torch.zeros(1, 1, 2, 4), torch.zeros(1, 1, 2, 4), {"cache_position": torch.arange(2)}
        )
        cache = types.SimpleNamespace(layers = [layer])
        GG._enable_ring(state, sliding, cache)
        assert state.ring_layers == []
        state.ring_mask_ok = True
        GG._enable_ring(state, sliding, cache)
        assert state.ring_layers == [layer] and layer.__dict__[GG._RING_FROM] == 2 + 4
    finally:
        GG._unrotate_layers(state)
        GG._ring_scope(False)


def test_step_that_starts_the_ring_is_never_captured(host, gemma3, monkeypatch):
    # A one-token prompt: the only rolling step is the one before the ring starts; its warm-up would leave
    # the recording to run the ring branch under the rolling key.
    ids, mask = _ids(gemma3, 1, 1)
    _fresh(gemma3)
    eager = _generate(gemma3, ids, mask, False, 3 * gemma3.config.sliding_window)
    crossing = []
    capture = GG._capture

    def recorder(state, key, forward, kwargs, leaves, full_cache):
        for layer in _sliding(GG._self_attention_cache(full_cache)):
            count = GG._host_counter(layer)
            crossing.append(not GG._ring_on(layer, count) and GG._ring_on(layer, count + 1))
        return capture(state, key, forward, kwargs, leaves, full_cache)

    monkeypatch.setattr(GG, "_capture", recorder)
    graphed = _generate(gemma3, ids, mask, True, 3 * gemma3.config.sliding_window)
    assert torch.equal(eager.sequences, graphed.sequences)
    assert crossing and not any(crossing), crossing
    assert GG.stats(gemma3)["refusals"] == {"sliding window becomes a ring in this step": 1}


def test_step_4d_masks_from_transformers_keep_the_ring(host, monkeypatch):
    # Every layer sliding: transformers hands each decode step a 4D mask built from the caller's 2D one.
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained("hf-internal-testing/tiny-random-MistralForCausalLM")
    config.sliding_window = 8
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config).eval()
    masks = []
    enable = GG._enable_ring
    monkeypatch.setattr(
        GG,
        "_enable_ring",
        lambda state, m, cache: masks.append(state.ring_mask_ok) or enable(state, m, cache),
    )
    ids, mask = _ids(model, 2, 5, 2)
    _fresh(model)
    eager = _generate(model, ids, mask, False, 4 * config.sliding_window)
    states = []
    window_state = GG._window_state
    monkeypatch.setattr(
        GG, "_window_state", lambda cache: states.append(window_state(cache)) or states[-1]
    )
    graphed = _generate(model, ids, mask, True, 4 * config.sliding_window, True)
    assert torch.equal(eager.sequences, graphed.sequences)
    assert masks == [True] and any("ring" in st for st in states)
    assert not GG.stats(model)["refusals"]


def test_failed_scope_entry_releases_the_ring_patch(gemma3, monkeypatch):
    cls, _ = GG._rolling_update_classes()[0]
    original = cls.__dict__["update"]
    monkeypatch.setenv("UNSLOTH_DECODE_SLIDING_RING", "1")

    def boom(self):
        raise RuntimeError("enter failed")

    monkeypatch.setattr(vision._EagerDecodeSteps, "__enter__", boom)
    with pytest.raises(RuntimeError, match = "enter failed"):
        with vision._GraphDecodeSteps(gemma3):
            pass
    assert GG._RING_USERS[0] == 0 and not GG._RING_PATCHED
    assert cls.__dict__["update"] is original


@pytest.mark.parametrize("via", ["kwarg", "generation_config"])
def test_output_attentions_keeps_the_rolling_window(host, gemma3, monkeypatch, via):
    ids, mask = _ids(gemma3, 1, 3)
    _fresh(gemma3)
    kwargs = dict(input_ids = ids, attention_mask = mask)
    if via == "kwarg":
        kwargs["output_attentions"] = True
    else:
        monkeypatch.setattr(gemma3.generation_config, "output_attentions", True, raising = False)
    scope = vision._GraphDecodeSteps(gemma3, kwargs)
    assert scope.attentions
    seen = []
    enable = GG._enable_ring

    def recorder(state, model, cache):
        enable(state, model, cache)
        seen.append(len(state.ring_layers))

    monkeypatch.setattr(GG, "_enable_ring", recorder)
    with torch.inference_mode(), scope:
        gemma3.generate(
            **kwargs,
            max_new_tokens = 3 * gemma3.config.sliding_window,
            do_sample = False,
            cache_implementation = "static",
            pad_token_id = 0,
            disable_compile = True,
            return_dict_in_generate = True,
        )
    assert seen == [0], seen


def _ring_layer(state):
    # Inside the ring scope: the cached class list (a fresh scan sees the patched update).
    cls = GG._rolling_classes()[0][0]
    layer = _layer(cls, 4)
    layer.update(
        torch.randn(1, 1, 2, 4), torch.randn(1, 1, 2, 4), {"cache_position": torch.arange(2)}
    )
    sliding = types.SimpleNamespace(
        config = types.SimpleNamespace(layer_types = ["sliding_attention", "full_attention"])
    )
    GG._enable_ring(state, sliding, types.SimpleNamespace(layers = [layer]))
    assert state.ring_layers == [layer]
    return layer


@pytest.mark.parametrize("steps", [0, 3, 4, 5, 9])
def test_end_unrotates_only_layers_the_ring_wrote(host, monkeypatch, steps):
    # A call that stops before prompt + window (short or early EOS) never wrote the ring: no full-window copy.
    calls = []
    unrotate = GG._unrotate
    monkeypatch.setattr(GG, "_unrotate", lambda layer: (calls.append(layer), unrotate(layer)))
    state = types.SimpleNamespace(ring_layers = [], ring_mask_ok = True)
    GG._ring_scope(True)
    try:
        with torch.inference_mode():
            layer = _ring_layer(state)
            start = layer.__dict__[GG._RING_FROM]
            for i in range(steps):
                layer.update(
                    torch.randn(1, 1, 1, 4),
                    torch.randn(1, 1, 1, 4),
                    {"cache_position": torch.tensor([2 + i])},
                )
            wrote = GG._host_counter(layer) > start
            # The ring path ran iff the host counter passed its start.
            assert wrote == (steps > start - 2)
            keys = _ordered(layer, layer.keys).clone()
        GG._unrotate_layers(state)
    finally:
        GG._ring_scope(False)
    assert (len(calls) == 1) == wrote
    assert GG._RING_FROM not in layer.__dict__ and "update" not in layer.__dict__
    assert int(layer.__dict__[GG._RING]) == 0
    torch.testing.assert_close(layer.keys, keys, rtol = 0, atol = 0)


def test_ring_scope_lets_zoo_decide_its_static_classes(monkeypatch):
    fused = pytest.importorskip("unsloth_zoo.gpt_oss_decode_fused")
    if not hasattr(fused, "_static_classes"):
        pytest.skip("unsloth_zoo without the fused static cache writer")
    classes = (cache_utils.Cache, cache_utils.StaticLayer, cache_utils.StaticSlidingWindowLayer)
    verified = {c.__name__: (fused._source_digest(c.update),) for c in classes}
    monkeypatch.setattr(fused, "_VERIFIED_UPDATE", verified)
    monkeypatch.setattr(fused, "_STATIC_CLASSES", None)
    monkeypatch.setattr(GG, "_RING_USERS", [0])
    GG._ring_scope(True)
    try:
        # A cold start inside a graphed generate(): the fused writer still covers full-attention StaticLayers.
        assert fused._static_classes() == classes
    finally:
        GG._ring_scope(False)
