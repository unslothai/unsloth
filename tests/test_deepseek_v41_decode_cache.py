# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Generation with the native DeepSeek-V4.1's cache must equal recomputing the whole prefix for every token."""

import collections
import contextlib
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "_shared"))
from test_deepseek_v41_native import _tiny_model  # noqa: E402

from unsloth.models.deepseek_v41.decode_cache import DeepseekV41Cache  # noqa: E402


def _batch(lengths, seed = 5):
    generator, width = torch.Generator().manual_seed(seed), max(lengths)
    ids = torch.zeros(len(lengths), width, dtype = torch.long)
    mask = torch.zeros_like(ids)
    for row, n in enumerate(lengths):
        ids[row, width - n :] = torch.randint(3, 500, (n,), generator = generator)
        mask[row, width - n :] = 1
    return ids, mask


def _model(**over):
    model = _tiny_model(**over).eval()
    model.generation_config.eos_token_id = None
    model.generation_config.pad_token_id = 0
    return model


# The window is 8, the compress ratios are 2 and 1, the indexer keeps 3: lengths on both sides of each boundary.
@pytest.mark.parametrize("lengths", [(1,), (2,), (3, 7), (1, 2, 9, 17), (16, 16), (5, 31, 12)])
def test_every_cached_token_gives_the_logits_of_the_whole_prefix(lengths):
    model = _model(index_n_heads = 16)
    ids, mask = _batch(lengths)
    generator, cache = torch.Generator().manual_seed(1), None
    with torch.no_grad():
        for _ in range(20):
            out = model(
                input_ids = ids if cache is None else ids[:, -1:],
                attention_mask = mask,
                past_key_values = cache,
                use_cache = True,
                logits_to_keep = 1,
            )
            cache = out.past_key_values
            assert isinstance(cache, DeepseekV41Cache) and cache.get_seq_length() == ids.shape[1]
            full = model(input_ids = ids, attention_mask = mask, use_cache = False, logits_to_keep = 1)
            assert full.past_key_values is None
            assert (out.logits - full.logits).abs().max() <= 1e-5 * full.logits.abs().max()
            new = torch.randint(3, 500, (len(lengths), 1), generator = generator)
            ids, mask = torch.cat([ids, new], 1), torch.cat([mask, torch.ones_like(new)], 1)


@pytest.mark.parametrize(
    "kwargs", [{}, {"num_beams": 3}, {"num_return_sequences": 2, "do_sample": True}]
)
def test_generate_reads_one_token_per_step_and_gives_the_same_text(monkeypatch, kwargs):
    model = _model()
    ids, mask = _batch((4, 11))
    seen = []
    model.model.layers[0].register_forward_pre_hook(lambda m, args: seen.append(args[0].shape[1]))
    texts = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("UNSLOTH_DSV41_KV_CACHE", flag)
        seen.clear()
        torch.manual_seed(0)
        texts[flag] = model.generate(
            input_ids = ids, attention_mask = mask, max_new_tokens = 14, min_new_tokens = 14, **kwargs
        )
        assert seen == ([11] + [1] * 13 if flag == "1" else list(range(11, 25)))
    assert torch.equal(texts["0"], texts["1"])


def test_generate_with_weights_accelerate_keeps_in_ram():
    from accelerate.hooks import attach_align_device_hook

    ids, mask = _batch((4, 11))
    kwargs = dict(input_ids = ids, attention_mask = mask, max_new_tokens = 6, min_new_tokens = 6)
    model = _model()
    expected = model.generate(**kwargs)
    # What device_map = "auto" does to the modules that do not fit on the card.
    weights = {name: value.clone() for name, value in model.state_dict().items()}
    attach_align_device_hook(
        model,
        execution_device = "cpu",
        offload = True,
        weights_map = weights,
        offload_buffers = False,
        skip_keys = model._skip_keys_device_placement,
    )
    assert model.model.layers[0].self_attn.sinks.device.type == "meta"
    seen = []
    model.model.layers[0].register_forward_pre_hook(lambda m, args: seen.append(args[0].shape[1]))
    assert torch.equal(model.generate(**kwargs), expected)
    assert seen == [11] + [1] * 5


def test_the_cache_is_continued_under_both_argument_names():
    """transformers 5.24 renamed past_key_values to cache; an ignored cache reads one token as the whole text."""
    model = _model()
    ids, mask = _batch((9, 9))
    with torch.no_grad():
        want = model(input_ids = ids, use_cache = False).logits[:, -1:]
        for name in ("past_key_values", "cache"):
            cache = model(input_ids = ids[:, :-1], use_cache = True).past_key_values
            got = model(input_ids = ids[:, -1:], use_cache = True, **{name: cache}).logits
            assert (got - want).abs().max() <= 1e-5 * want.abs().max(), name
            inputs = model.prepare_inputs_for_generation(ids, attention_mask = mask, **{name: cache})
            assert (
                inputs["input_ids"].shape[1] == ids.shape[1]
            )  # that cache already holds this token
            cache = model(input_ids = ids[:, :-1], use_cache = True).past_key_values
            inputs = model.prepare_inputs_for_generation(ids, attention_mask = mask, **{name: cache})
            assert inputs["input_ids"].shape[1] == 1 and inputs["past_key_values"] is cache, name


def test_training_and_labels_never_build_a_cache():
    model = _model()
    ids, mask = _batch((6, 6))
    with torch.no_grad():
        assert model(input_ids = ids, labels = ids, use_cache = True).past_key_values is None
        right_padded = model(
            input_ids = ids,
            attention_mask = mask.flip(0).index_fill(1, torch.tensor([5]), 0),
            use_cache = True,
        )
        assert right_padded.past_key_values is None
    assert model(input_ids = ids, use_cache = True).past_key_values is None  # gradients on
    model.train()
    with torch.no_grad():
        assert model(input_ids = ids, use_cache = True).past_key_values is None


def test_packed_rows_stay_apart_with_use_cache():
    model = _model()
    ids, _ = _batch((12,))
    packed = torch.cat([torch.arange(5), torch.arange(7)]).unsqueeze(0)
    with torch.no_grad():
        want = model(input_ids = ids, position_ids = packed, use_cache = False).logits
        out = model(input_ids = ids, position_ids = packed, use_cache = True)
        assert out.past_key_values is None and torch.equal(out.logits, want)
        plain = model(input_ids = ids, position_ids = torch.arange(12).unsqueeze(0), use_cache = True)
        assert isinstance(plain.past_key_values, DeepseekV41Cache)


def test_a_cache_that_does_not_fit_the_call_is_refused():
    model = _model()
    ids, _ = _batch((6,))
    with torch.no_grad():
        cache = model(input_ids = ids, use_cache = True).past_key_values
        with pytest.raises(ValueError, match = "use_cache = False"):
            model(input_ids = ids[:, :2], past_key_values = cache, use_cache = True)
    with pytest.raises(NotImplementedError, match = "assisted"):
        cache.crop(3)


@pytest.mark.skipif(not hasattr(torch.compiler, "set_stance"), reason = "torch >= 2.6")
@pytest.mark.parametrize("flag, new_graphs", [("0", False), ("1", True)])
def test_new_tokens_build_no_graph_of_their_own(monkeypatch, flag, new_graphs):
    from torch._dynamo.utils import counters

    monkeypatch.setenv("UNSLOTH_DSV41_COMPILE_NEW_TOKENS", flag)
    torch._dynamo.reset()  # no graph of an earlier test
    counters.clear()
    model = _model()
    norm = model.model.layers[0].post_attention_layernorm
    norm.forward = torch.compile(norm.forward, dynamic = True, backend = "eager")
    ids, mask = _batch((9, 9))
    with torch.no_grad():
        cache = model(input_ids = ids[:, :-1], use_cache = True).past_key_values
        before = counters["stats"]["unique_graphs"]
        assert before > 0
        model(input_ids = ids[:, -1:], past_key_values = cache, use_cache = True)
    assert (counters["stats"]["unique_graphs"] > before) is new_graphs
    # The stance is back: other lengths still compile.
    before = counters["stats"]["unique_graphs"]
    torch.compile(lambda x: x * 2, backend = "eager")(torch.ones(3))
    assert counters["stats"]["unique_graphs"] > before


def _generate_and_count(model, rows = 2):
    """Newly compiled graphs of one generate call."""
    from torch._dynamo.utils import counters

    ids, mask = _batch((9,) * rows)
    before = counters["stats"]["unique_graphs"]
    with torch.no_grad():
        model.generate(input_ids = ids, attention_mask = mask, max_new_tokens = 2, do_sample = False)
    return counters["stats"]["unique_graphs"] - before


@pytest.fixture
def one_compiled_norm(monkeypatch):
    from torch._dynamo.utils import counters

    monkeypatch.delenv("UNSLOTH_DSV41_COMPILE_PROMPT", raising = False)
    torch._dynamo.reset()
    counters.clear()
    model = _model()
    norm = model.model.layers[0].post_attention_layernorm
    norm.forward = torch.compile(norm.forward, dynamic = True, backend = "eager")
    return model


def test_prompts_of_generate_compile_once_that_pays(one_compiled_norm, monkeypatch):
    from torch._dynamo.utils import counters

    from unsloth.models.deepseek_v41 import decode_cache

    model = one_compiled_norm
    monkeypatch.setattr(decode_cache, "_COMPILE_PROMPTS_AFTER", 2 * 9 * len(model.model.layers) * 2)
    assert [_generate_and_count(model, rows = 1) for _ in range(5)] == [
        0
    ] * 5  # a chat never stops for it
    assert [_generate_and_count(model) > 0 for _ in range(3)] == [False, False, True]
    monkeypatch.setenv("UNSLOTH_DSV41_COMPILE_PROMPT", "0")
    torch._dynamo.reset()
    assert _generate_and_count(model) == 0
    monkeypatch.setenv("UNSLOTH_DSV41_COMPILE_NEW_TOKENS", "1")
    ids, mask = _batch((9, 9))
    before = counters["stats"]["unique_graphs"]
    with torch.no_grad():  # the prompt alone: new tokens may compile here
        model.generate(input_ids = ids, attention_mask = mask, max_new_tokens = 1, do_sample = False)
    assert counters["stats"]["unique_graphs"] == before
    monkeypatch.delenv("UNSLOTH_DSV41_COMPILE_NEW_TOKENS")
    ids, mask = _batch((9, 9))
    before = counters["stats"]["unique_graphs"]
    with torch.no_grad():
        model(input_ids = ids, attention_mask = mask)  # evaluation compiles
    assert counters["stats"]["unique_graphs"] > before


def test_every_prompt_compiles_when_asked(one_compiled_norm, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DSV41_COMPILE_PROMPT", "1")
    assert _generate_and_count(one_compiled_norm, rows = 1) > 0


@pytest.mark.parametrize("flag, lengths", [("auto", (9, 6)), ("auto", (9,)), ("0", (9, 6))])
def test_a_prompt_that_does_not_fit_runs_compiled(monkeypatch, flag, lengths):
    from torch._dynamo import eval_frame

    monkeypatch.setenv("UNSLOTH_DSV41_COMPILE_PROMPT", flag)
    model = _model()
    ids, mask = _batch(lengths)
    ask = dict(
        input_ids = ids, attention_mask = mask, max_new_tokens = 5, min_new_tokens = 5, do_sample = False
    )
    with torch.no_grad():
        want = model.generate(**ask)
        last = model.model.layers[-1]
        forward, seen = last.forward, []

        def full_card(*args, **kwargs):
            prompt = args[0].shape[1] > 1
            seen.append(prompt)
            if prompt and eval_frame._stance.stance == "force_eager":
                raise torch.OutOfMemoryError("no room")
            return forward(*args, **kwargs)

        monkeypatch.setattr(last, "forward", full_card)
        if flag == "0":
            with pytest.raises(torch.OutOfMemoryError):
                model.generate(**ask)
            return
        assert torch.equal(model.generate(**ask), want)
        assert seen[:2] == [True, True]  # uncompiled, then compiled
        seen.clear()
        assert torch.equal(model.generate(**ask), want)
        assert seen.count(True) == 1  # the next batch does not try uncompiled again


def test_overlapping_steps_restore_the_compile_stance():
    from torch._dynamo import eval_frame

    from unsloth.models.deepseek_v41.decode_cache import one_token_step

    if not hasattr(torch.compiler, "set_stance"):
        pytest.skip("torch >= 2.6")
    first, second = one_token_step(), one_token_step()
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    assert eval_frame._stance.stance == "force_eager"
    second.__exit__(None, None, None)
    assert eval_frame._stance.stance == "default"


class _HostRecorder:
    """CUDA graphs on the CPU: the step's tensor operations are traced once and run again without Python, so a length
    or a branch read on the host stays what it was when recorded, as on a card."""

    def __init__(self):
        self.graphs, self.recorded_on = [], []
        self.error = 0.0  # added to what a replay returns
        self.card = 0

    def current_device(self):
        return self.card

    @contextlib.contextmanager
    def device(self, card):
        before, self.card = self.card, card
        try:
            yield
        finally:
            self.card = before

    def current_stream(self):
        return self

    new_stream = pool = current_stream

    def wait_stream(self, other):
        pass

    def synchronize(self):
        pass

    def stream(self, stream):
        return contextlib.nullcontext()

    def record(self, pool, call, cache):
        from torch.fx.experimental.proxy_tensor import make_fx

        self.recorded_on.append(self.card)
        states = [*cache.window_kv.values(), *cache.pending.values(), cache.lengths]
        states += [r.data for store in (cache.compressed, cache.index_keys) for r in store.values()]
        saved = [t.clone() for t in states]
        traced = make_fx(lambda: call())()
        for live, copy in zip(states, saved):  # a recording runs nothing
            live.copy_(copy)

        class Graph:
            replays = 0

            def replay(graph):
                graph.replays += 1
                graph.output.copy_(traced() + self.error)

        graph = Graph()
        graph.output = traced()
        for live, copy in zip(states, saved):
            live.copy_(copy)
        self.graphs.append(graph)
        return graph, graph.output


def _experts_without_host_reads(monkeypatch):
    """The usual CPU loop over the experts (transformers 4) splits the rows by counts it reads on the host. No recording
    can take that, on a card such a step is refused; the kernels a card uses read nothing."""
    from unsloth.models.deepseek_v41 import modeling

    def forward(self, x, picks, weights):
        out = torch.einsum("nh,eoh->neo", x, self.gate_up_proj.to(x.dtype))
        out = torch.einsum("nei,eoi->neo", self._apply_gate(out), self.down_proj.to(x.dtype))
        out = out.gather(1, picks.unsqueeze(-1).expand(-1, -1, out.shape[-1]))
        return (out * weights.unsqueeze(-1)).sum(1).to(x.dtype)

    monkeypatch.setattr(modeling.DeepseekV41Experts, "forward", forward)


def _recording(monkeypatch):
    from unsloth.models import _generic_decode_graphs as generic
    from unsloth.models.deepseek_v41 import recorded_token

    backend = _HostRecorder()
    monkeypatch.setattr(generic, "_BACKEND", backend)
    monkeypatch.setattr(recorded_token, "_on_a_card", lambda x: True)
    monkeypatch.setattr(recorded_token, "_room", lambda device: True)
    stats = {"recorded": 0, "replayed": 0, "refused": collections.Counter()}
    monkeypatch.setattr(recorded_token, "STATS", stats)
    return backend, stats


@pytest.mark.parametrize("lengths", [(5,), (4, 11), (1, 2, 9, 17)])
def test_a_recorded_token_gives_the_same_text(monkeypatch, lengths):
    """Groups of the ratio 2 layers complete on different tokens per row, the ring of 8 wraps, rows keep growing."""
    _experts_without_host_reads(monkeypatch)
    model = _model(index_n_heads = 16)
    ids, mask = _batch(lengths)
    kwargs = dict(input_ids = ids, attention_mask = mask, max_new_tokens = 30, min_new_tokens = 30)
    monkeypatch.setenv("UNSLOTH_DSV41_RECORD_TOKENS", "0")
    expected = model.generate(**kwargs)
    monkeypatch.delenv("UNSLOTH_DSV41_RECORD_TOKENS")
    backend, stats = _recording(monkeypatch)
    assert torch.equal(model.generate(**kwargs), expected)
    # 29 cached tokens: one recorded, the others replayed.
    assert (stats["recorded"], stats["replayed"], dict(stats["refused"])) == (1, 28, {})


def test_a_model_on_another_card_is_recorded_on_that_card(monkeypatch):
    from unsloth.models.deepseek_v41 import recorded_token

    _experts_without_host_reads(monkeypatch)
    model = _model()
    ids, mask = _batch((4, 11))
    backend, stats = _recording(monkeypatch)
    monkeypatch.setattr(recorded_token, "_card", lambda x: 1)
    model.generate(input_ids = ids, attention_mask = mask, max_new_tokens = 12, min_new_tokens = 12)
    assert backend.recorded_on == [1] and backend.card == 0
    assert (stats["recorded"], stats["replayed"], dict(stats["refused"])) == (1, 10, {})


def test_expert_parallel_is_not_recorded(monkeypatch):
    model = _model()
    ids, mask = _batch((4, 11))
    backend, stats = _recording(monkeypatch)
    next(model.model.layers[-1].parameters())._unsloth_ep = object()
    model.generate(input_ids = ids, attention_mask = mask, max_new_tokens = 12, min_new_tokens = 12)
    assert backend.recorded_on == [] and dict(stats["refused"]) == {"expert parallel": 1}


def test_a_recording_never_outlives_its_generate_call(monkeypatch):
    """Weight addresses and LoRA scales are fixed in a recording. A caller who continues the cache may have changed
    them: a later generate call records again, and the caller's own loop runs the usual step."""
    _experts_without_host_reads(monkeypatch)
    model = _model()
    ids, mask = _batch((9, 9))
    backend, stats = _recording(monkeypatch)

    def generate(ids, **more):
        out = model.generate(
            input_ids = ids,
            attention_mask = torch.ones_like(ids),
            max_new_tokens = 12,
            min_new_tokens = 12,
            return_dict_in_generate = True,
            **more,
        )
        return out.sequences, getattr(out, "cache", None) or out.past_key_values

    text, cache = generate(ids)
    assert (stats["recorded"], stats["replayed"]) == (1, 10)
    text, cache = generate(text, past_key_values = cache)
    assert (stats["recorded"], stats["replayed"]) == (2, 21) and cache.columns == text.shape[1] - 1
    with torch.no_grad():
        model(input_ids = text[:, -1:], use_cache = True, past_key_values = cache)
    assert (stats["recorded"], stats["replayed"]) == (2, 21)
    assert dict(stats["refused"]) == {"not in generate": 1}


def test_a_long_answer_records_again_when_its_rows_are_full(monkeypatch):
    from unsloth.models.deepseek_v41 import decode_cache

    _experts_without_host_reads(monkeypatch)
    model = _model()
    ids, mask = _batch((4, 11))
    kwargs = dict(input_ids = ids, attention_mask = mask, max_new_tokens = 40, min_new_tokens = 40)
    monkeypatch.setenv("UNSLOTH_DSV41_RECORD_TOKENS", "0")
    expected = model.generate(**kwargs)
    monkeypatch.delenv("UNSLOTH_DSV41_RECORD_TOKENS")
    monkeypatch.setattr(decode_cache, "_COLUMNS_AT_ONCE", 16)
    backend, stats = _recording(monkeypatch)
    assert torch.equal(model.generate(**kwargs), expected)
    # 39 cached tokens from column 11 on: rows for 16 more columns three times.
    assert (stats["recorded"], stats["replayed"], dict(stats["refused"])) == (3, 36, {})


def test_a_callers_own_loop_moves_the_rows_once():
    model = _model()
    ids, mask = _batch((9, 9))
    with torch.no_grad():
        cache = model(input_ids = ids, use_cache = True).past_key_values
        places = set()
        for _ in range(12):
            model(input_ids = ids[:, :1], use_cache = True, past_key_values = cache)
            places.add(tuple(rows.data.data_ptr() for rows in cache.compressed.values()))
    assert len(places) == 1


def test_a_step_that_reads_the_host_is_refused_and_the_text_is_right(monkeypatch):
    from unsloth.models.deepseek_v41 import modeling

    usual = modeling.hc_pre
    model = _model()
    ids, mask = _batch((4, 11))
    kwargs = dict(input_ids = ids, attention_mask = mask, max_new_tokens = 12, min_new_tokens = 12)
    monkeypatch.setenv("UNSLOTH_DSV41_RECORD_TOKENS", "0")
    # A factor read back from the tensors: a recording would keep the value of the token it was made on.
    monkeypatch.setattr(
        modeling, "hc_pre", lambda x, mix: usual(x, mix) * (1 + float(x.mean()) % 0.1)
    )
    expected = model.generate(**kwargs)
    monkeypatch.delenv("UNSLOTH_DSV41_RECORD_TOKENS")
    backend, stats = _recording(monkeypatch)
    assert torch.equal(model.generate(**kwargs), expected)
    assert (stats["recorded"], stats["replayed"]) == (0, 0) and sum(stats["refused"].values()) == 1


def test_a_replay_that_differs_from_the_usual_step_is_dropped(monkeypatch):
    model = _model()
    ids, mask = _batch((4, 11))
    kwargs = dict(input_ids = ids, attention_mask = mask, max_new_tokens = 12, min_new_tokens = 12)
    _experts_without_host_reads(monkeypatch)
    monkeypatch.setenv("UNSLOTH_DSV41_RECORD_TOKENS", "0")
    expected = model.generate(**kwargs)
    monkeypatch.delenv("UNSLOTH_DSV41_RECORD_TOKENS")
    backend, stats = _recording(monkeypatch)
    backend.error = 1e-3
    assert torch.equal(model.generate(**kwargs), expected)
    assert (stats["recorded"], stats["replayed"]) == (1, 0)
    assert dict(stats["refused"]) == {"the replay differs from the usual step": 1}


def test_a_recording_that_runs_out_of_memory_leaves_the_usual_step(monkeypatch):
    model = _model()
    ids, mask = _batch((4, 11))
    kwargs = dict(input_ids = ids, attention_mask = mask, max_new_tokens = 12, min_new_tokens = 12)
    monkeypatch.setenv("UNSLOTH_DSV41_RECORD_TOKENS", "0")
    expected = model.generate(**kwargs)
    monkeypatch.delenv("UNSLOTH_DSV41_RECORD_TOKENS")
    backend, stats = _recording(monkeypatch)

    def full(pool, call, cache):
        raise torch.OutOfMemoryError("CUDA out of memory.")

    backend.record = full
    assert torch.equal(model.generate(**kwargs), expected)
    assert (stats["recorded"], stats["replayed"]) == (0, 0)
    assert list(stats["refused"].values()) == [1] and "out of memory" in str(stats["refused"])
