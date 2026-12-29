# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import contextlib
import functools
import inspect
import os
import sys
import types

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)

from real_accelerator import has_real_cuda
import unsloth.models._decode_graphs as G
import unsloth.models._generic_decode_graphs as GG
from unsloth.models import vision

from torch._dynamo.utils import counters
from transformers import AutoModelForCausalLM, DynamicCache, StaticCache
from transformers import cache_utils

LLAMA = "hf-internal-testing/tiny-random-LlamaForCausalLM"
GEMMA3 = "hf-internal-testing/tiny-random-Gemma3ForCausalLM"
QWEN3_VL = "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration"
NO_ROLL = "no static sliding layer with the host-built roll index in this transformers"
rolls = pytest.mark.skipif(
    bool(GG._SLOT_RING_LAYERS), reason = "this transformers' static sliding window is a ring buffer"
)


def test_imports_this_tree():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(GG.__file__).startswith(here)


class _FakeStream:
    class device:
        index = None

    wait_stream = lambda self, other: None
    synchronize = lambda self: None


def _copy_into(dst, src):
    xs, ys = GG._tensors(dst, []), GG._tensors(src, [])
    assert len(xs) == len(ys)
    for x, y in zip(xs, ys):
        x.copy_(y)


class _FakeGraph:
    """perturb: True drifts every replay; an int n drifts from the n-th replay."""

    def __init__(self, fn, outputs, cache, perturb):
        self.fn, self.outputs, self.cache, self.perturb = fn, outputs, cache, perturb
        self.replays = 0

    def replay(self):
        self.replays += 1
        host = GG._snapshot(self.cache)[0]
        new = self.fn()
        GG._restore((host, []))
        _copy_into(self.outputs, new)
        if self.perturb is True or (type(self.perturb) is int and self.replays >= self.perturb):
            GG._tensors(self.outputs, [])[0][..., 0].add_(1)


class _Host(GG._Cuda):
    device_type = "cpu"
    perturb = False
    fail = False
    graphs = []
    # As in a real capture, host-to-device copies are refused while recording.
    recording = False
    current_device = staticmethod(lambda: None)
    device = staticmethod(lambda index: contextlib.nullcontext())
    pool = staticmethod(lambda: object())
    new_stream = staticmethod(lambda: _FakeStream())
    stream = staticmethod(lambda stream: contextlib.nullcontext())
    current_stream = staticmethod(lambda: _FakeStream())

    @classmethod
    def capturing(cls):
        return cls.recording

    @classmethod
    def record(cls, pool, fn, cache):
        if cls.fail:
            error = cls.fail if isinstance(cls.fail, BaseException) else None
            raise error or RuntimeError("operation not permitted when stream is capturing")
        # A real capture launches nothing, so restore length counters and written cache rows.
        snapshot = GG._snapshot(cache)
        rows = [
            (t, t.clone())
            for layer in cache.layers
            for t in (getattr(layer, "keys", None), getattr(layer, "values", None))
            if isinstance(t, torch.Tensor)
        ]
        real_tensor = torch.tensor

        def tensor(*args, **kwargs):
            if kwargs.get("device") is not None:
                raise RuntimeError(
                    "Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned."
                )
            return real_tensor(*args, **kwargs)

        cls.recording = True
        torch.tensor = tensor
        try:
            outputs = fn()
        finally:
            torch.tensor = real_tensor
            cls.recording = False
        GG._restore(snapshot)
        for live, saved in rows:
            live.copy_(saved)
        graph = _FakeGraph(fn, outputs, cache, cls.perturb)
        cls.graphs.append(graph)
        return graph, outputs


@pytest.fixture
def host(monkeypatch):
    backend = type("Host", (_Host,), {"graphs": []})
    monkeypatch.setattr(GG, "_BACKEND", backend)
    return backend


@pytest.fixture(scope = "module")
def llama():
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(LLAMA, dtype = torch.float32).eval()


@pytest.fixture(scope = "module")
def gemma3():
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(
        GEMMA3, dtype = torch.float32, sliding_window = 8
    ).eval()


def _fresh(model):
    model.__dict__.pop(GG._ATTR, None)


def _ids(
    model,
    bsz = 1,
    length = 6,
    pad = 0,
):
    g = torch.Generator().manual_seed(1)
    vocab = model.config.get_text_config().vocab_size
    # Stay below the multimodal special tokens at the top of the vocabulary.
    ids = torch.randint(3, min(vocab, 1000), (bsz, length), generator = g)
    mask = torch.ones_like(ids)
    if pad:
        ids[0, :pad] = 0
        mask[0, :pad] = 0
    return ids, mask


def _generate(
    model,
    ids,
    mask,
    graphs,
    new = 10,
):
    scope = vision._GraphDecodeSteps(model) if graphs else contextlib.nullcontext()
    with torch.inference_mode(), scope:
        return model.generate(
            input_ids = ids,
            attention_mask = mask,
            max_new_tokens = new,
            min_new_tokens = new,
            do_sample = False,
            cache_implementation = "static",
            pad_token_id = 0,
            # transformers 4.57 compiles static-cache generation on CUDA, which the graph path avoids.
            disable_compile = True,
        )


def _both(
    model,
    ids,
    mask,
    new = 10,
):
    _fresh(model)
    eager = _generate(model, ids, mask, False, new)
    assert torch.equal(eager, _generate(model, ids, mask, True, new))
    return GG.stats(model)


def _scope(model, forward, eager):
    scope = vision._GraphDecodeSteps.__new__(vision._GraphDecodeSteps)
    scope.model, scope.forward = model, forward
    scope.eager_decodes = scope.eager_regions = eager
    return scope


def _sliding_layer(cls):
    try:
        return cls(max_cache_len = 32, sliding_window = 4)
    except TypeError:
        return cls(sliding_window = 4)


@pytest.mark.parametrize("bsz,pad,length", [(1, 0, 6), (3, 2, 6), (1, 0, 1)])
def test_greedy_tokens_match_eager_llama(host, llama, bsz, pad, length):
    s = _both(llama, *_ids(llama, bsz, length, pad))
    # Prefill is eager, step 2 warms up and captures, step 3 validates, then replays.
    assert GG._state(llama).step == 9
    assert s["captures"] == 1 and s["validations"] == 1 and s["replays"] == 8, s
    assert s["refusals"] == {}, s
    assert s["graphs"] == 0
    assert "forward" not in llama.__dict__


def test_batches_over_the_knob_decode_eagerly(host, llama, monkeypatch):
    monkeypatch.setattr(GG, "MAX_BSZ", 2)
    ids, mask = _ids(llama, 3, pad = 1)
    s = _both(llama, ids, mask)
    assert s["captures"] == 0 and s["refusals"] == {"batch over max": 9}, s
    monkeypatch.setattr(GG, "MAX_BSZ", 3)
    _generate(llama, ids, mask, True)
    assert GG.stats(llama)["replays"] == 8


@pytest.mark.skipif(
    "UNSLOTH_DECODE_GENERIC_GRAPH_MAX_BSZ" in os.environ, reason = "cap overridden by the environment"
)
def test_rl_rollout_batches_take_the_graph_by_default(host, llama):
    assert GG.MAX_BSZ == 64
    for bsz in (32, 64):
        ids, mask = _ids(llama, bsz, pad = 2)
        s = _both(llama, ids, mask)
        assert s["captures"] == 1 and s["replays"] == 8 and s["refusals"] == {}, s
    ids, mask = _ids(llama, 65, pad = 2)
    s = _both(llama, ids, mask)
    assert s["captures"] == 0 and s["refusals"] == {"batch over max": 9}, s


def _rollout(model, ids, mask, graphs, eos, sample):
    scope = vision._GraphDecodeSteps(model) if graphs else contextlib.nullcontext()
    torch.manual_seed(7)
    with torch.inference_mode(), scope:
        return model.generate(
            input_ids = ids,
            attention_mask = mask,
            max_new_tokens = 10,
            do_sample = sample,
            temperature = 1.5,
            top_k = 0,
            repetition_penalty = 1.3,
            cache_implementation = "static",
            pad_token_id = 0,
            eos_token_id = eos,
            disable_compile = True,
        )


@pytest.mark.parametrize("sample", [False, True])
def test_rollout_batch_with_per_row_eos_and_processors_matches_eager(host, llama, sample):
    ids, mask = _ids(llama, 32, pad = 2)
    _fresh(llama)
    probe = _rollout(llama, ids, mask, False, None, sample)[:, ids.shape[1] :]
    eos = int(probe[0, 3])
    stops = (probe == eos).float().argmax(1)
    assert (probe == eos).any(1).sum() < 32
    _fresh(llama)
    eager = _rollout(llama, ids, mask, False, eos, sample)
    graphed = _rollout(llama, ids, mask, True, eos, sample)
    assert torch.equal(eager, graphed)
    s = GG.stats(llama)
    assert s["captures"] == 1 and s["refusals"] == {} and s["replays"] >= 1, s
    assert len(set(stops.tolist())) > 1


def test_counts_captures_refusals_and_recompiles_separately(host, llama):
    def compiles():
        return counters["stats"]["unique_graphs"], sum(counters["recompiles"].values())

    layer = torch.nn.Linear(4, 4)
    compiled = torch.compile(lambda x: layer(x).relu(), backend = "eager")
    compiled(torch.ones(2, 4))
    ids, mask = _ids(llama, 2, pad = 1)
    # Warm the compiled mask builder first, so the count ignores test order.
    _generate(llama, ids, mask, False)
    before = compiles()
    _fresh(llama)
    _generate(llama, ids, mask, True)
    compiled(torch.ones(2, 4))
    assert compiles() == before
    s = GG.stats(llama)
    assert s["captures"] == 1 and s["max_captures_per_key"] == 1 and s["refusals"] == {}, s
    _generate(llama, ids, mask, True)
    s = GG.stats(llama)
    assert s["captures"] == 2 and s["max_captures_per_key"] == 1 and s["validations"] == 1, s
    assert sum(g.replays for g in host.graphs) == 2 * 8


@pytest.mark.parametrize("bsz, many", [(1, False), (4, False), (4, True)])
def test_expert_cache_replays_every_step_plain_graphs_replay(host, llama, monkeypatch, bsz, many):
    ids, mask = _ids(llama, bsz)
    _both(llama, ids, mask)
    plain = GG.stats(llama)

    caches, cuts = [], []
    capture = GG._capture

    def seen(state, key, forward, kwargs, leaves, cache):
        caches.append(GG._self_attention_cache(cache))
        return capture(state, key, forward, kwargs, leaves, cache)

    def between_fills(pool, fn, experts):
        cuts.append(experts)
        return host.record(pool, fn, caches[-1])

    monkeypatch.setattr(GG, "_capture", seen)
    monkeypatch.setattr(GG, "_record_between_fills", between_fills)
    experts = types.SimpleNamespace(cut = None, serial = 1, many = lambda tokens: many)
    swap = types.SimpleNamespace(blocks = [0], _experts = experts)
    monkeypatch.setitem(llama.__dict__, "_unsloth_block_swap", swap)
    s = _both(llama, ids, mask)
    _fresh(llama)
    if many:
        assert (
            not cuts
            and s["replays"] == 0
            and list(s["refusals"]) == ["offload_layers streams whole expert stacks in this step"]
        )
        return
    assert cuts == [experts] and s["captures"] == 1 and s["refusals"] == {}, s
    assert s["replays"] == plain["replays"] == 8, (s, plain)


def test_graph_path_runs_the_compiled_variant_eager_runs(host, llama):
    """Compiled regions guard on inference-ness and strides, so graphs reuse the eager variant."""
    seen, calls = [], []

    @torch.compile(backend = "eager", dynamic = False)
    def region(mask, position):
        flip = 0.0 if mask.is_inference() else 1000.0
        return mask.float().mean() * 0 + position.float().mean() * 0 + flip

    def pre_hook(module, args, kwargs):
        seen.append(kwargs.get("attention_mask"))
        # transformers 5.x passes no cache_position.
        position = kwargs.get("cache_position")
        seen.append(position if position is not None else kwargs.get("position_ids"))

    def head_hook(module, args, out):
        mask, position = seen[-2], seen[-1]
        if mask is None or position is None:
            return out
        if isinstance(mask, dict):
            mask = next(iter(mask.values()))
        calls.append(1)
        return out + region(mask, position)

    handles = [
        llama.model.register_forward_pre_hook(pre_hook, with_kwargs = True),
        llama.lm_head.register_forward_hook(head_hook),
    ]
    try:
        _fresh(llama)
        ids, mask = _ids(llama, 3, pad = 2)
        eager = _generate(llama, ids, mask, False)
        assert calls, "the compiled region never ran: the check would be vacuous"
        before = counters["stats"]["unique_graphs"]
        graphed = _generate(llama, ids, mask, True)
        assert counters["stats"]["unique_graphs"] == before
        assert torch.equal(eager, graphed)
        s = GG.stats(llama)
        assert s["replays"] == 8 and not s["refusals"], s
    finally:
        for h in handles:
            h.remove()


@pytest.mark.parametrize("make", ["dense", "sliced", "broadcast", "sliced_broadcast"])
def test_static_buffers_keep_eager_strides(host, make):
    base = torch.arange(64, dtype = torch.float32).view(2, 32)
    leaf = {
        "dense": base,
        "sliced": base[:, ::2],
        "broadcast": base[:1].expand(4, 32),
        "sliced_broadcast": base[:1, ::2].expand(3, 16),
    }[make]
    compact = GG._compact(leaf)
    if "broadcast" in make:
        assert compact.shape[0] == 1
    buffer = GG._buffer_like(compact)
    buffer.copy_(compact)
    replayed = buffer.expand(leaf.shape)
    assert replayed.stride() == leaf.stride() and torch.equal(replayed, leaf)
    with torch.inference_mode():
        x = torch.arange(6.0).view(2, 3)
    assert GG._buffer_like(x).is_inference() and not GG._buffer_like(base).is_inference()
    t = torch.zeros(4, 6).t()
    assert GG._buffer_like(t).stride() == t.stride()
    spec = GG._spec(t, [], None)
    assert t.stride() in spec and False in spec


@rolls
@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("past", [False, True])
def test_sliding_window_roll_is_captured_without_host_copies(host, gemma3, monkeypatch, past, ring):
    # Capture refuses torch.tensor(device=...) copies, so an outside index is used.
    monkeypatch.setenv("UNSLOTH_DECODE_SLIDING_RING", "1" if ring else "0")
    taken = []
    snapshot = GG._snapshot

    def recorder(cache, *args, **kwargs):
        out = snapshot(cache, *args, **kwargs)
        if sys._getframe(1).f_code.co_name == "_capture":
            taken.append(max((e[1].numel() for e in out[1]), default = 0))
        return out

    monkeypatch.setattr(GG, "_snapshot", recorder)
    assert "sliding_attention" in gemma3.config.layer_types
    new = gemma3.config.sliding_window + (12 if past else -3)
    keys = 1 + past * (1 + ring)
    s = _both(gemma3, *_ids(gemma3, 2, length = 3, pad = 1), new)
    assert not s["refusals"], s
    assert s["captures"] == keys and s["validations"] == keys, s
    assert s["replays"] == new - 1 - keys, s
    assert len(taken) == keys and max(taken) <= 1, taken
    for cls, _ in GG._rolling_update_classes():
        assert not getattr(cls.__dict__["update"], "_unsloth_graphable_roll", False)


def test_beam_search_reordering_the_cache_stays_eager(host, llama):
    _fresh(llama)
    ids, mask = _ids(llama)
    kw = dict(max_new_tokens = 8, min_new_tokens = 8, num_beams = 2, do_sample = False)
    kw.update(cache_implementation = "static", pad_token_id = 0, attention_mask = mask)
    with torch.inference_mode():
        eager = llama.generate(ids, **kw)
        with vision._GraphDecodeSteps(llama):
            graphed = llama.generate(ids, **kw)
    assert torch.equal(eager, graphed)
    s = GG.stats(llama)
    moved = s["refusals"].get("cache moved", 0)
    assert (moved == 0 and s["replays"] > 0) or s["replays"] + moved + s["captures"] + s[
        "validations"
    ] == 7, s


def test_qwen3_vl_text_decode_positions_match_the_model(host, monkeypatch):
    import transformers
    from transformers import AutoModelForImageTextToText

    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_pretrained(QWEN3_VL, dtype = torch.float32).eval()
    seen = []
    real = GG._mrope_positions

    def spy(m, kwargs):
        out = real(m, kwargs)
        seen.append(out is not kwargs)
        return out

    monkeypatch.setattr(GG, "_mrope_positions", spy)
    s = _both(model, *_ids(model, 2, length = 5, pad = 1))
    assert s["replays"] == 8 and not s["refusals"], s
    if transformers.__version__.startswith("4."):
        # transformers 4.x forward reads cache_position[0] on the host.
        assert seen and all(seen)


def test_validation_mismatch_refuses_the_key(host, llama):
    host.perturb = True
    ids, mask = _ids(llama)
    s = _both(llama, ids, mask)
    assert s["refusals"].get("validation mismatch", 0) >= 1 and s["replays"] == 0, s
    _generate(llama, ids, mask, True)
    assert GG.stats(llama)["captures"] == 1


def test_validate_all_pinpoints_a_later_drift(host, llama, monkeypatch):
    _fresh(llama)
    host.perturb = 4
    ids, mask = _ids(llama)
    eager = _generate(llama, ids, mask, False)
    monkeypatch.setenv("UNSLOTH_DECODE_GENERIC_GRAPHS_VALIDATE_ALL", "1")
    assert torch.equal(eager, _generate(llama, ids, mask, True))
    check = GG.stats(llama)["check"]
    # Step 1 captures, step 2 validates (replay 1), so replay 4 is decode step 5.
    assert check["steps"] == 8 and check["mismatches"] == 5, check
    assert check["first_mismatch_step"] == 5 and check["max_abs_diff"] == 1.0, check
    assert check["max_kl"] >= 0.0 and check["top1_disagree"] >= 0
    monkeypatch.delenv("UNSLOTH_DECODE_GENERIC_GRAPHS_VALIDATE_ALL")
    _fresh(llama)
    _generate(llama, ids, mask, True)
    assert GG.stats(llama)["check"]["mismatches"] == 0


def test_graph_path_runs_the_eager_path_regions(monkeypatch):
    seen = []
    monkeypatch.setattr(
        vision._generic_decode_graphs,
        "decode_step",
        lambda model, forward, kwargs, regions: seen.append(regions),
    )
    model = torch.nn.Linear(1, 1)
    model.forward = lambda **kw: 0
    for compiled_decode in (False, True):
        _scope(model, model.forward, compiled_decode)._forward(input_ids = torch.zeros(1, 1))
    assert seen == [None, vision.unsloth_eager_decode]


def test_capture_failure_falls_back_for_the_key(host, llama):
    host.fail = True
    s = _both(llama, *_ids(llama))
    assert s["captures"] == 0 and s["replays"] == 0, s
    reason = "capture failed: RuntimeError: operation not permitted when stream is capturing"
    assert s["refused_keys"] == 1 and s["refusals"] == {reason: 9}, s
    assert s["capture_errors"] == [(reason, s["capture_errors"][0][1])], s
    assert "test_generic_decode_graphs.py" in s["capture_errors"][0][1], s
    assert s["eager_steps"] == 8, s


def test_layers_streamed_from_host_ram_are_not_recorded(host, llama, monkeypatch):
    from unsloth.models import _decode_promote

    asked = []
    monkeypatch.setattr(_decode_promote, "streams_layers", lambda model: asked.append(1) or True)
    s = _both(llama, *_ids(llama))
    reason = "offload_layers streams layers from host RAM in this step"
    assert s["captures"] == 0 and s["capture_errors"] == [] and not host.graphs, s
    assert len(asked) == 1 and s["refusals"] == {reason: 9} and s["eager_steps"] == 9, s


def test_capture_failure_is_not_retried_after_invalidate(host, llama, monkeypatch):
    resets = []
    monkeypatch.setattr(G, "_reset_rng_capture_flag", lambda device: resets.append(device))
    host.fail = True
    ids, mask = _ids(llama)
    s = _both(llama, ids, mask)
    assert s["captures"] == 0 and len(resets) == 1, s
    keys = []
    real_window_state = GG._window_state
    monkeypatch.setattr(
        GG, "_window_state", lambda cache: keys.append(1) or real_window_state(cache)
    )
    for _ in range(2):
        GG.release(llama)
        eager = _generate(llama, ids, mask, False)
        assert torch.equal(eager, _generate(llama, ids, mask, True))
    s = GG.stats(llama)
    assert s["captures"] == 0 and len(resets) == 1 and len(s["capture_errors"]) == 1, (resets, s)
    assert len(keys) == 2, keys
    host.fail = False
    assert _both(llama, ids, mask)["captures"] == 1


def _driver_oom():
    message = "CUDA error: out of memory"
    try:
        return getattr(torch, "AcceleratorError", RuntimeError)(message)
    except TypeError:  # it wants an error code in some versions
        return RuntimeError(message)


OOMS = pytest.mark.parametrize(
    "oom",
    [
        torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB"),
        _driver_oom(),
    ],
    ids = ["allocator", "driver"],
)


@OOMS
def test_out_of_memory_capture_stops_the_call_not_the_key(host, llama, oom):
    host.fail = oom
    ids, mask = _ids(llama)
    s = _both(llama, ids, mask)
    assert s["captures"] == 0 and s["refused_keys"] == 0, s
    assert s["refusals"] == {"capture failed: out of memory": 9}, s
    host.fail = False
    assert torch.equal(_generate(llama, ids, mask, False), _generate(llama, ids, mask, True))
    s = GG.stats(llama)
    assert s["captures"] == 1 and s["replays"] == 8, s


@pytest.mark.parametrize(
    "fail",
    [True, torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 MiB")],
    ids = ["error", "oom"],
)
def test_failed_capture_clears_the_rng_capture_flag(host, llama, monkeypatch, fail):
    # A capture dying after capture_begin leaves CUDA RNG marked capturing until reset.
    resets = []
    monkeypatch.setattr(G, "_reset_rng_capture_flag", lambda device: resets.append(device))
    host.fail = fail
    s = _both(llama, *_ids(llama))
    assert s["captures"] == 0 and s["capture_errors"], s
    assert len(s["capture_errors"]) == 1 and len(resets) == 1, (resets, s)
    assert resets[0].type == "cuda", resets


@OOMS
def test_out_of_memory_capture_resets_the_rng_after_freeing_the_calls_graphs(
    host, llama, monkeypatch, oom
):
    # The RNG reset allocates, so it must run after graphs are freed or it may OOM.
    seen = []

    def reset(device):
        state = GG._state(llama)
        seen.append(
            (len(state.graphs), state.pool is None, sys.exc_info()[0], GG._RECORDING.locked())
        )

    monkeypatch.setattr(G, "_reset_rng_capture_flag", reset)
    host.fail = oom
    s = _both(llama, *_ids(llama))
    assert s["refusals"] == {"capture failed: out of memory": 9}, s
    assert seen == [(0, True, None, True)], seen


def test_capture_setup_failure_runs_eagerly(host, llama, monkeypatch):
    def no_pool():
        raise torch.OutOfMemoryError("pool")

    monkeypatch.setattr(host, "pool", staticmethod(no_pool))
    s = _both(llama, *_ids(llama))
    assert s["replays"] == 0 and any("capture setup failed" in r for r in s["refusals"]), s


@OOMS
def test_out_of_memory_capture_setup_stops_the_call_not_the_key(host, llama, monkeypatch, oom):
    real = GG._buffer_like
    fail = [True]

    def buffer_like(leaf):
        if fail[0]:
            raise oom
        return real(leaf)

    monkeypatch.setattr(GG, "_buffer_like", buffer_like)
    ids, mask = _ids(llama)
    s = _both(llama, ids, mask)
    assert s["captures"] == 0 and s["refused_keys"] == 0, s
    assert s["refusals"] == {"capture setup failed: out of memory": 9}, s
    fail[0] = False
    assert torch.equal(_generate(llama, ids, mask, False), _generate(llama, ids, mask, True))
    s = GG.stats(llama)
    assert s["captures"] == 1 and s["replays"] == 8, s


@OOMS
@pytest.mark.parametrize("release", [False, True], ids = ["kept", "released"])
def test_a_card_that_stays_full_is_asked_in_few_calls(host, llama, monkeypatch, oom, release):
    tries, call = [], [0]
    record = host.record

    def full(*args):
        tries.append(call[0])
        raise oom

    monkeypatch.setattr(host, "record", full)
    ids, mask = _ids(llama)
    _fresh(llama)
    eager = [_generate(llama, ids, mask, False, new) for new in (10, 11, 12)]
    for call[0] in range(20):
        # A longer answer is another key; the card is as full for it.
        n = call[0] % 3
        assert torch.equal(eager[n], _generate(llama, ids, mask, True, 10 + n))
        if release:
            G.release(llama)
    assert tries == (list(range(20)) if release else [0, 1, 3, 7, 15]), tries
    # Room again: the next call that asks records, and the one after it has nothing to wait for.
    monkeypatch.setattr(host, "record", record)
    for _ in range(0 if release else 11):
        assert torch.equal(eager[0], _generate(llama, ids, mask, True))
    captures = GG.stats(llama)["captures"]
    for n in (1, 2):
        assert torch.equal(eager[0], _generate(llama, ids, mask, True))
        assert GG.stats(llama)["captures"] == captures + n, GG.stats(llama)


def test_a_call_that_records_nothing_does_not_end_the_wait(host, llama, monkeypatch):
    tries, call = [], [0]
    record = host.record

    def full(*args):
        tries.append(call[0])
        raise _driver_oom()

    monkeypatch.setattr(host, "record", full)
    ids, mask = _ids(llama)
    _fresh(llama)
    eager = _generate(llama, ids, mask, False)
    for call[0] in range(20):
        # Every second call writes one token: it has no step to record.
        out = _generate(llama, ids, mask, True, 1 if call[0] % 2 else 10)
        assert torch.equal(eager[:, : out.shape[1]], out)
    assert tries == [0, 2, 4, 8, 16], tries
    monkeypatch.setattr(host, "record", record)
    for _ in range(13):
        assert torch.equal(eager, _generate(llama, ids, mask, True))
    s = GG.stats(llama)
    assert s["captures"] == 1 and s["replays"] == 8, s
    assert torch.equal(eager, _generate(llama, ids, mask, True))
    assert GG.stats(llama)["replays"] == 16 and not GG._state(llama).no_memory


def test_other_capture_setup_failures_still_refuse_the_key(host, llama, monkeypatch):
    def buffer_like(leaf):
        raise RuntimeError("unsupported leaf")

    monkeypatch.setattr(GG, "_buffer_like", buffer_like)
    s = _both(llama, *_ids(llama))
    assert s["captures"] == 0 and s["refused_keys"] == 1, s
    assert s["refusals"] == {"capture setup failed: RuntimeError": 9}, s


def test_fingerprint_invalidation(host, llama, monkeypatch):
    from unsloth.kernels import utils as K

    _fresh(llama)
    first = GG._fingerprint(llama)
    assert first is not None and first == GG._fingerprint(llama)
    # In-place edits keep every address a graph reads, so the graphs stay.
    with torch.no_grad():
        next(llama.parameters()).add_(0)
    assert GG._fingerprint(llama) == first
    monkeypatch.setattr(K, "_OPTIMIZER_STEPS", K._OPTIMIZER_STEPS + 1)
    assert GG._fingerprint(llama) == first
    param = next(llama.parameters())
    saved = param.data
    try:
        param.data = saved.clone()
        assert GG._fingerprint(llama) != first
        param.data = saved.to(torch.float64)
        assert GG._fingerprint(llama) != first
    finally:
        param.data = saved
    assert GG._fingerprint(llama) == first
    state = GG._state(llama)
    state.fingerprint = ("stale",)
    state.graphs["k"] = object()
    state.recheck = False
    _generate(llama, *_ids(llama), True)
    assert state.fingerprint != ("stale",)


def test_lora_scale_changes_the_fingerprint(host, llama):
    # PEFT's set_scale changes a Python scale baked into kernels, not parameters.
    _fresh(llama)
    proj = llama.model.layers[0].self_attn.o_proj
    proj.scaling = {"default": 1.0}
    try:
        first = GG._fingerprint(llama)
        assert first == GG._fingerprint(llama)
        proj.scaling["default"] = 0.0
        assert GG._fingerprint(llama) != first
        proj.scaling["default"] = 1.0
        assert GG._fingerprint(llama) == first
    finally:
        del proj.scaling
    peft = pytest.importorskip("peft")
    model = peft.get_peft_model(
        AutoModelForCausalLM.from_pretrained(LLAMA, dtype = torch.float32).eval(),
        peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["o_proj"]),
    )
    first = GG._fingerprint(model)
    model.base_model.model.model.layers[0].self_attn.o_proj.set_scale("default", 0.0)
    assert GG._fingerprint(model) != first


def test_a_kept_graph_reads_updated_adapters_through_their_16_bit_copies(host):
    """In-place adapter updates must reach the bf16 copies graphs read."""
    peft = pytest.importorskip("peft")
    from unsloth.kernels import utils as K

    model = peft.get_peft_model(
        AutoModelForCausalLM.from_pretrained(LLAMA, dtype = torch.float32).eval(),
        peft.LoraConfig(r = 4, init_lora_weights = False, target_modules = ["o_proj"]),
    )
    proj = model.base_model.model.model.layers[0].self_attn.o_proj
    A, B = proj.lora_A["default"].weight, proj.lora_B["default"].weight
    with torch.no_grad():
        read = K._fast_lora_weights(A, B, torch.bfloat16)
        first = GG._fingerprint(model)
        A.mul_(2)
        B.add_(1)
        assert GG._fingerprint(model) == first
        assert torch.equal(read[0], A.bfloat16()) and torch.equal(read[1], B.bfloat16())
        del A._fast_lora
        assert GG._fingerprint(model) != first


def test_model_on_two_devices_stays_eager_for_the_call(host, llama, monkeypatch):
    monkeypatch.setattr(GG, "_fingerprint", lambda model, state = None: None)
    s = _both(llama, *_ids(llama))
    assert s["captures"] == 0 and s["refusals"] == {"not one CUDA device / adapters": 9}, s


@pytest.mark.parametrize("drop", [GG.release, G.invalidate, G.release])
def test_weight_changes_revoke_graphs_and_key_decisions(host, llama, drop):
    _fresh(llama)
    state = GG._state(llama)
    state.graphs["k"] = object()
    state.validated.add("key")
    state.refused["other"] = "validation mismatch"
    state.fingerprint = ("old",)
    drop(llama)
    assert not state.graphs and not state.validated and not state.refused
    assert state.fingerprint is None


def test_cache_layer_checks(host, llama):
    assert GG._cache_reason(None) == "no cache"
    assert GG._cache_reason(DynamicCache()) == "cache DynamicCache"
    cache = StaticCache(config = llama.config, max_cache_len = 16)
    assert GG._cache_reason(cache) == "uninitialized layer"
    with torch.inference_mode():
        llama(input_ids = torch.tensor([[5, 6, 7]]), past_key_values = cache, use_cache = True)
    assert GG._cache_reason(cache) is None

    class Recurrent(cache_utils.StaticLayer):  # 5.x linear-attention layers subclass StaticLayer
        pass

    layer = cache.layers[0]
    layer.__class__ = Recurrent
    assert GG._cache_reason(cache) == "layer Recurrent"
    layer.__class__ = cache_utils.StaticLayer
    cache.offloading = True
    assert GG._cache_reason(cache) == "offloaded cache"
    cache.offloading = False
    host.device_type = "cuda"
    assert GG._cache_reason(cache) == "cache not on CUDA"


@rolls
def test_window_and_host_state_checks():
    layer = cache_utils.StaticSlidingWindowLayer(max_cache_len = 32, sliding_window = 4)
    layer.keys = torch.zeros(1)
    cache = types.SimpleNamespace(layers = [layer])
    name = (
        "cumulative_length_int"
        if "cumulative_length_int" in layer.__dict__
        else "cumulative_length"
    )
    layer.__dict__[name] = 3
    assert GG._window_reason(cache, 1) is None
    layer.__dict__[name] = 4
    assert GG._window_reason(cache, 1) is None
    assert GG._window_state(cache) == (True,)
    layer.__dict__[name] = 3
    assert GG._window_reason(cache, 2) == "sliding window filling"
    assert GG._window_state(cache) == (False,)
    layer.__dict__[name] = 4
    before = GG._host_state(cache)
    layer.__dict__[name] = 5
    assert GG._host_state_reason(before, GG._host_state(cache), 1) is None
    layer.__dict__[name] = 7
    assert GG._host_state_reason(before, GG._host_state(cache), 1) == f"cache host state {name}"
    layer.__dict__[name] = 5
    layer.other = "changed"
    assert GG._host_state_reason(before, GG._host_state(cache), 1) == "cache host state other"
    snap = GG._snapshot(cache)
    GG._advance(cache, 1)
    assert layer.__dict__[name] == 6
    GG._restore(snap)
    assert layer.__dict__[name] == 5


def test_argument_keys(host):
    cache = object()
    a, b = [], []
    x = torch.zeros(2, 1, dtype = torch.long)
    k1 = GG._spec({"ids": x, "mask": {"full": torch.zeros(2, 1, 1, 8)}, "n": 1}, a, cache)
    k2 = GG._spec({"ids": x, "mask": {"full": torch.zeros(2, 1, 1, 9)}, "n": 1}, b, cache)
    assert k1 != k2 and len(a) == len(b) == 2
    assert GG._spec({"ids": x.float()}, [], cache) != GG._spec({"ids": x}, [], cache)
    assert GG._spec({"n": 2}, [], cache) != GG._spec({"n": 1}, [], cache)
    assert GG._spec(cache, [], cache) == ("C",)
    for bad, why in (
        (object(), "argument object"),
        (torch.zeros(3, requires_grad = True), "tensor argument requires grad"),
        (torch.zeros(3, device = "meta"), "tensor argument on meta"),
        (torch.zeros(5 * 1024 * 1024), "large tensor argument"),
    ):
        with pytest.raises(GG._Refuse, match = why):
            GG._spec(bad, [], cache)
    leaves = []
    tree = {"ids": x, "mask": {"full": torch.ones(2)}, "n": 1}
    GG._spec(tree, leaves, cache)
    rebuilt = GG._build(tree, iter([t + 1 for t in leaves]), cache)
    assert torch.equal(rebuilt["ids"], x + 1) and rebuilt["n"] == 1


def test_wanted_gating(monkeypatch):
    model = types.SimpleNamespace(device = torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.delenv("UNSLOTH_DECODE_GENERIC_GRAPHS", raising = False)
    monkeypatch.setattr(G, "ENABLED", True)
    assert GG.wanted(model)
    monkeypatch.setenv("UNSLOTH_DECODE_GENERIC_GRAPHS", "0")
    assert not GG.wanted(model)
    monkeypatch.delenv("UNSLOTH_DECODE_GENERIC_GRAPHS")
    monkeypatch.setattr(G, "ENABLED", False)
    assert not GG.wanted(model)
    monkeypatch.setattr(G, "ENABLED", None)
    monkeypatch.setenv("UNSLOTH_DECODE_CUDA_GRAPHS", "0")
    with G.rl_generation():
        assert not GG.wanted(model)
    monkeypatch.setenv("UNSLOTH_DECODE_CUDA_GRAPHS", "1")
    assert GG.wanted(model)
    model.forward = lambda **kw: None
    assert not GG.wanted(model)
    del model.forward
    model.device = torch.device("cpu")
    assert not GG.wanted(model)


def _radeon(
    monkeypatch,
    ok = True,
    platform = "linux",
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "7.13", raising = False)
    monkeypatch.setattr(G, "ENABLED", None)
    monkeypatch.setattr(G, "_DEFAULT_OK", True)
    monkeypatch.setattr(G, "_rocm_16bit_ok", lambda index: ok)
    monkeypatch.setattr(G, "_rocm_nf4_ok", lambda index: False)
    monkeypatch.setattr(GG.sys, "platform", platform)
    for name in ("UNSLOTH_DECODE_CUDA_GRAPHS", "UNSLOTH_DECODE_GENERIC_GRAPHS"):
        monkeypatch.delenv(name, raising = False)


class _OnCard(torch.nn.Module):
    device = torch.device("cuda", 0)

    def __init__(
        self,
        *layer_types,
        experts = False,
    ):
        super().__init__()
        self.config = types.SimpleNamespace(layer_types = list(layer_types) or None)
        if experts:
            self.experts = type("ToyExperts", (torch.nn.Module,), {})()


def test_radeon_cards_without_a_measurement_stay_eager(monkeypatch):
    _radeon(monkeypatch, ok = False)
    with G.rl_generation():
        assert not GG.wanted(_OnCard())
        monkeypatch.setenv("UNSLOTH_DECODE_CUDA_GRAPHS", "1")
        assert GG.wanted(_OnCard())
        monkeypatch.setenv("UNSLOTH_DECODE_CUDA_GRAPHS", "0")
        assert not GG.wanted(_OnCard())


@pytest.mark.parametrize(
    "arch, platform, all_models",
    [("gfx1201", "linux", True), ("gfx1201", "win32", False), ("gfx1151", "linux", False)],
)
def test_radeon_default_by_model(monkeypatch, arch, platform, all_models):
    from unsloth.kernels import hip_runtime

    _radeon(monkeypatch, platform = platform)
    monkeypatch.setattr(hip_runtime, "arch", lambda index: arch)
    with G.rl_generation():
        assert GG.wanted(_OnCard())
        assert GG.wanted(_OnCard("full_attention", "sliding_attention"))
        for model in (_OnCard("full_attention", "linear_attention"), _OnCard(experts = True)):
            assert GG.wanted(model) == all_models
            monkeypatch.setenv("UNSLOTH_DECODE_CUDA_GRAPHS", "1")
            assert GG.wanted(model)
            monkeypatch.delenv("UNSLOTH_DECODE_CUDA_GRAPHS")


def test_radeon_experts_with_bitsandbytes_weights_stay_eager(monkeypatch):
    from unsloth.kernels import hip_runtime

    _radeon(monkeypatch)
    monkeypatch.setattr(hip_runtime, "arch", lambda index: "gfx1201")
    monkeypatch.setattr(G, "_projection_kind", lambda model: "nf4")
    with G.rl_generation():
        assert GG.wanted(_OnCard())
        assert not GG.wanted(_OnCard(experts = True))


@pytest.mark.parametrize("measured", ["_rocm_16bit_ok", "_rocm_nf4_ok"])
def test_radeon_default_reads_the_card_of_the_model(monkeypatch, measured):
    from unsloth.kernels import hip_runtime

    _radeon(monkeypatch, ok = False)
    monkeypatch.setattr(G, measured, lambda index: index == 1)
    monkeypatch.setattr(hip_runtime, "arch", lambda index: ("gfx1100", "gfx1201")[index])
    model = _OnCard()
    with G.rl_generation():
        assert not GG.wanted(model)
        model.device = torch.device("cuda", 1)
        assert GG.wanted(model)


@pytest.mark.parametrize("arch", ["gfx1201", "gfx1151"])
def test_radeon_default_replays_every_step_of_a_layer_chain(host, llama, monkeypatch, arch):
    from unsloth.kernels import hip_runtime

    ids, mask = _ids(llama, 4, pad = 2)
    _fresh(llama)
    eager = _generate(llama, ids, mask, False)
    _radeon(monkeypatch)
    monkeypatch.setattr(hip_runtime, "arch", lambda index: arch)
    with G.rl_generation():
        assert (
            GG.plan(llama, (), {"input_ids": ids, "max_new_tokens": 10}, ids) == "graph"
        ), GG.PLANS
        assert torch.equal(eager, _generate(llama, ids, mask, True))
    assert llama.config.num_hidden_layers > 1
    s = GG.stats(llama)
    assert s["captures"] == 1 and s["replays"] == 8 and s["refusals"] == {}, s


def test_two_radeon_cards_stay_eager(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    assert GG._Cuda.multidevice_supported()
    monkeypatch.setattr(torch.version, "hip", "7.13", raising = False)
    assert not GG._Cuda.multidevice_supported()


def test_inert_when_compiling(host):
    def forward(**kwargs):
        return kwargs["input_ids"] * 2

    model = torch.nn.Linear(1, 1)
    model.forward = forward
    scope = _scope(model, forward, False)

    def step(x):
        assert GG.decode_step(model, forward, {"input_ids": x}) is None
        assert not GG.wanted(model)
        return scope._forward(input_ids = x) + 1

    counters.clear()
    x = torch.ones(2, 1)
    assert torch.equal(torch.compile(step, backend = "eager", fullgraph = True)(x), x * 2 + 1)
    assert not counters["graph_break"]
    assert GG._ATTR not in model.__dict__


def test_generate_routes_only_static_cache_calls():
    source = inspect.getsource(vision.unsloth_base_fast_generate)
    call = "_generic_decode_graphs.plan(self, args, kwargs, input_ids)"
    assert call in source
    i = source.index(call)
    guard = source[source.rindex("\n", 0, source.rindex(" if ", 0, i)) : i]
    assert guard.count(" if ") == 1, guard
    for clause in (
        'cache_implementation == "static"',
        "not force_dynamic_cache",
        "not compile_decode",
    ):
        assert clause in guard


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda() or torch.version.hip is not None, reason = "NVIDIA CUDA")
@pytest.mark.parametrize("name", [LLAMA, GEMMA3])
def test_real_capture_matches_eager(name, monkeypatch):
    monkeypatch.setattr(G, "ENABLED", True)
    torch.manual_seed(0)
    # Below sm80 Inductor skips bf16 frames, a hard error in torch 2.14 for zoo's Gemma3 RMSNorm.
    bf16 = torch.cuda.is_bf16_supported(including_emulation = False)
    model = (
        AutoModelForCausalLM.from_pretrained(name, dtype = torch.bfloat16 if bf16 else torch.float16)
        .cuda()
        .eval()
    )
    ids, mask = _ids(model, 2, pad = 1)
    ids, mask = ids.cuda(), mask.cuda()
    eager = _generate(model, ids, mask, False, 24)
    graphed = _generate(model, ids, mask, True, 24)
    s = GG.stats(model)
    assert torch.equal(eager, graphed), s
    assert s["captures"] == 1 and s["replays"] == 22 and not s["refusals"], s


@pytest.mark.gpu
@pytest.mark.skipif(not has_real_cuda() or torch.version.hip is not None, reason = "NVIDIA CUDA")
def test_kept_graph_replays_updated_lora_after_optimizer_steps(monkeypatch):
    peft = pytest.importorskip("peft")
    monkeypatch.setenv("UNSLOTH_DECODE_GRAPHS_KEEP_FOR_TRAINING", "1")
    monkeypatch.setattr(G, "ENABLED", None)
    monkeypatch.setattr(G, "_DEFAULT_OK", True)
    monkeypatch.setattr(G, "_STUDIO_DEFAULT_OK", True)
    dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation = False) else torch.float16
    )

    def build():
        torch.manual_seed(0)
        model = peft.get_peft_model(
            AutoModelForCausalLM.from_pretrained(LLAMA, dtype = dtype).cuda(),
            peft.LoraConfig(r = 8, lora_alpha = 16, init_lora_weights = False, target_modules = ["q_proj", "v_proj", "down_proj"]),
        )  # fmt: skip
        base = model.base_model.model
        base._old_generate = base.generate
        base.generate = types.MethodType(vision.unsloth_base_fast_generate, base)
        return model, base

    ids, mask = _ids(build()[1], 2, pad = 1)
    ids, mask = ids.cuda(), mask.cuda()

    def rounds(graphs):
        model, base = build()
        if not graphs:
            monkeypatch.setenv("UNSLOTH_DECODE_CUDA_GRAPHS", "0")
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr = 1e-2, fused = True
        )
        outs, captures = [], []
        for _ in range(3):
            base.eval()
            before = (GG.stats(base) or {}).get("captures", 0)
            outs.append(base.generate(input_ids = ids, attention_mask = mask, max_new_tokens = 16, min_new_tokens = 16,
                                      do_sample = False, pad_token_id = 0).cpu())  # fmt: skip
            captures.append((GG.stats(base) or {}).get("captures", 0) - before)
            base.train()
            loss = model(input_ids = ids, attention_mask = mask, labels = ids).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none = True)
        monkeypatch.delenv("UNSLOTH_DECODE_CUDA_GRAPHS", raising = False)
        return outs, captures

    eager, _ = rounds(False)
    graphed, captures = rounds(True)
    assert captures == [1, 0, 0], captures
    assert not torch.equal(eager[0], eager[-1])
    assert all(torch.equal(a, b) for a, b in zip(eager, graphed))


def test_grpo_hidden_states_wrapper_keeps_graphs_eligible():
    class M(torch.nn.Module):
        def forward(self, x):
            return x

    m = M()
    assert GG._plain_forward(m)
    m.forward = types.MethodType(M.forward, m)
    assert GG._plain_forward(m)
    m.forward = types.MethodType(M.forward, M())
    assert not GG._plain_forward(m)

    @functools.wraps(M.forward)
    def autocast_forward(self, *args, **kwargs):  # accelerate's mixed-precision wrapper shape
        return M.forward(self, *args, **kwargs)

    m.forward = types.MethodType(autocast_forward, m)
    assert GG._plain_forward(m)
    m._hf_hook = object()
    assert not GG._plain_forward(m)
    del m._hf_hook

    def wrapped_forward(*args, **kwargs):
        return M.forward(m, *args, **kwargs)

    wrapped_forward._unsloth_grpo_hidden_states_forward_wrapped = True
    m.forward = wrapped_forward
    assert GG._plain_forward(m)
    m.forward = types.MethodType(wrapped_forward, m)  # accelerate rebinds it as a bound method
    assert GG._plain_forward(m)
    m.forward = lambda *a, **k: None
    assert not GG._plain_forward(m)

    m = M()
    with vision._EagerDecodeSteps(m):
        assert "forward" in m.__dict__
    assert "forward" not in m.__dict__
    m.forward = types.MethodType(autocast_forward, m)
    previous = m.__dict__["forward"]
    with vision._EagerDecodeSteps(m):
        assert m.__dict__["forward"] is not previous
    assert m.__dict__["forward"] is previous


@rolls
def test_rolling_update_matches_transformers_rows(host):
    classes = GG._rolling_update_classes()
    assert classes, NO_ROLL
    for cls, counter in classes:
        torch.manual_seed(0)
        layers = [_sliding_layer(cls), _sliding_layer(cls)]
        prefill = torch.randn(2, 3, 6, 8), torch.randn(2, 3, 6, 8)
        steps = [(torch.randn(2, 3, 1, 8), torch.randn(2, 3, 1, 8)) for _ in range(5)]
        for layer in layers:
            layer.update(*prefill, {"cache_position": torch.arange(6)})
        for i, (k, v) in enumerate(steps):
            step_kwargs = {"cache_position": torch.tensor([6 + i])}
            a = layers[0].update(k, v, step_kwargs)
            with GG._graphable_rolls():
                b = layers[1].update(k, v, step_kwargs)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
            assert layers[0].__dict__[counter] == layers[1].__dict__[counter]


@rolls
def test_full_window_snapshot_keeps_slot_zero_and_undoes_the_roll(host):
    classes = GG._rolling_update_classes()
    assert classes, NO_ROLL
    for cls, counter in classes:
        for graphable in (False, True):
            torch.manual_seed(0)
            layer = _sliding_layer(cls)
            layer.update(
                torch.randn(2, 3, 6, 8),
                torch.randn(2, 3, 6, 8),
                {"cache_position": torch.arange(6)},
            )
            cache = types.SimpleNamespace(layers = [layer])
            for i in range(3):
                keys, values = layer.keys.clone(), layer.values.clone()
                count = layer.__dict__[counter]
                snapshot = GG._snapshot(cache)
                rows = [e[1] for e in snapshot[1] if e[0] is layer.keys or e[0] is layer.values]
                assert len(rows) == 2 and all(r.shape[-2] == 1 for r in rows), [
                    r.shape for r in rows
                ]
                step = (
                    torch.randn(2, 3, 1, 8),
                    torch.randn(2, 3, 1, 8),
                    {"cache_position": torch.tensor([6 + i])},
                )
                with GG._graphable_rolls() if graphable else contextlib.nullcontext():
                    layer.update(*step)
                assert not torch.equal(layer.keys, keys)
                GG._restore(snapshot)
                assert torch.equal(layer.keys, keys) and torch.equal(layer.values, values)
                assert layer.__dict__[counter] == count
                layer.update(*step)
            assert all(e[1].numel() == 1 for e in GG._snapshot(cache, rows = False)[1])


def test_keys_changing_every_step_stop_capturing_for_the_call(host, llama, monkeypatch):
    ids, mask = _ids(llama)
    step = iter(range(10**6))
    real = GG._window_state
    monkeypatch.setattr(GG, "_window_state", lambda cache: real(cache) + (next(step),))
    s = _both(llama, ids, mask, 16)
    assert s["captures"] == GG._MAX_UNREPLAYED_CAPTURES and s["replays"] == 0, s
    assert s["graphs"] == 0, s
    assert s["refusals"] == {"graph key changes every step": 15 - GG._MAX_UNREPLAYED_CAPTURES}, s
    _generate(llama, ids, mask, True, 16)
    assert GG.stats(llama)["captures"] == 2 * GG._MAX_UNREPLAYED_CAPTURES


def test_full_length_type_ids_from_a_trainer_still_replay(host, gemma3, monkeypatch):
    # TRL GRPO's full-length mm_token_type_ids would give every step a new key.
    real = type(gemma3).prepare_inputs_for_generation

    def prepare(self, input_ids, *args, **kwargs):
        out = real(self, input_ids, *args, **kwargs)
        out["mm_token_type_ids"] = torch.zeros(input_ids.shape, dtype = torch.long)
        return out

    monkeypatch.setattr(type(gemma3), "prepare_inputs_for_generation", prepare)
    seen = []
    real_spec = GG._spec

    def spec(value, leaves, cache):
        out = real_spec(value, leaves, cache)
        if isinstance(value, torch.Tensor) and value.dtype == torch.long and value.dim() == 2:
            seen.append(tuple(value.shape))
        return out

    monkeypatch.setattr(GG, "_spec", spec)
    new = 6
    s = _both(gemma3, *_ids(gemma3, 2, length = 3), new)
    assert s["captures"] == 1 and s["replays"] == new - 2 and not s["refusals"], s
    assert seen and all(shape[-1] == 1 for shape in seen), seen


def test_step_type_ids_only_with_prebuilt_masks():
    t = torch.zeros(2, 9, dtype = torch.long)
    kwargs = {"mm_token_type_ids": t, "attention_mask": torch.ones(2, 9)}
    assert GG._step_type_ids(kwargs, 1) is kwargs
    kwargs = {
        "mm_token_type_ids": t,
        "token_type_ids": t,
        "attention_mask": {"full_attention": None},
    }
    out = GG._step_type_ids(kwargs, 1)
    assert out is not kwargs and kwargs["mm_token_type_ids"] is t
    for name in ("mm_token_type_ids", "token_type_ids"):
        assert out[name].shape == (2, 1) and out[name].stride() == (1, 1)


@rolls
def test_step_that_fills_the_window_is_never_captured(host, gemma3):
    window = gemma3.config.sliding_window
    # Run past the window first, so capturing the rolling branch could succeed.
    _fresh(gemma3)
    _generate(gemma3, *_ids(gemma3, 2, length = 3), True, window + 4)
    assert GG._ROLL_INDEX
    new = 8
    s = _both(gemma3, *_ids(gemma3, 2, length = window - 1), new)
    assert s["refusals"] == {"sliding window fills in this step": 1}, s
    assert s["captures"] == 1 and s["validations"] == 1 and s["replays"] == new - 3, s
    state = gemma3.__dict__[GG._ATTR]
    assert all(all(key[2]) for key in state.validated), state.validated


def test_replayable_allows_only_restartable_stopping_criteria():
    recorder = types.SimpleNamespace(_unsloth_restartable = True)
    assert GG.replayable({})
    assert GG.replayable({"stopping_criteria": [recorder]})
    assert not GG.replayable({"stopping_criteria": [recorder, object()]})
    assert not GG.replayable({"stopping_criteria": [object()]})


def test_linear_reason_ignores_unused_state_slots(host):
    conv, rec = torch.zeros(1, 2, 3), torch.zeros(1, 2, 4, 4)
    layer = types.SimpleNamespace(
        conv_states = {0: conv, 1: None, 2: None},
        recurrent_states = {0: rec, 1: None, 2: None},
        has_previous_state = {0: True, 1: False, 2: False},
        is_conv_states_initialized = {0: True, 1: False, 2: False},
        is_recurrent_states_initialized = {0: True, 1: False, 2: False},
    )
    assert GG._linear_reason(layer) is None
    layer.conv_states[1] = torch.zeros(1, 2, 3)
    layer.is_conv_states_initialized[1] = True
    assert GG._linear_reason(layer) == "uninitialized layer"
    layer.has_previous_state[1] = True
    assert GG._linear_reason(layer) is None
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
