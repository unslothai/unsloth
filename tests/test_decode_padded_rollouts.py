# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import itertools
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

import unsloth  # noqa: F401  (must precede transformers)
import torch

import unsloth.kernels.decode_attention as D
import unsloth.models._decode_graphs as G
import unsloth.models.llama as L
from tests.test_decode_host_reads import _generate, _model

ROOT = Path(__file__).resolve().parents[1]


def _attend(Q, cache, keep, slot, scale):
    """decode_attention() in float64, over the rows the kernel may read and no others."""
    length = int(slot) + 1
    K, V = (cache[:length, i].permute(1, 2, 0, 3).double() for i in (0, 1))
    groups = Q.shape[1] // K.shape[1]
    K, V = K.repeat_interleave(groups, 1), V.repeat_interleave(groups, 1)
    scores = (Q.double() * scale) @ K.transpose(-1, -2)
    scores = scores.masked_fill(~keep[:, None, None, :length], float("-inf"))
    return (scores.softmax(-1) @ V).to(Q.dtype)


KERNEL = textwrap.dedent(
    """
    import importlib, inspect, itertools, sys, types, torch
    root = sys.argv[1]
    for name in ("", ".kernels"):   # the kernel module without unsloth's own imports
        pkg = types.ModuleType("bare" + name); pkg.__path__ = [root + "/unsloth" + name.replace(".", "/")]
        sys.modules["bare" + name] = pkg
    D = importlib.import_module("bare.kernels.decode_attention")
    exec(sys.stdin.read())
    torch.manual_seed(0)
    worst = 0.0
    shapes = [(1, 1), (2, 2), (6, 2), (7, 1), (8, 4)]   # query heads, K / V heads
    cases = [(D.PARTS, 256, *c) for c in itertools.product(shapes, (16, 32), (1, 31, 33, 130, 200))]
    # 16 programs read 512 rows per round: 600 takes a second one, the short lengths leave programs without rows.
    cases += [(split, 640, *c) for split in (8, 16) for c in itertools.product([(1, 1), (6, 2)], (16,), (1, 33, 600))]
    for split, rows, (heads, kv_heads), dim, length in cases:
        bsz = 3
        cache = torch.randn(rows, 2, bsz, kv_heads, dim)
        cache[length:] = float("nan")   # rows past the length must not be read
        keep = torch.ones(bsz, rows, dtype = torch.bool)
        for row, pad in enumerate((0, 1, length - 1)):
            keep[row, : min(pad, length - 1)] = False
            cache[: min(pad, length - 1), :, row] = float("nan")   # nor the padding
        Q = torch.randn(bsz, heads, 1, dim) * 3
        got = D.decode_attention(Q, cache, keep, torch.tensor([length - 1]), dim ** -0.5, split)
        clean = cache.nan_to_num(0.0)
        worst = max(worst, float((got - _attend(Q, clean, keep, torch.tensor([length - 1]), dim ** -0.5)).abs().max()))
        assert torch.isfinite(got).all()
    print("WORST", worst)
    """
)


def test_kernel_matches_float64():
    pytest.importorskip("triton")
    import inspect

    env = dict(os.environ, TRITON_INTERPRET = "1", CUDA_VISIBLE_DEVICES = "")
    out = subprocess.run(
        [sys.executable, "-c", KERNEL, str(ROOT)], input = inspect.getsource(_attend),
        env = env, capture_output = True, text = True, timeout = 900,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr[-3000:]
    assert float(out.stdout.split("WORST")[1]) < 5e-6, out.stdout


class _OnGpu(torch.Tensor):
    """Token ids decode_step() takes for CUDA ones."""

    is_cuda = True


@pytest.fixture
def graphs(monkeypatch):
    """On the CPU a "graph" reruns the captured step with the buffers it was captured with."""
    log = types.SimpleNamespace(captured = [], attended = 0, written = 0, fail = False)

    def attend(Q, cache, *args):
        log.attended += 1
        if log.fail:
            raise RuntimeError("no kernel here")
        *args, split = args
        log.built.add(D.kernel_key(cache, Q.shape[1], split))
        return _attend(Q, cache, *args)

    def capture(
        state, model, decode, logits, mask_fn, s, rope_len, past, autocast, mask, seq_len, span = None, padded = False
    ):  # fmt: skip
        keep, drop = (s["attend"], None) if padded else (s.get("keep"), s.get("drop"))
        step = types.SimpleNamespace(
            statics = G._StepStatics(rope_len, s["slot"], span, keep, drop), logits = None
        )

        step.statics.split = padded
        if not padded:
            step.statics.kv_len = seq_len + 1
            step.statics.mask = mask_fn(model, mask, s["ids"].shape[0], 1, s["like"], seq_len)

        def replay():
            # A new length reaches the attention only through the GPU buffers.
            if padded:
                step.statics.kv_len = step.statics.mask = None
            step.logits = G._run_step(model, decode, logits, s, step.statics, past)

        replay()
        step.replay = replay
        log.captured.append((s["ids"].shape[0], bool(padded)))
        return step

    fill = G._padding_on_gpu

    def padding(state, *args):
        before = state.padding
        fill(state, *args)
        log.written += before is None or before[0] is not state.padding[0]

    monkeypatch.setattr(D, "decode_attention", attend)
    monkeypatch.setattr(D, "supported", lambda *args: True)
    monkeypatch.setattr(D, "pays_without_padding", lambda device: True)
    log.built = set()
    monkeypatch.setattr(D, "BUILT", log.built)
    monkeypatch.setattr(G, "_capture", capture)
    monkeypatch.setattr(G, "_padding_on_gpu", padding)
    monkeypatch.setattr(G, "_fingerprint", lambda *args: 1)
    monkeypatch.setattr(G, "_eligible", lambda *args: None)
    monkeypatch.setattr(G, "_host_embedding", lambda model: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    step = G.decode_step
    monkeypatch.setattr(
        G, "decode_step",
        lambda model, decode, logits, mask_fn, ids, *args: step(
            model, decode, logits, mask_fn, ids.as_subclass(_OnGpu), *args
        ),
    )  # fmt: skip
    return log


def _batch(*pads, length = 9):
    ids = torch.randint(1, 64, (len(pads), length), generator = torch.Generator().manual_seed(0))
    mask = torch.ones_like(ids)
    for row, pad in enumerate(pads):
        mask[row, :pad] = 0
    return dict(input_ids = ids, attention_mask = mask)


@pytest.mark.parametrize("name", ["llama", "qwen3"])
@pytest.mark.parametrize(
    "pads, others", [((0, 4, 2), (3, 0, 5)), ((0, 0), (0, 0)), ((0,), (0,)), ((3,), (0,)), ((0, 0), (1, 0))]
)  # fmt: skip
def test_one_graph_for_every_length(name, pads, others, graphs, monkeypatch):
    model, _ = _model(name, monkeypatch)
    monkeypatch.setattr(G, "WHOLE_BUILD_STEPS", 0)
    batch = _batch(*pads)
    monkeypatch.setattr(G, "ENABLED", False)
    eager = _generate(model, 40, **batch)
    assert not graphs.captured
    monkeypatch.setattr(G, "ENABLED", True)
    assert torch.equal(_generate(model, 40, **batch), eager)
    stats = G.stats(model)
    assert graphs.captured == [(len(pads), True)], graphs.captured
    assert (
        stats["replays"] >= 36 and stats["disabled"] is None and stats["padded_off"] is None
    ), stats
    assert graphs.written == 1
    other = _batch(*others)
    out = _generate(model, 40, **other)
    assert graphs.written == 2 and len(graphs.captured) == 1
    monkeypatch.setattr(G, "ENABLED", False)
    assert torch.equal(_generate(model, 40, **other), out)


@pytest.mark.parametrize(
    "why",
    ["no padding", "one row", "one padded row", "a T4", "switched off", "sliding window", "power of two spans"],
)  # fmt: skip
def test_other_batches_keep_their_path(why, graphs, monkeypatch):
    model, _ = _model("llama", monkeypatch)
    pads = {
        "no padding": (0, 0, 0),
        "one row": (0,),
        "one padded row": (3,),
        "a T4": (0, 0),
        "power of two spans": (0,),
    }
    batch = _batch(*pads.get(why, (0, 4, 2)))
    if why in ("no padding", "one row", "one padded row"):
        monkeypatch.setattr(G, "WHOLE_GRAPH", False)
    if why == "a T4":
        monkeypatch.setattr(D, "pays_without_padding", lambda device: False)
    if why == "power of two spans":
        monkeypatch.setattr(G, "FULL", True)
    if why == "switched off":
        monkeypatch.setattr(G, "PADDED_GRAPH", False)
    if why == "sliding window":
        model.config.sliding_window = 64
    monkeypatch.setattr(G, "ENABLED", False)
    eager = _generate(model, 20, **batch)
    monkeypatch.setattr(G, "ENABLED", True)
    assert torch.equal(_generate(model, 20, **batch), eager)
    assert graphs.attended == 0 and graphs.captured and not graphs.captured[0][1], graphs.captured


def test_programs_per_head(monkeypatch):
    def parts(rows, bsz, **padding):
        return D.parts(torch.empty(rows, 2, bsz, 1, 1, device = "meta"), **padding)

    monkeypatch.setattr(D, "pays_without_padding", lambda device: True)
    assert [parts(2048, n) for n in (1, 2, 3, 16)] == [4] * 4
    assert [parts(2304, n) for n in (1, 2, 3, 16)] == [16, 16, 8, 8]
    assert [parts(2304, n, padding = True) for n in (2, 3, 16)] == [16, 4, 4]
    monkeypatch.setattr(D, "pays_without_padding", lambda device: False)
    assert parts(2304, 1) == parts(2304, 8) == 4


def test_only_chips_with_a_timed_card_take_the_whole_step_without_padding(monkeypatch):
    cards = [(7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)]
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: cards[device])
    D.pays_without_padding.cache_clear()
    try:
        taken = [card for index, card in enumerate(cards) if D.pays_without_padding(index)]
    finally:
        D.pays_without_padding.cache_clear()
    assert taken == [(8, 0), (8, 6), (8, 9), (12, 0)]


@pytest.mark.parametrize("whole", [True, False])
def test_the_switch_also_keeps_the_programs_of_two_long_padded_prompts(whole, graphs, monkeypatch):
    model, _ = _model("llama", monkeypatch)
    monkeypatch.setattr(L, "KV_CACHE_INCREMENT", 2100)
    monkeypatch.setattr(G, "WHOLE_GRAPH", whole)
    monkeypatch.setattr(G, "ENABLED", False)
    eager = _generate(model, 20, **_batch(0, 4))
    monkeypatch.setattr(G, "ENABLED", True)
    assert torch.equal(_generate(model, 20, **_batch(0, 4)), eager)
    assert {key[-1] for key in graphs.built} == {4 * D.PARTS if whole else D.PARTS}
    # Every replayed step and the capture run the kernel in each of the two layers.
    assert graphs.attended == 2 * (G.stats(model)["replays"] + 1)


@pytest.mark.parametrize("pads", [(0,), (0, 0), (3,)])
def test_a_short_answer_waits_for_nothing(pads, graphs, monkeypatch):
    model, _ = _model("llama", monkeypatch)
    batch, rows = _batch(*pads), len(pads)
    monkeypatch.setattr(G, "ENABLED", False)
    eager = _generate(model, 90, **batch)
    monkeypatch.setattr(G, "ENABLED", True)
    monkeypatch.setattr(G, "WHOLE_BUILD_STEPS", 60)
    monkeypatch.setattr(G, "WHOLE_SWITCH_STEPS", 20)
    assert torch.equal(_generate(model, 50, **batch), eager[:, :-40])
    assert graphs.captured == [(rows, False)] and not graphs.built  # nothing to build yet
    assert torch.equal(_generate(model, 90, **batch), eager)  # changes the graph on the way
    assert graphs.captured == [(rows, False), (rows, True)] and len(graphs.built) == 1
    assert G.stats(model)["graphs"] == 1
    assert torch.equal(_generate(model, 10, **batch), eager[:, :-80])
    assert len(graphs.captured) == 2
    # The kernel is there now, and this many rows have no graph yet: the whole step at once, but not for a few tokens.
    other = _batch(0, 0, 0)
    monkeypatch.setattr(G, "MAX_LEN_HINT", 9 + 15)  # as unsloth's generate() sets it
    _generate(model, 15, **other)
    monkeypatch.setattr(G, "MAX_LEN_HINT", 0)
    _generate(model, 50, **other)
    assert graphs.captured[2:] == [(3, False), (3, True)], graphs.captured
    _generate(model, 50, **_batch(0, 0, 0, 0))
    assert graphs.captured[4:] == [(4, True)], graphs.captured


def test_a_card_without_the_kernel_masks_from_python(graphs, monkeypatch):
    model, _ = _model("qwen3", monkeypatch)
    batch = _batch(0, 4, 2)
    monkeypatch.setattr(G, "ENABLED", False)
    eager = _generate(model, 20, **batch)
    monkeypatch.setattr(G, "ENABLED", True)
    graphs.fail = True
    assert torch.equal(_generate(model, 20, **batch), eager)
    stats = G.stats(model)
    assert "no kernel here" in stats["padded_off"] and stats["disabled"] is None, stats
    assert graphs.captured == [(3, False)] and graphs.attended == 1


@pytest.fixture
def allow_tf32():
    before = torch.get_float32_matmul_precision()
    yield lambda on: torch.set_float32_matmul_precision("high" if on else "highest")
    torch.set_float32_matmul_precision(before)


def test_tf32_only_where_torch_may_use_it(allow_tf32):
    allow_tf32(False)
    assert D._precision(torch.float32) == "ieee"
    allow_tf32(True)
    assert D._precision(torch.float32) == "tf32"
    # Exact products would cost 12% of a decode step in 16 bit and gain nothing there.
    assert D._precision(torch.bfloat16) is None and D._precision(torch.float16) is None


CARDS = [(6, 1), (7, 0), (7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)]


@pytest.mark.parametrize("version", [(3, 2), (3, 3), (3, 4), (3, 5), (3, 8)])
def test_cards_that_use_the_kernel(version, monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setattr(D, "TRITON", version)
    monkeypatch.setattr(D, "is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: CARDS[device.index])

    def used(
        card,
        heads,
        kv_heads = 2,
        dim = 64,
    ):
        return D.supported(torch.device("cuda", CARDS.index(card)), heads, kv_heads, dim)

    old = version < (3, 5)
    for card in CARDS:
        aborts = version == (3, 2) and card[0] >= 10
        for groups, dim in itertools.product((1, 2, 4, 6, 7, 8, 9, 16), (64, 128)):
            timed = card == (12, 0) or (card, groups, dim) == ((7, 5), 7, 64)
            want = (not old or groups > 8 or timed) and not aborts
            assert used(card, groups * 2, dim = dim) == want, (card, groups, dim)
        assert not any(used(card, heads, 4) for heads in (2, 6, 35, 66)), card


@pytest.mark.parametrize("card", [(7, 5), (8, 0), (12, 0)])
@pytest.mark.parametrize("version", [(3, 2), (3, 3), (3, 4), (3, 5), (3, 8)])
def test_rows_and_precision_this_triton_can_compile(version, card, allow_tf32, monkeypatch):
    pytest.importorskip("triton")
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **options: launches.append((args, options))

    monkeypatch.setattr(D, "TRITON", version)
    monkeypatch.setattr(D, "_decode_attention_kernel", Kernel())
    monkeypatch.setattr(D, "_decode_attention_join_kernel", Kernel())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: card)

    def launch(groups, dtype = torch.float16):
        launches.clear()
        Q = torch.zeros(3, groups * 2, 1, 16, dtype = dtype).as_subclass(_OnGpu)
        cache, keep = torch.zeros(4, 2, 3, 2, 16, dtype = dtype), torch.ones(3, 4, dtype = torch.bool)
        D.decode_attention(Q, cache, keep, torch.tensor([0]), 0.25)
        (args, options), (join_args, _) = launches
        # Scratch grows with the query heads, not with the padded rows.
        assert join_args[0] is args[4] and args[4].shape[0] == 3 * 2 * D.PARTS * groups
        return options["PAD"], options["PRECISION"]

    rows = [launch(groups)[0] for groups in (1, 2, 7, 8, 16, 20)]
    assert rows == ([16, 16, 16, 16, 16, 32] if version < (3, 5) else [1, 2, 8, 8, 16, 32])
    exact = version == (3, 2) and card == (7, 5)
    assert launch(7)[1] == ("ieee" if exact else None) and launch(16)[1] is None
    allow_tf32(True)
    assert launch(7, torch.float32)[1] == ("ieee" if exact else "tf32")
    allow_tf32(False)
    assert launch(7, torch.float32)[1] == "ieee"


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA only")


@cuda
def test_float32_products_keep_their_precision(allow_tf32):
    generator = torch.Generator("cuda").manual_seed(0)
    cache, Q = (
        torch.randn(shape, device = "cuda", generator = generator) for shape in ((512, 2, 3, 8, 64), (3, 32, 1, 64))
    )  # fmt: skip
    keep = torch.ones(3, 512, dtype = torch.bool, device = "cuda")
    keep[1, :100] = False
    args = cache, keep, torch.tensor([400], device = "cuda"), 64**-0.5
    want = _attend(Q, *args).double()

    def error(tf32):
        allow_tf32(tf32)
        return float((D.decode_attention(Q, *args).double() - want).norm() / want.norm())

    assert error(False) < 2e-6
    if torch.cuda.get_device_capability()[0] >= 8 and torch.version.hip is None:
        assert error(True) > 2e-5


@cuda
@pytest.mark.parametrize("dtype, limit", [(torch.float16, 1e-3), (torch.float32, 2e-6)])
@pytest.mark.parametrize("groups", [1, 2, 7, 8, 16])
def test_few_query_heads_share_a_kv_head(groups, dtype, limit, allow_tf32):
    """Triton before 3.5 has no tl.dot of fewer than 16 rows."""
    allow_tf32(False)
    generator = torch.Generator("cuda").manual_seed(0)
    cache, Q = (
        torch.randn(shape, device = "cuda", dtype = dtype, generator = generator)
        for shape in ((512, 2, 3, 2, 64), (3, groups * 2, 1, 64))
    )  # fmt: skip
    keep = torch.ones(3, 512, dtype = torch.bool, device = "cuda")
    keep[1, :100] = False
    args = cache, keep, torch.tensor([400], device = "cuda"), 64**-0.5
    want = _attend(Q.double(), *args)
    got = D.decode_attention(Q, *args).double()
    assert float((got - want).norm() / want.norm()) < limit


@cuda
@pytest.mark.parametrize("load_in_4bit", [False, True])
def test_padded_rollouts_on_a_card(load_in_4bit, monkeypatch):
    from tests.test_decode_cuda_graphs import MODELS, PROMPTS, _causal, _load
    for name in MODELS:
        model, tok = _load(name, load_in_4bit)
        enc = tok(PROMPTS[:4], return_tensors = "pt", padding = True).to("cuda")
        assert bool((enc.attention_mask == 0).any()), "the prompts need padding"
        tokens = torch.randint(
            10, 1000, (4, 120), generator = torch.Generator().manual_seed(0)
        ).cuda()

        def forced(enabled):
            monkeypatch.setattr(G, "ENABLED", enabled)
            mask, out = enc.attention_mask, []
            with torch.inference_mode(), G.plan_scope("graph" if enabled else "eager"):
                step = model(input_ids = enc.input_ids, attention_mask = mask, use_cache = True)
                pos = mask.long().cumsum(-1)[:, -1:] - 1
                for t in range(tokens.shape[1]):
                    new = tokens[:, t : t + 1]
                    mask, pos = torch.cat([mask, torch.ones_like(new)], 1), pos + 1
                    mask._unsloth_full = False
                    step = model(
                        input_ids = new, attention_mask = mask, position_ids = pos,
                        past_key_values = step.past_key_values, use_cache = True,
                    )  # fmt: skip
                    out.append(step.logits[:, -1].float().cpu())
            G.release(model)
            return torch.stack(out, 1)

        eager = forced(False)
        before = dict(G.stats(_causal(model)))
        graph = forced(True)
        stats = G.stats(_causal(model))
        assert stats["disabled"] is None and stats["padded_off"] is None, stats
        assert stats["captures"] - before.get("captures", 0) == 1, stats
        assert stats["replays"] - before.get("replays", 0) >= tokens.shape[1] - 3, stats
        p, q = eager.log_softmax(-1), graph.log_softmax(-1)
        assert torch.isfinite(graph).all() and float((p.exp() * (p - q)).sum(-1).mean()) < 1e-3
