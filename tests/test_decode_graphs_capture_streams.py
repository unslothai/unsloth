# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Decode graphs kept across generate() calls of different batch sizes: torch >= 2.12 frees the cuBLAS
workspaces of a graph's capture stream when that graph is destroyed, so dropping one batch size's graph
(keep_only) must not free the workspace a kept graph replays with. Each captured step owns its stream."""

import os
import subprocess
import sys
import textwrap

import pytest

import unsloth  # noqa: F401  (must precede transformers)
from unsloth import FastLanguageModel
import torch

import unsloth.models._decode_graphs as G

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA only")
TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5-Coder"
PROMPTS = [
    "Once upon a time there was",
    "The capital of France is Paris and",
    "def f(x):",
    "1, 2, 3,",
]


def _generate(model, tok, bsz, graphs, monkeypatch):
    monkeypatch.setattr(G, "ENABLED", graphs)
    enc = tok((PROMPTS * 16)[:bsz], return_tensors = "pt", padding = True).to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens = 24, min_new_tokens = 24, do_sample = False)
    torch.cuda.synchronize()
    return out


@cuda
def test_live_steps_never_share_a_capture_stream(monkeypatch):
    """Batch 2 then batch 4: the batch-2 step is dropped (keep_only), the kept batch-4 step was captured on
    a stream no destroyed graph used, and it still replays the eager tokens after empty_cache()."""
    model, tok = FastLanguageModel.from_pretrained(TINY, max_seq_length = 2048, load_in_4bit = False)
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    captured = []
    begin = G._begin

    def spy(graph, pool):
        captured.append(torch.cuda.current_stream().cuda_stream)
        return begin(graph, pool)

    monkeypatch.setattr(G, "_begin", spy)
    eager = _generate(model, tok, 4, False, monkeypatch)
    _generate(model, tok, 2, True, monkeypatch)
    first = set(captured)
    captured.clear()
    _generate(model, tok, 4, True, monkeypatch)
    second = set(captured)
    state = G._state(model)
    assert [key[0] for key in state.graphs] == [4], list(state.graphs)
    assert first and second and not first & second, (first, second)
    torch.cuda.empty_cache()
    replays = G.stats(model)["replays"]
    assert torch.equal(_generate(model, tok, 4, True, monkeypatch), eager)
    assert G.stats(model)["replays"] > replays


_CHILD = textwrap.dedent(
    """
    import sys
    import unsloth
    from unsloth import FastLanguageModel
    import torch
    import unsloth.models._decode_graphs as G

    model, tok = FastLanguageModel.from_pretrained(sys.argv[1], max_seq_length = 1024, load_in_4bit = False)
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    prompts = ["Once upon a time there was", "The capital of France is Paris and", "def f(x):", "1, 2, 3,"] * 16

    def gen(bsz, graphs):
        G.ENABLED = graphs
        enc = tok(prompts[:bsz], return_tensors = "pt", padding = True).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens = 32, min_new_tokens = 32, do_sample = False)
        torch.cuda.synchronize()
        return out

    eager = gen(64, False)
    gen(16, True)
    gen(64, True)
    torch.cuda.empty_cache()
    again = gen(64, True)
    assert G.stats(model)["replays"] > 0
    print("SAME", bool(torch.equal(again, eager)))
    """
)


@cuda
def test_kept_graph_replays_after_another_batch_is_dropped(tmp_path):
    """Qwen2.5-0.5B projection shapes (cuBLAS uses its workspace there): batch 16, batch 64, empty_cache(),
    batch 64 again. Before the fix the last call read the freed workspace: an illegal memory access."""
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    tok = AutoTokenizer.from_pretrained(TINY)
    config = Qwen2Config(
        vocab_size = 151936, hidden_size = 896, intermediate_size = 4864, num_hidden_layers = 2,
        num_attention_heads = 14, num_key_value_heads = 2, tie_word_embeddings = True,
        max_position_embeddings = 32768, rope_theta = 1000000.0,
    )  # fmt: skip
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    child = subprocess.run(
        [sys.executable, "-c", _CHILD, str(tmp_path)],
        capture_output = True, text = True, timeout = 900, env = dict(os.environ),
    )  # fmt: skip
    assert child.returncode == 0 and "SAME True" in child.stdout, (child.stdout + child.stderr)[
        -3000:
    ]


@cuda
def test_a_dropped_capture_stream_releases_its_claim_without_gc():
    """Claims are acyclic: dropping a graph's stream frees the reservation at once, so recapturing many
    times (or under a frozen GC during training) never runs out of pooled streams."""
    import gc

    import unsloth.models._generic_decode_graphs as GG

    gc.collect()
    gc.disable()
    try:
        before = len(G._CLAIMS)
        stream = GG._Cuda.new_stream()
        assert len(G._CLAIMS) == before + 1
        del stream
        assert len(G._CLAIMS) == before
        for _ in range(4 * G._STREAM_POOL_TRIES):
            GG._Cuda.side_stream(torch.cuda.current_device())
        assert len(G._CLAIMS) == before
    finally:
        gc.enable()


def test_a_dropped_capture_stream_is_used_again(monkeypatch):
    """torch keeps the BLAS workspaces of every stream used once: a capture takes a stream whose graph is gone
    before it takes a new one, and never one that a live graph holds."""

    class Pool:
        made = 0

        def __init__(
            self,
            device = None,
            priority = 0,
            stream_id = None,
            device_index = None,
            device_type = None,
        ):
            if stream_id is None:
                Pool.made += 1
                stream_id, device_index, device_type = Pool.made, device, 1
            self.stream_id, self.device_index, self.device_type = (
                stream_id,
                device_index,
                device_type,
            )
            self.cuda_stream = 1000 * device_index + stream_id

    monkeypatch.setattr(torch.cuda, "Stream", Pool)
    monkeypatch.setattr(
        torch.cuda._utils, "_get_device_index", lambda device, optional: device or 0
    )
    monkeypatch.setattr(G, "_CLAIMS", type(G._CLAIMS)())
    monkeypatch.setattr(G, "_CAPTURED_ON", {})
    first, second = G.StreamClaim(), G.StreamClaim()
    a, b = G.capture_stream(first), G.capture_stream(second)
    assert a.cuda_stream != b.cuda_stream and first.ids == [a.cuda_stream]
    del first
    for _ in range(100):
        again = G.StreamClaim()
        stream = G.capture_stream(again)
        assert (stream.cuda_stream, stream.stream_id) == (a.cuda_stream, a.stream_id)
        del again
    assert Pool.made == 2
    other = G.StreamClaim()
    assert G.capture_stream(other, 1).device_index == 1 and Pool.made == 3


@cuda
def test_captures_of_changing_batches_keep_no_memory(monkeypatch):
    model, tok = FastLanguageModel.from_pretrained(TINY, max_seq_length = 2048, load_in_4bit = False)
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    tok.pad_token = tok.pad_token or tok.eos_token
    kept = []
    for _ in range(6):
        for bsz in (2, 4, 1):
            _generate(model, tok, bsz, True, monkeypatch)
        kept.append(torch.cuda.memory_allocated())
    assert G.stats(model)["captures"] >= 12, G.stats(model)
    assert kept[-1] <= kept[1] + 2**20, kept
