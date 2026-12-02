# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A segmented decode graph's key omits the KV length, but the batched decode core picks the
grouped route (writes Qn in place) or SDPA (a fresh tensor) from bsz * kv_len. A step captured on
a long prompt (grouped) and replayed after a shorter prompt at the same batch size (SDPA) must
still hand the next segment the attention output, not the stale Qn buffer."""

import pytest

import unsloth  # noqa: F401  (must precede transformers)
import torch

import unsloth.models._decode_graphs as G


def test_bind_core_copies_a_fresh_output_into_the_persistent_buffer():
    buffer = torch.zeros(2, 4, 1, 8)
    value = torch.randn(2, 4, 1, 8)
    route = {"grouped": True}

    def core():
        if route["grouped"]:
            return buffer.copy_(value)
        return value * 2  # SDPA: a new tensor each call

    fixed, run = G._bind_core(core)
    assert fixed is buffer  # persistent: the next segment reads it in place
    route["grouped"] = False
    buffer.zero_()
    run()
    assert torch.equal(fixed, value * 2)
    route["grouped"] = True
    run()
    assert torch.equal(fixed, value)


def test_bind_core_fresh_output_at_capture_uses_a_fixed_buffer():
    buffer = torch.zeros(2, 4, 1, 8)
    value = torch.randn(2, 4, 1, 8)
    route = {"grouped": False}

    def core():
        return buffer.copy_(value) if route["grouped"] else value + 1

    fixed, run = G._bind_core(core)
    assert fixed is not buffer
    route["grouped"] = True
    run()
    assert torch.equal(fixed, value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA only")
def test_long_then_short_prompt_replay_is_eager(monkeypatch):
    from unsloth import FastLanguageModel
    import unsloth.models.llama as L

    # T4's crossover on every card: bsz * kv_len >= 256 takes the grouped route, else SDPA.
    monkeypatch.setattr(L, "_grouped_decode_rule", lambda device: (256, 256, 256))
    monkeypatch.setattr(L, "GROUPED_DECODE", "auto")
    model, _ = FastLanguageModel.from_pretrained(
        "trl-internal-testing/tiny-LlamaForCausalLM-3.2", max_seq_length = 2048, load_in_4bit = False
    )
    FastLanguageModel.for_inference(model)
    g = torch.Generator().manual_seed(0)
    long_ids = torch.randint(100, 30000, (2, 400), generator = g).cuda()
    short_ids = torch.randint(100, 30000, (2, 12), generator = g).cuda()

    def run(ids, enabled):
        # No returned cache (a returned one releases the graphs): logits via a processor, so the
        # captured step stays for the next generate() call.
        monkeypatch.setattr(G, "ENABLED", enabled)
        seen = []

        def record(input_ids, scores):
            seen.append(scores.float().cpu())
            return scores

        tokens = model.generate(
            input_ids = ids, attention_mask = torch.ones_like(ids), max_new_tokens = 24,
            min_new_tokens = 24, do_sample = False, pad_token_id = 0, logits_processor = [record],
        )  # fmt: skip
        return tokens.cpu(), torch.stack(seen)

    eager = run(short_ids, False)
    calls = L.GROUPED_DECODE_CALLS[0]
    run(long_ids, True)  # captures with the grouped core
    assert L.GROUPED_DECODE_CALLS[0] > calls
    calls = L.GROUPED_DECODE_CALLS[0]
    captures = G.stats(model)["captures"]
    graph = run(short_ids, True)  # replays the same key with SDPA
    assert G.stats(model)["captures"] == captures  # reused, not re-captured
    assert L.GROUPED_DECODE_CALLS[0] == calls
    assert torch.equal(eager[0], graph[0])
    assert torch.equal(eager[1], graph[1])
