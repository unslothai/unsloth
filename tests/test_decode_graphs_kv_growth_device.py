# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Graph decode KV growth and non-current-GPU capture. Bitwise equal to eager with the kernels eager runs; padded
batches attend in a kernel of their own (kernels/decode_attention.py), which rounds differently: as close to float32."""

import contextlib

import pytest

import unsloth  # noqa: F401  (must precede transformers)
from unsloth import FastLanguageModel
import torch
from real_accelerator import has_real_cuda
from transformers import AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList
from transformers import StoppingCriteria, StoppingCriteriaList

import unsloth.models._decode_graphs as G
from tests.test_decode_cuda_graphs import same_length

cuda = pytest.mark.skipif(not has_real_cuda(), reason = "CUDA only")
MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
PROMPTS = ["Once upon a time there was", "The capital of France is Paris and"] * 4
# Bitwise batches: no padding with the defaults, or padding with the attention that is masked from Python.
BITWISE = pytest.mark.parametrize(
    "padded", [False, True], ids = ["no padding", "padding, own kernel off"]
)


class _StopAfter(StoppingCriteria):
    def __init__(self, n):
        self.n, self.k = n, 0

    def __call__(self, input_ids, scores, **kwargs):
        self.k += 1
        return torch.full(
            (input_ids.shape[0],), self.k >= self.n, dtype = torch.bool, device = input_ids.device
        )


def _load(device = 0):
    model, tok = FastLanguageModel.from_pretrained(
        MODEL, max_seq_length = 8192, load_in_4bit = False, device_map = {"": device}
    )
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def _bitwise_batch(
    tok,
    padded,
    monkeypatch,
    device = "cuda",
):
    if padded:
        monkeypatch.setattr(G, "PADDED_GRAPH", False)
    enc = tok(PROMPTS, return_tensors = "pt", padding = True).to(device)
    assert bool((enc.attention_mask == 0).any())
    return enc if padded else same_length(enc)


def _run(
    model,
    tok,
    enc,
    graphs,
    monkeypatch,
    max_new,
    stop = None,
    min_new = 0,
):
    monkeypatch.setattr(G, "ENABLED", None)
    monkeypatch.delenv("UNSLOTH_DECODE_CUDA_GRAPHS", raising = False)
    criteria = StoppingCriteriaList([_StopAfter(stop)]) if stop else None

    def gen():
        return model.generate(
            **enc, max_new_tokens = max_new, min_new_tokens = min_new, do_sample = False,
            pad_token_id = tok.pad_token_id, output_logits = True, return_dict_in_generate = True,
            stopping_criteria = criteria,
        )  # fmt: skip

    seen = [0]
    for name in ("alloc_decode_buffers", "resize_decode_buffers"):
        fn = getattr(G, name)

        def spy(
            attn,
            *args,
            _fn = fn,
            **kwargs,
        ):
            out = _fn(attn, *args, **kwargs)
            seen[0] = max(seen[0], attn.paged_attention.shape[0])
            return out

        monkeypatch.setattr(G, name, spy)
    before = dict(G.stats(model))
    if graphs:
        with G.rl_generation():
            out = gen()
    else:
        monkeypatch.setattr(G, "ENABLED", False)
        out = gen()
    rows = seen[0] or None
    after = G.stats(model)
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in ("captures", "replays")}
    G.release(model)
    return out.sequences.cpu(), torch.stack(out.logits).cpu(), rows, delta


@cuda
@BITWISE
def test_early_stop_does_not_hold_max_new_tokens(padded, monkeypatch):
    model, tok = _load()
    enc = _bitwise_batch(tok, padded, monkeypatch)
    ids_e, logits_e, _, _ = _run(model, tok, enc, False, monkeypatch, 32768, stop = 20)
    ids_g, logits_g, rows, delta = _run(model, tok, enc, True, monkeypatch, 32768, stop = 20)
    assert torch.equal(ids_e, ids_g) and torch.equal(logits_e, logits_g)
    assert delta["replays"] > 0, delta
    assert rows is not None and rows <= 1024, rows


@cuda
@BITWISE
def test_long_rollout_grows_and_stays_bitwise(padded, monkeypatch):
    model, tok = _load()
    enc = _bitwise_batch(tok, padded, monkeypatch)
    new = 1500
    ids_e, logits_e, _, _ = _run(model, tok, enc, False, monkeypatch, new, min_new = new)
    ids_g, logits_g, _, delta = _run(model, tok, enc, True, monkeypatch, new, min_new = new)
    assert torch.equal(ids_e, ids_g) and torch.equal(logits_e, logits_g)
    assert 2 <= delta["captures"] <= 4, delta
    assert delta["replays"] >= new - 10, delta


@cuda
def test_prealloc_kill_switch(monkeypatch):
    model, tok = _load()
    enc = tok(PROMPTS, return_tensors = "pt", padding = True).to("cuda")
    monkeypatch.setattr(G, "PREALLOC", True)
    _, _, rows, _ = _run(model, tok, enc, True, monkeypatch, 4096, stop = 5)
    assert rows >= 4096, rows


@cuda
def test_eager_growth_does_not_replay_a_retained_graph(monkeypatch):
    model, tok = _load()
    enc = tok(PROMPTS[:1], return_tensors = "pt").to("cuda")
    monkeypatch.setattr(G, "ENABLED", True)
    monkeypatch.setattr(G, "PREALLOC", True)
    try:
        model.generate(
            **enc,
            max_new_tokens = 4096,
            min_new_tokens = 8,
            do_sample = False,
            pad_token_id = tok.pad_token_id,
            stopping_criteria = StoppingCriteriaList([_StopAfter(8)]),
            return_dict_in_generate = False,
        )
        state = G._state(model)
        assert state.captures > 0 and state.replays > 0, G.stats(model)
        assert len(state.graphs) == 1, G.stats(model)
        prime_key = next(iter(state.graphs))
        attn = model.model.layers[0].self_attn
        prime_cache = attn.paged_attention
        prime_capacity = prime_cache.shape[0]
        assert prime_capacity >= 4096

        monkeypatch.setattr(G, "ENABLED", False)
        eager = model.generate(
            **enc,
            max_new_tokens = 600,
            min_new_tokens = 600,
            do_sample = False,
            pad_token_id = tok.pad_token_id,
            return_dict_in_generate = True,
        )
        past = eager.past_key_values
        seq_len = past.get_seq_length() if hasattr(past, "get_seq_length") else past[0][0].shape[-2]
        assert seq_len >= 600
        assert attn.paged_attention is not prime_cache
        assert attn.paged_attention.shape[0] > enc["input_ids"].shape[-1] + 513
        assert prime_capacity > attn.paged_attention.shape[0]
        assert prime_key in state.graphs
        ids = eager.sequences[:, -1:]
        positions = torch.full_like(ids, seq_len)
        autocast_enabled, autocast_dtype = prime_key[2]
        with (
            torch.no_grad(),
            torch.inference_mode(prime_key[3]),
            torch.autocast("cuda", enabled = autocast_enabled, dtype = autocast_dtype),
        ):
            assert (
                ids.shape[0],
                ids.device,
                G._autocast_state(),
                torch.is_inference_mode_enabled(),
            ) == prime_key[:4]
            # The next slot is outside the valid past and must be overwritten before attention.
            for layer in model.model.layers:
                layer.self_attn.paged_attention[seq_len].fill_(float("nan"))
            monkeypatch.setattr(G, "ENABLED", True)
            calls = []
            decode_step = G.decode_step

            def observed_decode_step(*args, **kwargs):
                calls.append(True)
                return decode_step(*args, **kwargs)

            monkeypatch.setattr(G, "decode_step", observed_decode_step)
            actual = model(
                input_ids = ids,
                past_key_values = past,
                position_ids = positions,
                use_cache = True,
                return_dict = True,
            ).logits.clone()
            monkeypatch.setattr(G, "ENABLED", False)
            expected = model(
                input_ids = ids,
                past_key_values = past,
                position_ids = positions,
                use_cache = True,
                return_dict = True,
            ).logits
            assert calls
            assert torch.isfinite(expected).all()
            assert torch.equal(actual, expected)
    finally:
        G.release(model)


class _Force(LogitsProcessor):
    """Draws the given tokens, and keeps the error of every step's logits against the reference."""

    def __init__(self, tokens, reference):
        self.tokens, self.reference, self.errors = tokens, reference, []

    def __call__(self, input_ids, scores):
        t = len(self.errors)
        want = self.reference[:, t]
        self.errors.append((scores.float() - want).norm(dim = -1) / want.norm(dim = -1))
        return torch.full_like(scores, float("-inf")).scatter_(1, self.tokens[:, t : t + 1], 0.0)


@cuda
def test_padded_long_rollout_is_as_close_to_float32_as_without_graphs(monkeypatch):
    """The padded kernel across two growths of the cache: a replay that lost the padding or the length would drift."""
    model, tok = _load()
    enc = tok(PROMPTS[:2], return_tensors = "pt", padding = True).to("cuda")
    assert bool((enc.attention_mask == 0).any())
    new, prompt = 1200, enc.input_ids.shape[1]
    tokens = torch.randint(10, 1000, (2, new), generator = torch.Generator().manual_seed(0)).cuda()
    exact = AutoModelForCausalLM.from_pretrained(MODEL, dtype = torch.float32).cuda().eval()
    with torch.no_grad():
        mask = torch.cat([enc.attention_mask, torch.ones_like(tokens)], 1)
        reference = exact(
            input_ids = torch.cat([enc.input_ids, tokens], 1), attention_mask = mask,
            position_ids = (mask.cumsum(-1) - 1).clamp(min = 0), use_cache = False,
        ).logits[:, prompt - 1 : -1].float()  # fmt: skip

    def errors(graphs):
        monkeypatch.delenv("UNSLOTH_DECODE_CUDA_GRAPHS", raising = False)
        monkeypatch.setattr(G, "ENABLED", None if graphs else False)
        force = _Force(tokens, reference)
        before = dict(G.stats(model))
        with G.rl_generation() if graphs else contextlib.nullcontext():
            model.generate(
                **enc, max_new_tokens = new, do_sample = False,
                pad_token_id = tok.pad_token_id, logits_processor = LogitsProcessorList([force]),
            )  # fmt: skip
        after = G.stats(model)
        G.release(model)
        return torch.stack(force.errors, 1), {
            k: after.get(k, 0) - before.get(k, 0) for k in ("captures", "replays")
        }, after.get("padded_off")  # fmt: skip

    eager, delta, _ = errors(False)
    assert delta["replays"] == 0, delta
    graph, delta, padded_off = errors(True)
    assert (
        padded_off is None and 2 <= delta["captures"] <= 4 and delta["replays"] >= new - 10
    ), delta
    # By position: the cache grows after about 512 and 1024 new tokens.
    for start in range(0, new, 200):
        ours, plain = (float(x[:, start : start + 200].mean()) for x in (graph, eager))
        assert ours < 1.5 * plain + 1e-4, (start, ours, plain)


@pytest.mark.skipif(
    not has_real_cuda() or torch.cuda.device_count() < 2, reason = "needs 2 CUDA GPUs"
)
@BITWISE
def test_model_on_a_non_current_gpu_replays(padded, monkeypatch):
    torch.cuda.set_device(0)
    model, tok = _load(device = 1)
    enc = _bitwise_batch(tok, padded, monkeypatch, "cuda:1")
    assert torch.cuda.current_device() == 0
    ids_e, logits_e, _, _ = _run(model, tok, enc, False, monkeypatch, 48, min_new = 48)
    ids_g, logits_g, _, delta = _run(model, tok, enc, True, monkeypatch, 48, min_new = 48)
    assert torch.cuda.current_device() == 0
    assert G._state(model).disabled is None, G._state(model).disabled
    assert delta["captures"] >= 1 and delta["replays"] > 0, delta
    assert torch.equal(ids_e, ids_g) and torch.equal(logits_e, logits_g)
