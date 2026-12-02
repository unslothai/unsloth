# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""PPO's generation fallback (no fused scorer, or logits processors besides temperature) keeps only the sampled
token's log-prob per decoding step instead of TRL's (batch, response_length, vocab) score history, with the same
tokens and log-probs as TRL's ``batch_generation`` + ``selective_log_softmax``."""

from __future__ import annotations

import importlib
import os

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
import unsloth  # noqa: F401,E402
from unsloth.models import _fused_rl_logprobs as frl  # noqa: E402

V, EOS = 41, 7


@pytest.fixture(autouse = True)
def _few_threads():
    # Tiny decode steps: a many-core host spends its time in thread wake-ups otherwise.
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))
    yield
    torch.set_num_threads(threads)


def _ppo_module():
    for name in ("trl.trainer.ppo_trainer", "trl.experimental.ppo.ppo_trainer"):
        try:
            module = importlib.import_module(name)
        except Exception:
            continue
        if "class PPOTrainer" in open(module.__file__, encoding = "utf-8").read():
            return module
    pytest.skip(reason = "TRL after 1.12 ships no PPOTrainer, so there is no PPO generation to patch")


def _batch_generation(module):
    batch_generation = getattr(module, "batch_generation", None)
    if batch_generation is None:
        from trl.trainer.utils import batch_generation
    return batch_generation


def _gpt2(dtype = torch.float64):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size = V,
        n_embd = 16,
        n_layer = 1,
        n_head = 2,
        n_positions = 64,
        resid_pdrop = 0.0,
        embd_pdrop = 0.0,
        attn_pdrop = 0.0,
        bos_token_id = 1,
        eos_token_id = EOS,
        pad_token_id = 0,
    )
    model = GPT2LMHeadModel(config).to(dtype).eval()
    with torch.no_grad():
        # Make EOS likely so rows (and chunks) stop at different lengths.
        model.lm_head.weight[EOS] += 0.6 * model.transformer.wte.weight.mean(0)
    return model


def _config(**kwargs):
    from transformers import GenerationConfig

    base = dict(
        max_new_tokens = 12,
        temperature = 0.7 + 1e-7,
        top_k = 0.0,
        top_p = 1.0,
        do_sample = True,
        eos_token_id = EOS,
        pad_token_id = 0,
    )
    base.update(kwargs)
    return GenerationConfig(**base)


QUERIES = torch.tensor([[1, 2, 3, 4], [1, 5, 6, 7], [0, 1, 8, 9], [1, 9, 3, 2], [0, 0, 4, 5]])


def _scores_seen(model):
    """Wrap generate to record the bytes the returned score tuple still holds."""
    seen = []
    original = model.generate

    def generate(*args, **kwargs):
        out = original(*args, **kwargs)
        if getattr(out, "scores", None) is not None:
            seen.append(sum(t.numel() * t.element_size() for t in out.scores))
        return out

    model.generate = generate
    return seen


@pytest.mark.parametrize(
    "extra",
    [{}, {"top_k": 5}, {"top_p": 0.8}, {"repetition_penalty": 1.5, "suppress_tokens": [3, 5]}],
)
@pytest.mark.parametrize("seed", [3, 11])
def test_fallback_keeps_only_sampled_logprobs_matching_trl(extra, seed):
    module = _ppo_module()
    batch_generation = _batch_generation(module)
    model = _gpt2()
    config = _config(**extra)
    torch.manual_seed(seed)
    want, trl_scores = batch_generation(model, QUERIES, 2, 0, config)
    seen = _scores_seen(model)
    torch.manual_seed(seed)
    got, scores = frl.ppo_batch_generation(None, batch_generation, model, QUERIES, 2, 0, config)
    assert isinstance(scores, frl.PPOSampledLogprobs)
    torch.testing.assert_close(got, want, rtol = 0, atol = 0)
    responses = want[:, QUERIES.shape[1] :]
    trl_logprobs = module.selective_log_softmax(trl_scores, responses)
    # Every position, the zero-padded tail of a chunk that stopped early included.
    assert scores.logprobs.shape == responses.shape
    torch.testing.assert_close(scores.logprobs, trl_logprobs, rtol = 0, atol = 0)
    # No score history survives generate: the stock path keeps rows x steps x vocab per chunk.
    assert len(seen) == 3 and sum(seen) == 0
    assert trl_scores.numel() == responses.numel() * V


def test_rows_of_unequal_chunks_are_padded_like_trl():
    module = _ppo_module()
    batch_generation = _batch_generation(module)
    model = _gpt2()
    widths = []
    for seed in range(40):
        torch.manual_seed(seed)
        _, scores = frl.ppo_batch_generation(
            None, batch_generation, model, QUERIES, 2, 0, _config(max_new_tokens = 6)
        )
        torch.manual_seed(seed)
        want, trl_scores = batch_generation(model, QUERIES, 2, 0, _config(max_new_tokens = 6))
        responses = want[:, QUERIES.shape[1] :]
        chunk = [int((r != 0).sum(1).max()) for r in responses.split(2)]
        if len(set(chunk)) > 1:
            widths.append(chunk)
            torch.testing.assert_close(
                scores.logprobs,
                module.selective_log_softmax(trl_scores, responses),
                rtol = 0,
                atol = 0,
            )
            if len(widths) == 3:
                break
    assert widths, "no seed produced chunks of unequal length"


def test_bf16_scores_follow_trl_formula():
    module = _ppo_module()
    batch_generation = _batch_generation(module)
    model = _gpt2(torch.float32)
    torch.manual_seed(5)
    want, trl_scores = batch_generation(model, QUERIES, 3, 0, _config(top_k = 4))
    torch.manual_seed(5)
    got, scores = frl.ppo_batch_generation(
        None, batch_generation, model, QUERIES, 3, 0, _config(top_k = 4)
    )
    torch.testing.assert_close(got, want, rtol = 0, atol = 0)
    responses = want[:, QUERIES.shape[1] :]
    torch.testing.assert_close(
        scores.logprobs, module.selective_log_softmax(trl_scores, responses), rtol = 0, atol = 0
    )
    step = torch.randn(3, V, dtype = torch.bfloat16)
    tokens = torch.tensor([1, 4, 9])
    torch.testing.assert_close(
        frl._select_logprob(step, tokens),
        module.selective_log_softmax(step[:, None], tokens[:, None])[:, 0],
        rtol = 0,
        atol = 0,
    )


@pytest.mark.parametrize(
    "case",
    ["kill_switch", "beams", "num_return_sequences", "no_config"],
)
def test_other_decoding_keeps_trl(case, monkeypatch):
    module = _ppo_module()
    batch_generation = _batch_generation(module)
    model = _gpt2()
    config = _config()
    if case == "kill_switch":
        monkeypatch.setenv("UNSLOTH_PPO_SAMPLED_LOGPROBS", "0")
    elif case == "beams":
        config = _config(do_sample = False, num_beams = 2)
    elif case == "num_return_sequences":
        assert (
            frl._ppo_single_sequence_sampling(model, QUERIES, _config(num_return_sequences = 2))
            is False
        )
        return
    else:
        assert frl._ppo_sampled_generation(model, QUERIES, 2, 0, None) is None
        return
    torch.manual_seed(1)
    want, trl_scores = batch_generation(model, QUERIES, 2, 0, config)
    torch.manual_seed(1)
    got, scores = frl.ppo_batch_generation(None, batch_generation, model, QUERIES, 2, 0, config)
    assert isinstance(scores, torch.Tensor) and scores.dim() == 3
    torch.testing.assert_close(got, want, rtol = 0, atol = 0)
    torch.testing.assert_close(scores, trl_scores, rtol = 0, atol = 0)


def test_recorder_restarts_on_a_redone_decode():
    recorder = frl._SampledScores()
    ids = torch.tensor([[1, 2], [3, 4]])
    for _ in range(2):
        scores = ()
        for step in range(3):
            scores += (torch.randn(2, V),)
            assert not recorder(ids, scores).any()
            assert scores[-1].numel() == 0
    assert len(recorder.steps) == 3
