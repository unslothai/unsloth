# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from unsloth_cli._shared_prompts import _groups, _plan, share_prompts

VOCAB, HIDDEN = 64, 32


class _Model(torch.nn.Module):
    """Has the tuple cache of Unsloth's fast models."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.embed = torch.nn.Embedding(VOCAB, HIDDEN)
        self.head = torch.nn.Linear(HIDDEN, VOCAB)
        self.shapes = []

    def forward(
        self,
        input_ids,
        past_key_values = None,
        use_cache = False,
        logits_to_keep = 0,
    ):
        self.shapes.append(tuple(input_ids.shape))
        states = self.embed(input_ids)[:, None]
        if past_key_values is not None:
            assert input_ids.shape[1] > 1, "a single token is a generation step"
            states = torch.cat([past_key_values[0][0], states], dim = 2)
        mean = states.cumsum(2) / torch.arange(1, states.shape[2] + 1)[:, None]
        hidden = mean[:, 0, -input_ids.shape[1] :]
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        cache = ((states, states),) if use_cache else None
        return SimpleNamespace(logits = self.head(hidden[:, keep]), past_key_values = cache)


class _PlainLM:
    """Stands in for lm-eval's HFLM, and scores one row at a time."""

    backend = "causal"
    device = "cpu"
    max_length = 300
    max_batch_size = 64

    def __init__(
        self,
        model,
        batch_size = 8,
    ):
        self.model, self.batch_size, self.plain_runs = model, batch_size, 0

    def _model_call(self, inps):
        with torch.no_grad():
            return self.model(inps).logits

    def _loglikelihood_tokens(
        self,
        requests,
        disable_tqdm = False,
        override_bs = None,
    ):
        self.plain_runs += 1
        answers = []
        for _, context, continuation in requests:
            row = (context + continuation)[-(self.max_length + 1) :][:-1]
            logits = self._model_call(torch.tensor([row]))[0, -len(continuation) :]
            tokens = torch.tensor(continuation)
            total = logits.log_softmax(-1).gather(1, tokens[:, None]).sum().item()
            answers.append((total, bool((logits.argmax(-1) == tokens).all())))
        return answers


def _requests(model):
    rng = random.Random(0)

    def text(n):
        return [rng.randrange(VOCAB) for _ in range(n)]

    requests = []
    examples = text(200)
    for question in range(12):  # MMLU: the same examples, then a question
        context = examples + text(rng.randint(1, 40))
        requests += [((f"question {question}", str(n)), context, [n]) for n in range(4)]
    for length in (262, 270, 255, 280):  # ARC: long answers
        question = text(length)
        requests += [((f"answer {n}", ""), question, text(n)) for n in (1, 5, 12, 25, 3)]
    requests += [((f"alone {n}", ""), text(n), text(3)) for n in (1, 30, 200, 400)]
    # covers both values of the greedy flag
    for _, context, continuation in requests[::3]:
        with torch.no_grad():
            row = torch.tensor([(context + continuation)[-300:]])
            continuation[-1] = model(row[:, :-1]).logits[0, -1].argmax().item()
    rng.shuffle(requests)
    return requests


def _assert_same(got, expected):
    assert [flag for _, flag in got] == [flag for _, flag in expected]
    assert len({flag for _, flag in expected}) == 2
    assert [score for score, _ in got] == pytest.approx([score for score, _ in expected], abs = 1e-3)


@pytest.mark.parametrize("batch_size", [1, 8, "auto"])
def test_scores_match_lm_eval_and_shared_text_runs_once(batch_size):
    model = _Model()
    requests = _requests(model)
    expected = _PlainLM(model)._loglikelihood_tokens(requests)
    model.shapes.clear()
    lm = share_prompts(_PlainLM)(model, batch_size)
    _assert_same(lm._loglikelihood_tokens(requests), expected)
    assert lm.plain_runs == 0
    most_rows = 64 if batch_size == "auto" else batch_size
    assert max(rows for rows, _ in model.shapes) <= most_rows
    in_full = {tuple(context + continuation[:-1])[-300:] for _, context, continuation in requests}
    assert sum(rows * width for rows, width in model.shapes) < 0.7 * sum(map(len, in_full))


def test_transformers_cache():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size = VOCAB,
        hidden_size = HIDDEN,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 512,
    )
    model = transformers.LlamaForCausalLM(config).eval()
    requests = _requests(model)
    lm = share_prompts(_PlainLM)(model)
    got = lm._loglikelihood_tokens(requests)
    assert lm.plain_runs == 0
    _assert_same(got, _PlainLM(model)._loglikelihood_tokens(requests))


class _IgnoresCache(_Model):
    def forward(
        self,
        input_ids,
        past_key_values = None,
        **kwargs,
    ):
        return super().forward(input_ids, **kwargs)


class _IgnoresSelection(_Model):
    def forward(
        self,
        input_ids,
        logits_to_keep = 0,
        **kwargs,
    ):
        return super().forward(input_ids, **kwargs)


class _TakesNoCache(_Model):
    def forward(self, input_ids):
        return super().forward(input_ids)


@pytest.mark.parametrize(
    "model_cls, reason",
    [
        (_IgnoresCache, "logit drift"),
        (_IgnoresSelection, "unexpected logits shape"),
        (_TakesNoCache, "TypeError"),
    ],
)
def test_models_that_cannot_share_use_lm_eval(model_cls, reason):
    model = model_cls()
    requests = _requests(model)
    lm = share_prompts(_PlainLM)(model)
    notes = []
    lm._on_sharing_fallback = notes.append
    got = lm._loglikelihood_tokens(requests)
    assert lm.plain_runs == 1
    _assert_same(got, _PlainLM(model)._loglikelihood_tokens(requests))
    model.shapes.clear()
    lm._loglikelihood_tokens(requests)
    assert len(model.shapes) == len(requests), "the second task must not try to share again"
    assert len(notes) == 1 and reason in notes[0]


def test_ignored_positions_are_noticed_after_the_self_check():
    # the first batch reads every position, so only the second one shows it
    model = _IgnoresSelection()
    rng = random.Random(0)
    requests = []
    for shared, own in ((250, 2), (200, 30)):
        start = [rng.randrange(VOCAB) for _ in range(shared)]
        for n in range(8):
            requests.append((("", ""), start + [rng.randrange(VOCAB) for _ in range(own)], [n]))
    lm = share_prompts(_PlainLM)(model)
    got = lm._loglikelihood_tokens(requests)
    assert lm.plain_runs == 1
    assert got == _PlainLM(model)._loglikelihood_tokens(requests)


class _RoundsOnePlaceBadly(_Model):
    """Only the self-check reads the first place after a shared text."""

    def forward(
        self,
        input_ids,
        past_key_values = None,
        use_cache = False,
        logits_to_keep = 0,
    ):
        output = super().forward(input_ids, past_key_values, use_cache, logits_to_keep)
        if past_key_values is not None and logits_to_keep[0] == 0:
            output.logits[0, 0] *= -1
        return output


def test_one_badly_rounded_place_does_not_stop_sharing():
    model = _RoundsOnePlaceBadly()
    requests = _requests(model)
    lm = share_prompts(_PlainLM)(model)
    got = lm._loglikelihood_tokens(requests)
    assert lm.plain_runs == 0
    _assert_same(got, _PlainLM(model)._loglikelihood_tokens(requests))


@pytest.mark.parametrize("batch_size, plain_runs", [("auto", 0), (64, 1)])
def test_out_of_memory_shrinks_auto_batches(batch_size, plain_runs):
    class _SmallGPU(_Model):
        def forward(self, input_ids, **kwargs):
            if input_ids.shape[0] > 3:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return super().forward(input_ids, **kwargs)

    model = _SmallGPU()
    requests = _requests(model)
    lm = share_prompts(_PlainLM)(model, batch_size)
    notes = []
    lm._on_sharing_fallback = notes.append
    got = lm._loglikelihood_tokens(requests)
    assert lm.plain_runs == plain_runs
    assert len(notes) == plain_runs
    _assert_same(got, _PlainLM(model)._loglikelihood_tokens(requests))


def test_other_scoring_stays_with_lm_eval():
    model = _Model()
    requests = _requests(model)
    lm = share_prompts(_PlainLM)(model)
    lm._loglikelihood_tokens(requests, override_bs = 4)
    assert lm.plain_runs == 1
    lm.backend = "seq2seq"
    lm._loglikelihood_tokens(requests)
    assert lm.plain_runs == 2


@pytest.mark.parametrize(
    "links, groups",
    [
        ([], []),
        ([800] * 9, [(800, 0, 10)]),
        ([800] * 9 + [12] + [700] * 9, [(800, 0, 10), (700, 10, 20)]),
        ([5, 600, 640, 610, 3, 900, 900], [(600, 1, 5), (900, 5, 8)]),
        # a longer shared start for a few rows is not worth a group of its own
        ([800, 820, 800, 830], [(800, 0, 5)]),
    ],
)
def test_groups(links, groups):
    assert _groups(links) == groups


def _question(rng, length, answers):
    context = tuple(rng.randrange(1000) for _ in range(length))
    return {context + (answer, 7): [(0, [7])] for answer in range(answers)}


def test_plan_fills_batches_with_questions_of_similar_length():
    rng = random.Random(0)
    rows = {}
    for length in range(300, 316):
        rows.update(_question(rng, length, 4))
    ((shared, texts),) = _plan(rows, 64)
    assert shared == 300 and sorted(texts) == sorted(rows)
    # the long questions would have too much left to run
    rows.update(_question(rng, 1500, 4))
    assert [shared for shared, _ in _plan(rows, 128)] == [1500, 300]


def test_plan_runs_rows_in_full_when_sharing_saves_little():
    rows = _question(random.Random(0), 200, 4)
    assert _plan(rows, 64) == [(0, list(rows))]


@pytest.mark.parametrize("most_rows", [1, 3, 64])
def test_plan_covers_every_row_once(most_rows):
    rng = random.Random(most_rows)
    rows = {}
    for _ in range(40):
        rows.update(_question(rng, rng.choice([2, 30, 400, 420, 900]), rng.randint(1, 9)))
    batches = _plan(rows, most_rows)
    assert sorted(text for _, texts in batches for text in texts) == sorted(rows)
    assert all(len(texts) <= most_rows for _, texts in batches)
    assert all(shared <= len(text) - 2 for shared, texts in batches for text in texts)
    assert any(shared for shared, _ in batches)
