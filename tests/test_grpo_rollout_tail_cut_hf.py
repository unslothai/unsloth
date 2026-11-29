# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Opt-in GRPO rollout tail cut on the non-vLLM graphed decode loop (UNSLOTH_ROLLOUT_TAIL_CUT with
fast_inference = False), on the host through test_generic_decode_graphs' stand-in graphs: the call ends at the
step the rule first holds, every row keeps the tokens it sampled without the cut, cut rows are reported as
truncated, and nothing changes outside a tail cut scope."""

import contextlib
import os
import sys
import types

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)

import unsloth.models._decode_row_compaction as R
from unsloth.models import _rollout_tail_cut as tc
from unsloth.models import rl_replacements, vision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_generic_decode_graphs import _ids, host, llama  # noqa: E402,F401
import unsloth.models._generic_decode_graphs as GG  # noqa: E402

GROUP = 8
PROMPTS = 4
ROWS = GROUP * PROMPTS
NEW = 24
K_MIN, MAX_FRAC, MIN_TOKENS = 2, 0.25, 4


def test_imports_this_tree():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(tc.__file__).startswith(here)
    assert os.path.abspath(R.__file__).startswith(here)


def _fresh(model):
    model.__dict__.pop(GG._ATTR, None)


def _grouped_ids(model):
    ids, mask = _ids(model, PROMPTS, pad = 0)
    return ids.repeat_interleave(GROUP, 0), mask.repeat_interleave(GROUP, 0)


def _kwargs(ids, mask, eos):
    return dict(
        input_ids = ids,
        attention_mask = mask,
        max_new_tokens = NEW,
        do_sample = True,
        temperature = 1.5,
        top_k = 0,
        cache_implementation = "static",
        pad_token_id = 0,
        eos_token_id = eos,
        disable_compile = True,
    )


@contextlib.contextmanager
def _scope(scope):
    if scope is None:
        yield
        return
    tc._HF_ACTIVE.append(scope)
    try:
        yield
    finally:
        tc._HF_ACTIVE.remove(scope)


def _run(
    model,
    kwargs,
    scope = None,
    graphs = True,
):
    _fresh(model)
    steps = vision._GraphDecodeSteps(model, kwargs) if graphs else contextlib.nullcontext()
    torch.manual_seed(7)
    with torch.inference_mode(), _scope(scope), steps:
        out = model.generate(**kwargs)
    return out, getattr(steps, "rows", None)


def _first_eos(out, prompt, eos):
    gen = out[:, prompt:]
    hits = torch.isin(gen, torch.tensor(eos))
    # Generated tokens up to and including the EOS (NEW + 1: never finished).
    return torch.where(
        hits.any(1), hits.float().argmax(1) + 1, torch.full((gen.shape[0],), NEW + 1)
    )


def _expected_cut_step(first):
    """The first generated length at which the rule holds, from the uncut rollout's finish steps."""
    for t in range(1, NEW + 1):
        done = first <= t
        running = ~done
        n = int(running.sum())
        if t < MIN_TOKENS or n == 0 or n > int(MAX_FRAC * ROWS):
            continue
        groups = done.view(-1, GROUP).sum(1)
        if bool((running.view(-1, GROUP).any(1) & (groups < K_MIN)).any()):
            continue
        return t, running
    return None, None


@pytest.fixture
def rollout(host, llama):
    ids, mask = _grouped_ids(llama)
    probe, _ = _run(llama, _kwargs(ids, mask, None), graphs = False)
    gen = probe[:, ids.shape[1] :]
    # EOS ids that stop most rows early and leave a few long rows, spread over the groups.
    eos = sorted({int(gen[r, 1 + (r * 3) % 6]) for r in range(ROWS) if r % GROUP not in (0, 5)})
    kwargs = _kwargs(ids, mask, eos)
    full, _ = _run(llama, kwargs)
    first = _first_eos(full, ids.shape[1], eos)
    cut_at, running = _expected_cut_step(first)
    assert cut_at is not None and cut_at < int(first.max().clamp(max = NEW)), first
    return dict(
        ids = ids, kwargs = kwargs, full = full, first = first, cut_at = cut_at, running = running, eos = eos
    )


def test_cut_ends_the_call_and_keeps_every_sampled_token(host, llama, rollout):
    prompt = rollout["ids"].shape[1]
    scope = tc.HFTailCut(GROUP, K_MIN, MAX_FRAC, MIN_TOKENS)
    before = R.STATS["tail cut rows"]
    out, rows = _run(llama, rollout["kwargs"], scope)
    cut_at, running = rollout["cut_at"], rollout["running"]
    # The call stops at the step the rule first holds; every token before it is the uncut rollout's.
    assert out.shape[1] == prompt + cut_at, (out.shape, cut_at)
    assert torch.equal(out, rollout["full"][:, : prompt + cut_at])
    cut_rows = sorted(i for i, _ in scope.cut_rows)
    assert cut_rows == torch.nonzero(running).flatten().tolist()
    assert scope.num_cut == len(cut_rows) and scope.num_rows == ROWS and scope.calls == 1
    assert R.STATS["tail cut rows"] - before == len(cut_rows)
    for index, tokens in scope.cut_rows:
        assert tokens == tuple(out[index, prompt:].tolist())
    assert rows.done is None and rows.cache is None


def test_no_scope_and_eager_decode_are_unchanged(host, llama, rollout):
    out, rows = _run(llama, rollout["kwargs"])
    assert torch.equal(out, rollout["full"]) and rows.tail is None
    # Eager decode never consults the scope.
    scope = tc.HFTailCut(GROUP, K_MIN, MAX_FRAC, MIN_TOKENS)
    eager, _ = _run(llama, rollout["kwargs"], scope, graphs = False)
    assert scope.num_rows == 0 and scope.num_cut == 0
    assert torch.equal(eager, rollout["full"])


@pytest.mark.parametrize(
    "k_min, max_frac, min_tokens",
    [(GROUP, MAX_FRAC, MIN_TOKENS), (K_MIN, 0.01, MIN_TOKENS), (K_MIN, MAX_FRAC, NEW + 1)],
)
def test_no_cut_outside_the_limits(host, llama, rollout, k_min, max_frac, min_tokens):
    scope = tc.HFTailCut(GROUP, k_min, max_frac, min_tokens)
    out, _ = _run(llama, rollout["kwargs"], scope)
    assert scope.num_cut == 0 and torch.equal(out, rollout["full"])


def test_no_cut_when_groups_do_not_share_a_prompt(host, llama, rollout):
    kwargs = dict(rollout["kwargs"])
    ids = kwargs["input_ids"].clone()
    ids[1, -1] = ids[1, -1] + 1  # row 1 no longer matches its group's prompt
    kwargs["input_ids"] = ids
    scope = tc.HFTailCut(GROUP, K_MIN, MAX_FRAC, MIN_TOKENS)
    _run(llama, kwargs, scope)
    assert scope.num_cut == 0 and scope.num_rows == ROWS


def test_kill_switch_of_row_compaction_also_stops_the_cut(host, llama, rollout, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DECODE_COMPACT_ROWS", "0")
    scope = tc.HFTailCut(GROUP, K_MIN, MAX_FRAC, MIN_TOKENS)
    out, rows = _run(llama, rollout["kwargs"], scope)
    assert rows.refusal == "disabled" and scope.num_cut == 0
    assert torch.equal(out, rollout["full"])


def test_cut_rows_count_as_truncated(host, llama, rollout):
    """TRL's completion lists (up to the first EOS) of the cut call: cut rows are truncated, the rest as before."""
    prompt = rollout["ids"].shape[1]
    scope = tc.HFTailCut(GROUP, K_MIN, MAX_FRAC, MIN_TOKENS)
    out, _ = _run(llama, rollout["kwargs"], scope)
    eos = set(rollout["eos"])
    completions = []
    for row in out[:, prompt:].tolist():
        end = next((i + 1 for i, t in enumerate(row) if t in eos), len(row))
        completions.append(row[:end])
    trainer = types.SimpleNamespace(
        max_completion_length = NEW, use_vllm = False, _unsloth_tail_cut_rows = scope.cut_rows
    )
    flags = rl_replacements._unsloth_grpo_is_truncated(trainer, completions, None, eos | {0})
    expected = rollout["running"].tolist()
    assert flags == expected and any(expected)
    # Without the cut record the same rows would not count as truncated (shorter than the limit, no EOS).
    trainer._unsloth_tail_cut_rows = None
    assert (
        rl_replacements._unsloth_grpo_is_truncated(trainer, completions, None, eos | {0})
        == [False] * ROWS
    )


def _trainer(**kw):
    model = types.SimpleNamespace(training = True)
    base = dict(
        use_vllm = False,
        mask_truncated_completions = True,
        num_generations = GROUP,
        model = model,
        tools = None,
        rollout_func = None,
        accelerator = None,
        args = None,
        _metrics = {"train": {}},
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_scope_without_vllm_installs_and_removes(monkeypatch):
    import collections

    monkeypatch.setenv("UNSLOTH_ROLLOUT_TAIL_CUT", str(K_MIN))
    monkeypatch.setattr(tc, "_masking_site_patched", lambda cls: True)
    trainer = _trainer(_metrics = {"train": collections.defaultdict(list)})
    assert tc.hf_tail_cut_for_call() is None
    with tc.rollout_tail_cut_scope(trainer):
        call = tc.hf_tail_cut_for_call()
        assert call is not None and call.scope.k_min == K_MIN and call.scope.group_size == GROUP
        assert trainer._unsloth_tail_cut_rows is call.scope.cut_rows
        call.scope.num_rows, call.scope.num_cut = 32, 4
    assert tc.hf_tail_cut_for_call() is None and tc._HF_ACTIVE == []
    assert trainer._metrics["train"]["completions/tail_cut_ratio"] == [0.125]


@pytest.mark.parametrize(
    "kw",
    [
        dict(mask_truncated_completions = False),
        dict(tools = [print]),
        dict(model = types.SimpleNamespace(training = False)),
    ],
)
def test_scope_without_vllm_refuses(monkeypatch, kw):
    monkeypatch.setenv("UNSLOTH_ROLLOUT_TAIL_CUT", str(K_MIN))
    monkeypatch.setattr(tc, "_masking_site_patched", lambda cls: True)
    trainer = _trainer(**kw)
    with tc.rollout_tail_cut_scope(trainer):
        assert tc.hf_tail_cut_for_call() is None
    assert tc._HF_ACTIVE == []


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("UNSLOTH_ROLLOUT_TAIL_CUT", raising = False)
    trainer = _trainer()
    with tc.rollout_tail_cut_scope(trainer):
        assert tc.hf_tail_cut_for_call() is None
    assert trainer._unsloth_tail_cut_rows is None
