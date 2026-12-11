# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""CPU checks for length-sorted reward-model scoring (unsloth/models/_reward_model_batching.py)."""

import importlib.util
import os

import pytest
import torch

transformers = pytest.importorskip("transformers")

_PATH = os.path.join(
    os.path.dirname(__file__), os.pardir, "unsloth", "models", "_reward_model_batching.py"
)
_spec = importlib.util.spec_from_file_location("_reward_model_batching", _PATH)
rmb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rmb)


def _tiny_rm(dtype = torch.float64, pad = 0):
    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 128,
        num_labels = 1,
        pad_token_id = pad,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return transformers.LlamaForSequenceClassification(config).to(dtype).eval()


def _batch(
    lengths,
    width = None,
    pad = 0,
    left = False,
):
    width = width or max(lengths)
    g = torch.Generator().manual_seed(1)
    ids = torch.full((len(lengths), width), pad)
    mask = torch.zeros(len(lengths), width, dtype = torch.long)
    for i, n in enumerate(lengths):
        cols = slice(width - n, width) if left else slice(0, n)
        ids[i, cols] = torch.randint(1, 64, (n,), generator = g)
        mask[i, cols] = 1
    return ids, mask


LENGTHS = [37, 5, 64, 12, 64, 1, 50, 23, 9, 41]


@pytest.mark.parametrize("budget", [64, 100, 256, 10_000])
def test_scores_match_one_padded_batch(budget):
    model = _tiny_rm()
    ids, mask = _batch(LENGTHS)
    with torch.inference_mode():
        want = model(input_ids = ids, attention_mask = mask).logits
        before = dict(rmb.COUNTS)
        got = rmb.length_sorted_forward(model.forward, budget)(input_ids = ids, attention_mask = mask)
    assert got.logits.shape == want.shape and got.logits.dtype == want.dtype
    torch.testing.assert_close(got.logits, want, rtol = 1e-10, atol = 1e-10)
    # Each row scored alone also matches: the trimmed columns were padding only.
    with torch.inference_mode():
        alone = torch.cat(
            [
                model(input_ids = ids[i : i + 1, :n], attention_mask = mask[i : i + 1, :n]).logits
                for i, n in enumerate(LENGTHS)
            ]
        )
    torch.testing.assert_close(got.logits, alone, rtol = 1e-10, atol = 1e-10)
    if ids.numel() > budget:
        assert rmb.COUNTS["batches"] == before["batches"] + 1
        assert rmb.COUNTS["chunks"] > before["chunks"]


def test_micro_batches_respect_the_budget():
    lengths = [37, 5, 64, 12, 64, 1, 50, 23, 9, 41]
    chunks = list(rmb._chunks(lengths, 128))
    assert sorted(i for c in chunks for i in c) == list(range(len(lengths)))
    for c in chunks:
        assert len(c) == 1 or len(c) * max(lengths[i] for i in c) <= 128
        assert lengths[c[0]] == max(lengths[i] for i in c)


def test_passes_through_when_it_cannot_or_need_not_split():
    model = _tiny_rm()
    calls = []

    def forward(*args, **kwargs):
        calls.append(kwargs["input_ids"].shape)
        return model.forward(*args, **kwargs)

    wrapped = rmb.length_sorted_forward(forward, 64)
    ids, mask = _batch(LENGTHS)
    left_ids, left_mask = _batch(LENGTHS, left = True)
    with torch.inference_mode():
        wrapped(input_ids = left_ids, attention_mask = left_mask)  # left padding
        wrapped(input_ids = ids[:1, :37], attention_mask = mask[:1, :37])  # within the budget
        wrapped(input_ids = ids, attention_mask = mask, output_hidden_states = True)  # unknown argument
    wrapped(
        input_ids = ids, attention_mask = mask
    )  # grad enabled: training a reward model, not scoring
    assert calls == [left_ids.shape, (1, 37), ids.shape, ids.shape]
    with torch.inference_mode():
        off = rmb.length_sorted_forward(forward, 0)
        off(input_ids = ids, attention_mask = mask)
    assert calls[-1] == ids.shape


def _full_batch(rows, width):
    g = torch.Generator().manual_seed(2)
    return torch.randint(1, 64, (rows, width), generator = g), torch.ones(
        rows, width, dtype = torch.long
    )


def _recording(model):
    calls = []

    def forward(*args, **kwargs):
        calls.append(tuple(kwargs["input_ids"].shape))
        return model.forward(*args, **kwargs)

    return forward, calls


def test_unpadded_batch_keeps_one_forward_under_the_default_budget(monkeypatch):
    # Default heuristic (no argument, variable unset or invalid): nothing to trim, so one forward as TRL runs it.
    model = _tiny_rm()
    ids, mask = _full_batch(160, 64)  # 10240 tokens > the 8192 default
    for env in (None, "not-a-number"):
        if env is None:
            monkeypatch.delenv("UNSLOTH_REWARD_MODEL_BATCH_TOKENS", raising = False)
        else:
            monkeypatch.setenv("UNSLOTH_REWARD_MODEL_BATCH_TOKENS", env)
        forward, calls = _recording(model)
        with torch.inference_mode():
            rmb.length_sorted_forward(forward)(input_ids = ids, attention_mask = mask)
        assert calls == [(160, 64)]


@pytest.mark.parametrize("source", ["argument", "environment"])
def test_unpadded_batch_honours_an_explicit_budget(monkeypatch, source):
    model = _tiny_rm()
    ids, mask = _full_batch(8, 37)
    monkeypatch.delenv("UNSLOTH_REWARD_MODEL_BATCH_TOKENS", raising = False)
    if source == "environment":
        monkeypatch.setenv("UNSLOTH_REWARD_MODEL_BATCH_TOKENS", "80")
    budget = 80 if source == "argument" else None
    forward, calls = _recording(model)
    with torch.inference_mode():
        want = model(input_ids = ids, attention_mask = mask).logits
        got = rmb.length_sorted_forward(forward, budget)(input_ids = ids, attention_mask = mask)
    # Rows are split, never trimmed: each forward keeps the full width and stays within the budget.
    assert calls == [(2, 37)] * 4
    torch.testing.assert_close(got.logits, want, rtol = 1e-10, atol = 1e-10)
    # Already within the budget: still one forward.
    calls.clear()
    with torch.inference_mode():
        rmb.length_sorted_forward(forward, budget)(input_ids = ids[:2], attention_mask = mask[:2])
    assert calls == [(2, 37)]


def test_unpadded_row_over_an_explicit_budget_runs_alone():
    model = _tiny_rm()
    ids, mask = _full_batch(3, 50)
    forward, calls = _recording(model)
    with torch.inference_mode():
        want = model(input_ids = ids, attention_mask = mask).logits
        got = rmb.length_sorted_forward(forward, 40)(input_ids = ids, attention_mask = mask)
    assert calls == [(1, 50)] * 3
    torch.testing.assert_close(got.logits, want, rtol = 1e-10, atol = 1e-10)


def test_bf16_error_no_worse_than_the_padded_batch():
    # Against an fp64 oracle, sorted micro-batches carry bf16 rounding only (no masked padding columns).
    oracle = _tiny_rm(torch.float64)
    model = _tiny_rm(torch.bfloat16)
    ids, mask = _batch(LENGTHS)
    with torch.inference_mode():
        ref = oracle(input_ids = ids, attention_mask = mask).logits
        padded = model(input_ids = ids, attention_mask = mask).logits.double()
        sorted_ = rmb.length_sorted_forward(model.forward, 64)(
            input_ids = ids, attention_mask = mask
        ).logits.double()
    err_padded = (padded - ref).abs().max().item()
    err_sorted = (sorted_ - ref).abs().max().item()
    assert err_sorted <= max(2 * err_padded, 1e-2), (err_sorted, err_padded)


def test_wrap_reward_models_wraps_modules_once(monkeypatch):
    model = _tiny_rm()
    trainer = type("T", (), {})()
    trainer.reward_funcs = [model, lambda completions, **k: [0.0] * len(completions)]
    assert rmb.wrap_reward_models(trainer) == 1
    assert rmb.wrap_reward_models(trainer) == 0
    assert getattr(model.forward, "_unsloth_length_sorted_forward", False)
    ids, mask = _batch(LENGTHS)
    with torch.inference_mode():
        got = model(input_ids = ids, attention_mask = mask).logits  # through nn.Module.__call__
    with torch.inference_mode():
        want = type(model).forward(model, input_ids = ids, attention_mask = mask).logits
    torch.testing.assert_close(got, want, rtol = 1e-10, atol = 1e-10)
    monkeypatch.setenv("UNSLOTH_REWARD_MODEL_BATCH_TOKENS", "0")
    other = _tiny_rm()
    trainer.reward_funcs = [other]
    assert rmb.wrap_reward_models(trainer) == 0


def test_collective_reward_model_forwards_are_not_split(monkeypatch):
    # Sharded reward models (FSDP / ZeRO-3 / EP / TP) all-gather per forward: a rank-local chunk count would hang.
    import sys
    import types

    import torch.distributed as dist

    model = _tiny_rm()
    calls = []

    def forward(*args, **kwargs):
        calls.append(kwargs["input_ids"].shape)
        return model.forward(*args, **kwargs)

    ids, mask = _batch(LENGTHS)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: 2)
    zoo = types.ModuleType("unsloth_zoo.rl_replacements")
    zoo.grpo_forwards_are_collective = lambda m: True
    monkeypatch.setitem(sys.modules, "unsloth_zoo", types.ModuleType("unsloth_zoo"))
    monkeypatch.setitem(sys.modules, "unsloth_zoo.rl_replacements", zoo)
    with torch.inference_mode():
        rmb.length_sorted_forward(forward, 64, module = model)(input_ids = ids, attention_mask = mask)
    assert calls == [ids.shape]
    # Data parallel with replicated reward models: rank-local forwards are fine, so it still splits.
    zoo.grpo_forwards_are_collective = lambda m: False
    calls.clear()
    with torch.inference_mode():
        rmb.length_sorted_forward(forward, 64, module = model)(input_ids = ids, attention_mask = mask)
    assert len(calls) > 1
    # Distributed and the check cannot be imported: assume collective.
    monkeypatch.delitem(sys.modules, "unsloth_zoo.rl_replacements")
    monkeypatch.setitem(sys.modules, "unsloth_zoo.rl_replacements", None)
    calls.clear()
    with torch.inference_mode():
        rmb.length_sorted_forward(forward, 64, module = model)(input_ids = ids, attention_mask = mask)
    assert calls == [ids.shape]


def test_micro_batches_build_no_kv_cache_and_keep_no_output_alive():
    import weakref

    model = _tiny_rm()
    ids, mask = _batch(LENGTHS)
    with torch.inference_mode():
        want = model(input_ids = ids, attention_mask = mask).logits
    seen, use_cache, alive_at_call = [], [], []

    def forward(**kwargs):
        alive_at_call.append(sum(ref() is not None for ref in seen))
        use_cache.append(kwargs.get("use_cache", "default"))
        out = model.forward(**kwargs)
        seen.append(weakref.ref(out))
        if out.past_key_values is not None:
            seen.append(weakref.ref(out.past_key_values))
        return out

    forward.__signature__ = __import__("inspect").signature(model.forward)
    with torch.inference_mode():
        got = rmb.length_sorted_forward(forward, 128)(input_ids = ids, attention_mask = mask)
    assert len(use_cache) >= 3, use_cache
    assert use_cache == [False] * len(use_cache), use_cache
    assert alive_at_call == [0] * len(alive_at_call), alive_at_call
    assert getattr(got, "past_key_values", None) is None
    torch.testing.assert_close(got.logits, want, rtol = 1e-10, atol = 1e-10)
    use_cache.clear()
    with torch.inference_mode():
        rmb.length_sorted_forward(forward, 128)(input_ids = ids, attention_mask = mask, use_cache = True)
    rmb.length_sorted_forward(forward, 128)(input_ids = ids, attention_mask = mask)
    assert use_cache == [True, "default"], use_cache


def test_online_dpo_reward_models_are_wrapped():
    path = os.path.join(os.path.dirname(__file__), os.pardir, "unsloth", "models", "rl.py")
    source = open(path, encoding = "utf-8").read()
    start = source.index("_unsloth_wrap_reward_models(self)")
    guard = source.rfind("if trainer_file in (", 0, start)
    assert '"online_dpo_trainer"' in source[guard : source.index(":", guard)]
