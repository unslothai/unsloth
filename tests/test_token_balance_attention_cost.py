# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Packed rows hold about the same number of tokens, so token balancing cannot even out data-parallel
ranks; document-masked attention costs the sum of squared document lengths. With a `seq_lengths`
column the balancer weighs each row by tokens + w * sum(seq_lengths ** 2), w from the model config.
Every optimizer step keeps its rows (same loss); rows without `seq_lengths` and
UNSLOTH_TOKEN_BALANCE_ATTN=0 keep plain token balancing. CPU only."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
datasets = pytest.importorskip("datasets")
accelerate_data_loader = pytest.importorskip("accelerate.data_loader")

_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "utils" / "token_budget.py"
_spec = importlib.util.spec_from_file_location("_unsloth_token_balance_attention_cost", _PATH)
tb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tb
_spec.loader.exec_module(tb)

BS, GA, WS, SEQ = 1, 4, 2, 8192

QWEN3_0_6B = dict(
    hidden_size = 1024,
    num_hidden_layers = 28,
    num_attention_heads = 16,
    head_dim = 128,
    num_key_value_heads = 8,
    intermediate_size = 3072,
    vocab_size = 151936,
    layer_types = ["full_attention"] * 28,
)


def _config(**overrides):
    return SimpleNamespace(**{**QWEN3_0_6B, **overrides})


def _packed(n = 96, seed = 0):
    """Rows of exactly SEQ tokens: some one long document, some many short ones."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        if rng.random() < 0.3:
            rows.append([SEQ])
        else:
            segments, left = [], SEQ
            while left > 0:
                take = min(left, rng.randint(64, 1024))
                segments.append(take)
                left -= take
            rows.append(segments)
    data = {"input_ids": [[1] * sum(r) for r in rows], "seq_lengths": rows}
    return datasets.Dataset.from_dict(data), rows


def _rank_batches(
    dataset,
    rank,
    config = None,
):
    sampler = torch.utils.data.SequentialSampler(dataset)
    inner = torch.utils.data.BatchSampler(sampler, BS, drop_last = False)
    shard = accelerate_data_loader.BatchSamplerShard(
        inner, num_processes = WS, process_index = rank, split_batches = False
    )
    loader = SimpleNamespace(batch_sampler = shard, dataset = dataset)
    trainer = SimpleNamespace(
        training_step = None,
        get_train_dataloader = lambda: loader,
        args = SimpleNamespace(
            gradient_accumulation_steps = GA,
            average_tokens_across_devices = True,
            padding_free = True,
            packing = True,
        ),
        model = SimpleNamespace(config = config or _config()),
        model_accepts_loss_kwargs = True,
    )
    tb.install_token_budget(trainer)
    trainer.get_train_dataloader()
    return list(shard), trainer


def _layout(
    dataset,
    monkeypatch,
    attn = None,
    config = None,
):
    if attn is None:
        monkeypatch.delenv("UNSLOTH_TOKEN_BALANCE_ATTN", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_TOKEN_BALANCE_ATTN", attn)
    got = [_rank_batches(dataset, r, config) for r in range(WS)]
    return [b for b, _ in got], got[0][1]


def _rank_cost(per_rank, rows, step, weight):
    return [
        sum(
            sum(rows[i]) + weight * sum(s * s for s in rows[i])
            for b in per_rank[r][step * GA : (step + 1) * GA]
            for i in b
        )
        for r in range(WS)
    ]


@pytest.fixture
def ddp_env(monkeypatch):
    monkeypatch.delenv("UNSLOTH_TOKEN_BALANCE", raising = False)
    monkeypatch.delenv("UNSLOTH_TOKEN_BUDGET", raising = False)
    monkeypatch.setenv("WORLD_SIZE", str(WS))
    return monkeypatch


def test_weight_from_config():
    weight = tb.attention_cost_weight(_config())
    linear = 28 * (2 * 1024 * 2048 + 2 * 1024 * 1024 + 3 * 1024 * 3072) + 151936 * 1024
    assert weight == pytest.approx(28 * 2048 / linear)
    # A text config nested in a multimodal one is read through get_text_config.
    outer = SimpleNamespace(get_text_config = lambda: _config())
    assert tb.attention_cost_weight(outer) == pytest.approx(weight)
    # Sliding-window layers are left out; all sliding means no quadratic term.
    half = ["sliding_attention", "full_attention"] * 14
    assert tb.attention_cost_weight(_config(layer_types = half)) == pytest.approx(weight / 2)
    assert tb.attention_cost_weight(_config(layer_types = ["sliding_attention"] * 28)) is None
    # MoE: the routed experts, not the full expert bank, set the per-token cost.
    moe = tb.attention_cost_weight(_config(num_experts_per_tok = 2, moe_intermediate_size = 1536))
    assert moe == pytest.approx(weight)
    # intermediate_size holding one expert's width counts once per routed expert.
    per_expert = tb.attention_cost_weight(
        _config(num_experts_per_tok = 2, num_local_experts = 8, intermediate_size = 1536)
    )
    assert per_expert == pytest.approx(weight)
    assert tb.attention_cost_weight(_config(num_experts_per_tok = 2, num_local_experts = 8)) < weight
    assert tb.attention_cost_weight(_config(hidden_size = None)) is None
    assert tb.attention_cost_weight(None) is None


def test_square_sums_follow_the_row_order():
    dataset, rows = _packed(16)
    shuffled = dataset.shuffle(seed = 3)
    lengths = tb._dataset_lengths(shuffled)
    sums = tb._packed_square_sums(shuffled, lengths)
    assert sums == [sum(s * s for s in seg) for seg in shuffled["seq_lengths"]]
    assert lengths == [sum(seg) for seg in shuffled["seq_lengths"]]
    # Stale seq_lengths (rows truncated after packing) or no column: no attention term.
    stale = datasets.Dataset.from_dict({"input_ids": [[1] * 10], "seq_lengths": [[6, 6]]})
    assert tb._packed_square_sums(stale, [10]) is None
    plain = datasets.Dataset.from_dict({"input_ids": [[1] * 10]})
    assert tb._packed_square_sums(plain, [10]) is None


@pytest.mark.parametrize(
    "value, scale", [(None, 1.0), ("auto", 1.0), ("0", 0.0), ("off", 0.0), ("2.5", 2.5)]
)
def test_kill_switch_and_scale(monkeypatch, value, scale):
    if value is None:
        monkeypatch.delenv("UNSLOTH_TOKEN_BALANCE_ATTN", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_TOKEN_BALANCE_ATTN", value)
    assert tb._attention_scale() == scale


class _PerLayerSizes(SimpleNamespace):
    """transformers' heterogeneous configs (Gemma 4): a global read of a size that differs by layer raises."""

    def __getattribute__(self, name):
        if name in ("head_dim", "num_key_value_heads"):
            raise RuntimeError(f"{name!r} is a per-layer attribute and may vary across layers")
        return super().__getattribute__(name)


def _gemma4_like(layers = 6):
    kinds = ["sliding_attention" if (i + 1) % 6 else "full_attention" for i in range(layers)]
    sizes = [(256, 8) if kind == "sliding_attention" else (512, 2) for kind in kinds]
    per_layer = [SimpleNamespace(head_dim = d, num_key_value_heads = kv) for d, kv in sizes]
    config = _config(
        num_hidden_layers = layers,
        layer_types = kinds,
        num_attention_heads = 16,
        per_layer_config = per_layer,
    )
    return _PerLayerSizes(**vars(config)), sizes


def test_weight_reads_each_layer_of_a_config_whose_sizes_differ_by_layer():
    config, sizes = _gemma4_like(12)
    with pytest.raises(RuntimeError):
        getattr(config, "head_dim", None)
    linear = sum(2 * 1024 * (16 + kv) * d + 3 * 1024 * 3072 for d, kv in sizes) + 151936 * 1024
    assert tb.attention_cost_weight(config) == pytest.approx(16 * 2 * 512 / linear)
    # A wrong number of per-layer configs keeps the balance: hidden_size / heads as for a config without head_dim.
    config.per_layer_config = config.per_layer_config[:3]
    assert tb.attention_cost_weight(config) > 0


def test_weight_from_a_real_gemma4_config():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4TextConfig"):
        pytest.skip("needs a transformers with Gemma 4")
    config = transformers.Gemma4TextConfig()
    assert "full_attention" in config.layer_types
    assert tb.attention_cost_weight(config) > 0


def test_a_run_on_two_ranks_starts_with_sizes_that_differ_by_layer(ddp_env):
    dataset, rows = _packed()
    per_rank, trainer = _layout(dataset, ddp_env, config = _gemma4_like()[0])
    assert trainer._unsloth_token_balance_attention is True
    assert sorted(i for rank in per_rank for batch in rank for i in batch) == list(range(len(rows)))


@pytest.mark.parametrize("value", ["-1", "nan", "fast"])
def test_bad_scale_is_refused(monkeypatch, value):
    monkeypatch.setenv("UNSLOTH_TOKEN_BALANCE_ATTN", value)
    with pytest.raises(ValueError):
        tb._attention_scale()


def test_packed_rows_balance_attention_cost_with_the_same_rows(ddp_env, capsys):
    dataset, rows = _packed()
    weight = tb.attention_cost_weight(_config())
    tokens, _ = _layout(dataset, ddp_env, attn = "0")
    capsys.readouterr()
    costed, trainer = _layout(dataset, ddp_env)
    assert trainer._unsloth_token_balance_attention is True
    assert "token + attention cost" in capsys.readouterr().out
    steps = len(tokens[0]) // GA
    worst_tokens = worst_costed = 0.0
    for s in range(steps):
        step_rows = lambda per_rank: sorted(
            i for r in range(WS) for b in per_rank[r][s * GA : (s + 1) * GA] for i in b
        )
        # Every optimizer step keeps its rows: only which rank / accumulation slot runs them moves.
        assert step_rows(costed) == step_rows(tokens)
        c_tok = _rank_cost(tokens, rows, s, weight)
        c_cost = _rank_cost(costed, rows, s, weight)
        # Never a heavier slowest rank than token balancing gives.
        assert max(c_cost) <= max(c_tok) + 1
        worst_tokens += max(c_tok) / (sum(c_tok) / WS) - 1
        worst_costed += max(c_cost) / (sum(c_cost) / WS) - 1
    assert worst_costed < 0.5 * worst_tokens
    # Deterministic: the same layout again.
    again, _ = _layout(dataset, ddp_env)
    assert again == costed


def test_kill_switch_keeps_token_layout(ddp_env):
    dataset, _ = _packed()
    tokens, trainer = _layout(dataset, ddp_env, attn = "0")
    assert trainer._unsloth_token_balance_attention is False
    # Same layout as a dataset without seq_lengths (the existing token-only behaviour).
    plain = dataset.remove_columns("seq_lengths")
    unpacked, trainer = _layout(plain, ddp_env)
    assert trainer._unsloth_token_balance_attention is False
    assert unpacked == tokens


def test_unknown_model_keeps_token_layout(ddp_env):
    dataset, _ = _packed()
    tokens, _ = _layout(dataset, ddp_env, attn = "0")
    got, trainer = _layout(dataset, ddp_env, config = _config(num_hidden_layers = None))
    assert trainer._unsloth_token_balance_attention is False
    assert got == tokens


def test_padded_rows_keep_token_layout(ddp_env):
    dataset, _ = _packed()
    tokens, _ = _layout(dataset, ddp_env, attn = "0")

    def padded_rank(rank):
        sampler = torch.utils.data.SequentialSampler(dataset)
        inner = torch.utils.data.BatchSampler(sampler, BS, drop_last = False)
        shard = accelerate_data_loader.BatchSamplerShard(
            inner, num_processes = WS, process_index = rank, split_batches = False
        )
        loader = SimpleNamespace(batch_sampler = shard, dataset = dataset)
        trainer = SimpleNamespace(
            training_step = None,
            get_train_dataloader = lambda: loader,
            args = SimpleNamespace(
                gradient_accumulation_steps = GA,
                average_tokens_across_devices = True,
                padding_free = False,
                packing = False,
            ),
            model = SimpleNamespace(config = _config()),
            model_accepts_loss_kwargs = True,
        )
        tb.install_token_budget(trainer)
        trainer.get_train_dataloader()
        return getattr(trainer, "_unsloth_token_balance_attention", False)

    ddp_env.delenv("UNSLOTH_TOKEN_BALANCE_ATTN", raising = False)
    assert not any(padded_rank(r) for r in range(WS))
