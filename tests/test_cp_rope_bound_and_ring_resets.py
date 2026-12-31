# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

import types

import pytest
import torch

import unsloth  # noqa: F401
from unsloth import context_parallel as cp


def _manager(
    rank,
    size = 2,
    backend = "ulysses",
):
    manager = object.__new__(cp.ContextParallelManager)
    manager.size = size
    manager.backend = backend
    manager.mesh = types.SimpleNamespace(get_local_rank = lambda: rank)
    return manager


def _seq_len_rope_model(rope):
    from transformers import LlamaConfig, LlamaForCausalLM, Phi3Config, Phi3ForCausalLM

    small = dict(
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 1,
        num_attention_heads = 4,
        num_key_value_heads = 4,
        vocab_size = 64,
    )
    torch.manual_seed(0)
    if rope == "dynamic":
        # Original window 16: 17 real tokens, padded to 18 for two ranks.
        config = LlamaConfig(
            max_position_embeddings = 16,
            rope_scaling = {"rope_type": "dynamic", "factor": 2.0},
            **small,
        )
        return LlamaForCausalLM(config), 17
    # Original window 15: padding to 16 would pick the long factors.
    config = Phi3Config(
        max_position_embeddings = 64,
        original_max_position_embeddings = 15,
        rope_scaling = {
            "type": "longrope",
            "short_factor": [1.0] * 4,
            "long_factor": [1.0 + i for i in range(4)],
        },
        pad_token_id = 0,
        **small,
    )
    return Phi3ForCausalLM(config), 15


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("rope", ["dynamic", "longrope"])
def test_ulysses_seq_len_rope_ignores_alignment_padding(monkeypatch, rope, rank):
    reference_model, seq_len = _seq_len_rope_model(rope)
    x_full = torch.ones(1, seq_len, 8)
    expected = reference_model.model.rotary_emb(x_full, torch.arange(seq_len)[None])

    model, _ = _seq_len_rope_model(rope)
    rotary = model.model.rotary_emb
    assert rotary.rope_type == rope
    manager = _manager(rank)
    manager.attach_attention_hooks(model)
    assert getattr(rotary, "_unsloth_cp_full_rope", False)
    inputs = {"input_ids": torch.ones(1, seq_len, dtype = torch.long)}
    manager._prepare_inputs(inputs)
    padded = inputs["position_ids"]
    assert padded.shape[1] == seq_len + 1
    manager.full_position_ids = padded
    monkeypatch.setattr(cp, "_ACTIVE_MANAGER", manager)
    local = padded.shape[1] // 2
    start = rank * local
    got = rotary(torch.ones(1, local, 8), padded[:, start : start + local])
    real = min(local, seq_len - start)
    for g, want in zip(got, expected):
        assert g.shape[1] == local
        torch.testing.assert_close(g[:, :real], want[:, start : start + real])


def test_ring_refuses_reset_only_packed_rows():
    # [0, 1, 0, 1] holds two documents.
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "labels": torch.tensor([[1, 2, 3, 4]]),
        "position_ids": torch.tensor([[0, 1, 0, 1]]),
    }
    with pytest.raises(ValueError, match = "context_parallel_backend = 'ulysses'"):
        _manager(0, backend = "ring")._prepare_inputs(inputs)


def test_ring_keeps_ascending_and_right_padded_positions():
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 0]]),
        "labels": torch.tensor([[1, 2, 3, -100]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0]]),
        "position_ids": torch.tensor([[0, 1, 2, 0]]),
    }
    _manager(0, backend = "ring")._prepare_inputs(inputs)
    assert inputs["shift_labels"].tolist() == [[2, 3, -100, -100]]


def test_every_micro_batch_reads_a_position_row_that_stands_for_all():
    manager = _manager(0)
    whole = torch.arange(8)[None]
    for positions in (whole, whole.expand(4, -1)):
        state = {"positions": positions, "bound": None, "packed": None}
        for start in (0, 2):
            with manager.stage_scope(state, start, 2):
                assert torch.equal(manager.full_position_ids, positions[:2])
        assert manager.full_position_ids is None


@pytest.mark.parametrize("given", [1, 4])
def test_the_schedule_reads_one_position_row_for_every_row_of_a_micro_batch(given):
    manager = _manager(1)
    whole = torch.arange(8)[None]
    ids = torch.ones(4, 8, dtype = torch.long)
    batch = {"input_ids": ids, "labels": ids.clone(), "position_ids": whole.expand(given, -1)}
    with manager.stage_batch(batch, 2):
        assert torch.equal(manager.full_position_ids, whole.expand(2, -1))
        assert torch.equal(batch["position_ids"], whole[:, 4:].expand(given, -1))
