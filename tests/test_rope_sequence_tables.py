# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Attention forwards given the [batch, seq, head_dim] cos / sin of a transformers rotary embedding."""

import importlib

import pytest
import torch

BATCH, HEADS, KV_HEADS, HEAD_DIM = 3, 4, 2, 16
CASES = {
    "llama": ("llama", "Llama"),
    "qwen2": ("llama", "Qwen2"),
    "qwen3": ("qwen3", "Qwen3"),
    "cohere": ("cohere", "Cohere"),
    "granite": ("granite", "Granite"),
    "falcon_h1": ("falcon_h1", "FalconH1"),
}


def _tables(position_ids, dtype = torch.float32):
    inv = 1.0 / (
        10000 ** (torch.arange(0, HEAD_DIM, 2, device = position_ids.device).float() / HEAD_DIM)
    )
    freqs = position_ids.float()[..., None] * inv
    emb = torch.cat((freqs, freqs), -1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate(x, cos, sin):
    half = torch.cat((-x[..., HEAD_DIM // 2 :], x[..., : HEAD_DIM // 2]), -1)
    return x * cos + half * sin


class _SharedTables(torch.nn.Module):
    def extend_rope_embedding(self, x, seq_len):
        pass

    def get_cached(
        self,
        seq_len = None,
        device_index = None,
    ):
        return _tables(torch.arange(64))


def _attention(name, monkeypatch):
    """The fast forward of `name`, its layer, and the Q and K it hands to run_attention."""
    source, title = CASES[name]
    stock = importlib.import_module(f"transformers.models.{name}.modeling_{name}")
    config = getattr(
        importlib.import_module(f"transformers.models.{name}.configuration_{name}"),
        f"{title}Config",
    )()
    for key, value in dict(
        hidden_size = HEADS * HEAD_DIM,
        num_attention_heads = HEADS,
        num_key_value_heads = KV_HEADS,
        head_dim = HEAD_DIM,
        max_position_embeddings = 64,
        attention_dropout = 0.0,
    ).items():
        setattr(config, key, value)
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    layer = getattr(stock, f"{title}Attention")(config, layer_idx = 0).eval()
    fast = importlib.import_module(f"unsloth.models.{source}")
    forward = getattr(
        fast,
        "LlamaAttention_fast_forward" if source == "llama" else f"{title}Attention_fast_forward",
    )
    layer.rotary_emb = _SharedTables()
    seen = {}
    real = fast.fast_rope_embedding

    def record(
        Q,
        K,
        cos,
        sin,
        position_ids = None,
    ):
        want = (Q.clone(), K.clone())
        seen["in"], seen["out"] = want, real(Q, K, cos, sin, position_ids)
        return seen["out"]

    monkeypatch.setattr(fast, "fast_rope_embedding", record)
    if source == "qwen3":
        monkeypatch.setattr(fast._qk_norm_rope, "QK_NORM_ROPE_ENABLED", False)
    return layer, forward, seen


@pytest.mark.parametrize("with_ids", [False, True], ids = ["tables_only", "position_ids"])
@pytest.mark.parametrize("seq", [1, 2, 5])
@pytest.mark.parametrize("batch", [1, BATCH])
@pytest.mark.parametrize("name", CASES)
def test_each_row_is_rotated_by_its_own_positions(name, batch, seq, with_ids, monkeypatch):
    layer, forward, seen = _attention(name, monkeypatch)
    starts = torch.tensor([[5], [9], [13]])[:batch]
    position_ids = starts + torch.arange(seq)
    cos, sin = _tables(position_ids)
    with torch.no_grad():
        forward(
            layer,
            torch.randn(batch, seq, HEADS * HEAD_DIM),
            position_ids = position_ids if with_ids else None,
            position_embeddings = (cos, sin),
        )
    for got, x in zip(seen["out"], seen["in"]):
        torch.testing.assert_close(got, _rotate(x, cos[:, None], sin[:, None]))


def test_one_table_for_the_batch():
    from unsloth.kernels.rope_embedding import fast_rope_embedding, sequence_rope_tables

    cos, sin = _tables(torch.tensor([[7]]))
    flat_cos, flat_sin, ids = sequence_rope_tables((cos, sin), BATCH, 1)
    Q, K = torch.randn(BATCH, HEADS, 1, HEAD_DIM), torch.randn(BATCH, KV_HEADS, 1, HEAD_DIM)
    got = fast_rope_embedding(Q.clone(), K.clone(), flat_cos, flat_sin, ids)
    for out, x in zip(got, (Q, K)):
        torch.testing.assert_close(out, _rotate(x, cos, sin))


def test_shared_tables_are_left_to_the_caller():
    from unsloth.kernels.rope_embedding import sequence_rope_tables

    shared = _tables(torch.arange(32))
    assert sequence_rope_tables(None, BATCH, 1) is None
    assert sequence_rope_tables(shared, BATCH, 1) is None
    assert sequence_rope_tables(tuple(t[None] for t in shared), BATCH, 1) is None
    assert sequence_rope_tables(_tables(torch.zeros(2, 5)), BATCH, 5) is None
