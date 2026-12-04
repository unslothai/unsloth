# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""parallel_auto's checkpoint sizing skips the frozen n-gram / engram tables: the frozen table store keeps them in
host RAM or on disk, so they are not GPU weights (Qwen4-35B-A3B: 160,003,584 x 128 rows, 38 GiB in bf16)."""

import pytest

from unsloth.parallel_auto import checkpoint_estimate

_ROWS, _DIM = 1_250_028, 128
_DENSE = [
    ("model.language_model.layers.0.self_attn.q_proj.weight", "BF16", (8192, 2048)),
    ("model.language_model.embed_tokens.weight", "BF16", (248320, 2048)),
]


def _qwen4(dtype, shards = 128):
    table = [
        (
            f"model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_{i}.weight",
            dtype,
            (_ROWS, _DIM),
        )
        for i in range(shards)
    ]
    if dtype == "F8_E4M3":
        table.append(
            (
                "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.weight_scale",
                "BF16",
                (1,),
            )
        )
    return table


@pytest.mark.parametrize("dtype", ["BF16", "F8_E4M3"])
def test_qwen4_ngram_table_is_not_gpu_weights(monkeypatch, dtype):
    monkeypatch.delenv("UNSLOTH_FROZEN_TABLE", raising = False)
    dense, _ = checkpoint_estimate(_DENSE, dtype_bytes = 2)
    with_table, trainable = checkpoint_estimate(_DENSE + _qwen4(dtype), dtype_bytes = 2)
    assert with_table == dense
    assert trainable == checkpoint_estimate(_DENSE, dtype_bytes = 2)[1]


def test_gpu_mode_counts_the_table_again(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "gpu")
    dense, _ = checkpoint_estimate(_DENSE, dtype_bytes = 2)
    with_table, _ = checkpoint_estimate(_DENSE + _qwen4("BF16", shards = 2), dtype_bytes = 2)
    assert with_table == dense + 2 * _ROWS * _DIM * 2


@pytest.mark.parametrize(
    "key",
    [
        "engram_tables.0.weight",
        "engram_tables.13.weight_scale_inv",
        "layers.1.engram.embed.weight",
        "layers.14.engram.embed.scale",
        "model.engram_tables.1.scale",
    ],
)
def test_deepseek_v41_engram_tables_are_skipped(monkeypatch, key):
    monkeypatch.delenv("UNSLOTH_FROZEN_TABLE", raising = False)
    dense, _ = checkpoint_estimate(_DENSE, dtype_bytes = 2)
    assert (
        checkpoint_estimate(_DENSE + [(key, "F8_E4M3", (384006168, 256))], dtype_bytes = 2)[0]
        == dense
    )


@pytest.mark.parametrize(
    "key",
    [
        "model.language_model.layers.2.ple.key_proj.weight",
        "model.language_model.embed_tokens.weight",
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.engram_proj.weight",
    ],
)
def test_ordinary_weights_still_count(monkeypatch, key):
    monkeypatch.delenv("UNSLOTH_FROZEN_TABLE", raising = False)
    base, _ = checkpoint_estimate(_DENSE, dtype_bytes = 2)
    assert (
        checkpoint_estimate(_DENSE + [(key, "BF16", (64, 64))], dtype_bytes = 2)[0]
        == base + 64 * 64 * 2
    )
