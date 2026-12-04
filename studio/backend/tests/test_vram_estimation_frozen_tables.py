# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import SimpleNamespace

import pytest

from utils.hardware import hardware
from utils.hardware.vram_estimation import frozen_table_params

# text_config from Qwen/Qwen4-35B-A3B-FP8's config.json, trimmed to the fields the estimate reads.
QWEN4_TEXT = dict(
    model_type = "qwen4_moe_text",
    hidden_size = 2048,
    num_hidden_layers = 40,
    num_attention_heads = 16,
    num_key_value_heads = 2,
    head_dim = 256,
    vocab_size = 248320,
    num_experts = 256,
    num_experts_per_tok = 8,
    moe_intermediate_size = 512,
    shared_expert_intermediate_size = 512,
    tie_word_embeddings = False,
    ngram_vocab_size_base = 10000000,
    ngram_size = 3,
    heads_per_ngram = 8,
    ple_embed_dim = 2048,
    make_ngram_vocab_size_divisible_by = 512,
    ple_layer_ids = [2],
    hc_count = 4,
)
REAL_TABLE_PARAMS = 160_003_584 * 128


def _ns(d):
    return SimpleNamespace(**{k: _ns(v) if isinstance(v, dict) else v for k, v in d.items()})


def test_qwen4_table_matches_the_checkpoint():
    got = frozen_table_params(_ns({"model_type": "qwen4_moe", "text_config": QWEN4_TEXT}))
    assert abs(got - REAL_TABLE_PARAMS) / REAL_TABLE_PARAMS < 1e-4
    assert frozen_table_params({"text_config": QWEN4_TEXT}) == got


def test_deepseek_v41_engram_tables():
    cfg = _ns(
        dict(
            model_type = "deepseek_v41",
            hidden_size = 4096,
            engram_layer_ids = [1, 14],
            engram_num_embeddings = [384006168, 384016682],
            engram_head_dim = 256,
        )
    )
    assert frozen_table_params(cfg) == (384006168 + 384016682) * 256


@pytest.mark.parametrize(
    "cfg",
    [
        None,
        _ns(dict(model_type = "llama", hidden_size = 4096, vocab_size = 128256)),
        _ns(
            dict(
                model_type = "qwen4_moe_text",
                hidden_size = 2048,
                ngram_size = 1,
                heads_per_ngram = 8,
                ngram_vocab_size_base = 10,
            )
        ),
    ],
)
def test_other_models_have_no_frozen_table(cfg):
    assert frozen_table_params(cfg) == 0


@pytest.mark.parametrize("load_in_4bit", [True, False])
def test_training_estimate_does_not_price_the_table_on_the_gpu(monkeypatch, load_in_4bit):
    config = _ns({"model_type": "qwen4_moe", "text_config": QWEN4_TEXT})
    # 35.95 B repo params, including the 20.48 B frozen table.
    repo_params = 35_950_000_000
    monkeypatch.setattr(
        hardware, "estimate_fp16_model_size_bytes", lambda *a, **k: (repo_params * 2, "safetensors")
    )
    monkeypatch.setattr(
        hardware, "_resolve_model_identifier_for_gpu_estimate", lambda name, **k: name
    )
    monkeypatch.setattr(hardware, "_load_config_for_gpu_estimate", lambda *a, **k: config)
    monkeypatch.setattr(
        hardware, "_determine_attention_impl_for_gpu_estimate", lambda *a, **k: "sdpa"
    )
    required, meta = hardware.estimate_required_model_memory_gb(
        "Qwen/Qwen4-35B-A3B-FP8",
        training_type = "LoRA/QLoRA",
        load_in_4bit = load_in_4bit,
        batch_size = 1,
        max_seq_length = 2048,
    )
    table_gb = frozen_table_params(config) * 2 / 1024**3
    assert meta["frozen_table_gb"] == pytest.approx(table_gb, abs = 0.01)
    monkeypatch.setattr(
        hardware,
        "estimate_fp16_model_size_bytes",
        lambda *a, **k: ((repo_params - frozen_table_params(config)) * 2, "safetensors"),
    )
    no_table, _ = hardware.estimate_required_model_memory_gb(
        "Qwen/Qwen4-35B-A3B-FP8",
        training_type = "LoRA/QLoRA",
        load_in_4bit = load_in_4bit,
        batch_size = 1,
        max_seq_length = 2048,
    )
    assert required == pytest.approx(no_table, rel = 1e-6)
    assert required < 40 if load_in_4bit else required < 90


def test_tables_on_the_gpu_count_again(monkeypatch):
    qwen4 = _ns({"model_type": "qwen4_moe", "text_config": QWEN4_TEXT})
    dsv41 = _ns(dict(engram_layer_ids = [1], engram_num_embeddings = [10_000_000], engram_head_dim = 64))
    monkeypatch.delenv("UNSLOTH_FROZEN_TABLE", raising = False)
    monkeypatch.delenv("UNSLOTH_DSV41_FROZEN_ENGRAM", raising = False)
    assert frozen_table_params(qwen4, full_finetuning = True) == 0
    assert frozen_table_params(dsv41, full_finetuning = True) == 640_000_000
    monkeypatch.setenv("UNSLOTH_DSV41_FROZEN_ENGRAM", "0")
    assert frozen_table_params(dsv41) == 0
    assert frozen_table_params(qwen4) > 0
    monkeypatch.delenv("UNSLOTH_DSV41_FROZEN_ENGRAM")
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "disk")
    assert frozen_table_params(qwen4, full_finetuning = True) > 0
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "gpu")
    assert frozen_table_params(qwen4) == 0
    assert frozen_table_params(dsv41) == 0


def test_empty_layer_lists_have_no_table():
    qwen4 = _ns({"text_config": {**QWEN4_TEXT, "ple_layer_ids": []}})
    dsv41 = _ns(dict(engram_layer_ids = [], engram_num_embeddings = [1000], engram_head_dim = 64))
    assert frozen_table_params(qwen4) == 0
    assert frozen_table_params(dsv41) == 0


def test_small_tables_stay_on_the_gpu_in_auto(monkeypatch):
    small = _ns(dict(engram_layer_ids = [1], engram_num_embeddings = [1000], engram_head_dim = 64))
    monkeypatch.delenv("UNSLOTH_FROZEN_TABLE", raising = False)
    assert frozen_table_params(small) == 0
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE", "disk")
    assert frozen_table_params(small) == 64000
