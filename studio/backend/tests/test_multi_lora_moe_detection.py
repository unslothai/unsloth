# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import types

import pytest

from .test_multi_lora_trainer import MEMBERS, _run, mlt

transformers = pytest.importorskip("transformers")


def _hf_config(model_type: str):
    from transformers import CONFIG_MAPPING
    if model_type not in CONFIG_MAPPING:
        pytest.skip(f"transformers {transformers.__version__} has no {model_type}")
    return CONFIG_MAPPING[model_type]()


@pytest.mark.parametrize("model_type", ["dbrx", "aria", "ernie4_5_moe", "qwen3_moe", "mixtral"])
def test_every_transformers_moe_config_is_moe(model_type):
    config = _hf_config(model_type)
    assert mlt.moe_config(config)
    assert mlt.moe_config(config.to_dict())
    assert mlt._is_moe(types.SimpleNamespace(config = config))


@pytest.mark.parametrize("model_type", ["qwen3", "llama", "ernie4_5"])
def test_dense_configs_are_not_moe(model_type):
    config = _hf_config(model_type)
    assert not mlt.moe_config(config)
    assert not mlt.moe_config(config.to_dict())


def test_remote_code_counts_per_modality_are_moe():
    # baidu/ERNIE-4.5-VL-28B-A3B-PT config.json
    assert mlt.moe_config({"model_type": "ernie4_5_moe_vl", "moe_num_experts": [64, 64]})
    assert not mlt.moe_config({"model_type": "x", "num_experts": None, "moe_num_experts": [0]})
    assert not mlt.moe_config({"model_type": "x", "num_experts": True})


@pytest.mark.parametrize("model_type", ["dbrx", "aria", "ernie4_5_moe"])
def test_a_moe_outside_the_allowlist_is_refused(model_type):
    refusal = mlt._moe_refusal(types.SimpleNamespace(config = _hf_config(model_type)))
    assert refusal and "MoE" in refusal


def test_a_dbrx_model_never_trains_batched(monkeypatch, tmp_path):
    import torch
    from transformers import DbrxConfig, DbrxForCausalLM

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    torch.manual_seed(0)
    config = DbrxConfig(
        d_model = 32,
        n_heads = 4,
        n_layers = 1,
        max_seq_len = 128,
        vocab_size = 64,
        attn_config = {"kv_n_heads": 2, "rope_theta": 10000.0, "clip_qkv": 8.0},
        ffn_config = {"ffn_hidden_size": 32, "moe_num_experts": 4, "moe_top_k": 2},
        output_router_logits = True,
    )
    events, _model, _pristine = _run(monkeypatch, MEMBERS[:2], base = DbrxForCausalLM(config).float())
    assert [e["type"] for e in events if e.get("member_run_id")] == ["error", "error"]
    assert "MoE" in events[-1]["error"]


def test_a_gpt2_conv1d_model_never_trains_batched(monkeypatch, tmp_path):
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    torch.manual_seed(0)
    gpt2 = GPT2LMHeadModel(GPT2Config(n_layer = 1, n_embd = 32, n_head = 4, vocab_size = 64)).float()
    events, _model, _pristine = _run(monkeypatch, MEMBERS[:2], base = gpt2)
    assert [e["type"] for e in events if e.get("member_run_id")] == ["error", "error"]
    assert "Conv1D" in events[-1]["error"]
    llama = LlamaForCausalLM(
        LlamaConfig(
            num_hidden_layers = 1,
            hidden_size = 16,
            intermediate_size = 32,
            num_attention_heads = 2,
            vocab_size = 32,
        )
    )
    assert not mlt._has_conv1d(llama)
