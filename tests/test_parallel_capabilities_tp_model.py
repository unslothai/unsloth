# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor parallel takes attention sinks (gpt-oss: one value per head) and refuses any other parameter an attention
owns directly, in the capability registry and with tp_native's reason, before any weight is loaded. CPU only."""

import importlib.metadata
import types

import pytest
import torch

import unsloth  # noqa: F401
from unsloth import parallel_capabilities as caps
from unsloth.parallel_env import ParallelLayout

GPT_OSS = "trl-internal-testing/tiny-GptOssForCausalLM"
QWEN3 = "trl-internal-testing/tiny-Qwen3ForCausalLM"
QWEN3_MOE = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"


@pytest.fixture(autouse = True)
def clean_env(monkeypatch):
    for key in ("UNSLOTH_PARALLEL_STRICT", "UNSLOTH_TP_SIZE", "UNSLOTH_PP_SIZE", "WORLD_SIZE"):
        monkeypatch.delenv(key, raising = False)


def _meta(repo):
    from transformers import AutoConfig, AutoModelForCausalLM
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(repo))
    return model.requires_grad_(
        False
    )  # a frozen base (LoRA), so the pp x mode rule does not answer first


def _check(model, **sizes):
    caps.check_layout(
        ParallelLayout(fsdp2 = False, **{"tp": 1, "dp": 1, "world": 2, **sizes}),
        None,
        model,
        types.SimpleNamespace(packing = False),
    )


def _own_parameter(model):
    """A per-token gate the attention module owns itself: no known split over heads."""
    for layer in model.model.layers:
        layer.self_attn.gate = torch.nn.Parameter(
            torch.zeros(4, device = layer.self_attn.sinks.device)
        )
    return model


@pytest.mark.parametrize("tp, pp", [(2, 1), (2, 2)])
def test_an_unknown_direct_parameter_is_refused_by_the_registry_before_weights_load(tp, pp):
    model = _own_parameter(_meta(GPT_OSS)).requires_grad_(False)
    assert all(p.is_meta for p in model.parameters())
    with pytest.raises(NotImplementedError) as info:
        _check(model, tp = tp, pp = pp, world = tp * pp)
    message = str(info.value)
    assert message.startswith("Unsloth: tp x model: "), message
    assert "own a parameter directly" in message and "Instead: drop tp" in message, message
    query = caps.query_from(None, None, model)
    assert query.family == "gpt_oss" and query.direct_params


def _tiny_gpt_oss():
    """Not from_pretrained(GPT_OSS): it resolves mxfp4 kernels via the Hub, which 429'd CI."""
    from transformers import AutoModelForCausalLM, GptOssConfig

    config = GptOssConfig(
        vocab_size = 128,
        hidden_size = 32,
        intermediate_size = 32,
        head_dim = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        num_local_experts = 4,
        num_experts_per_tok = 2,
        layer_types = ["sliding_attention", "full_attention"],
    )
    assert getattr(config, "quantization_config", None) is None
    return AutoModelForCausalLM.from_config(config, dtype = torch.float32)


@pytest.mark.skipif(
    int(importlib.metadata.version("transformers").split(".")[0]) < 5,
    reason = "tensor parallel shards gpt-oss from transformers 5.0",
)
def test_the_registry_and_tp_native_agree_on_gpt_oss():
    from unsloth.models import tp_native

    model = _tiny_gpt_oss()
    assert not any(p.is_meta for p in model.parameters())
    _check(model, tp = 2)
    plan = tp_native.derive_tp_plan(model, 2)
    assert [r.head_params for r in plan.regions if r.kind == "attention"] == [["sinks"]] * 2
    assert not caps.query_from(None, None, model).direct_params
    _own_parameter(model).requires_grad_(False)
    with pytest.raises(NotImplementedError, match = r"^Unsloth: tp x model: ") as info:
        _check(model, tp = 2)
    assert "own a parameter directly" in str(info.value), str(info.value)
    with pytest.raises(ValueError, match = "owns the parameter 'gate'"):
        tp_native.derive_tp_plan(model, 2)


def test_gpt_oss_without_tp_is_not_refused_by_the_rule():
    model = _meta(GPT_OSS)
    _check(model, dp = 2)


@pytest.mark.parametrize("repo", [QWEN3, QWEN3_MOE])
def test_models_whose_blocks_own_no_parameter_keep_running_under_tp(repo):
    from unsloth.models import tp_native

    model = _meta(repo)
    _check(model, tp = 2)
    assert not getattr(caps.query_from(None, None, model), "direct_params", False)
    tp_native.derive_tp_plan(model, 2)


def test_cells_table_says_what_ran_under_tp():
    rows = {
        c.name: c
        for c in caps.CELLS
        if c.name.startswith("MoE gpt_oss") and c.name.endswith(" x tp")
    }
    for precision in ("lora", "full"):
        assert not rows[f"MoE gpt_oss x {precision} x aux off x tp"].missing()
    assert rows["MoE gpt_oss x qlora x aux off x tp"].missing()
    others = [
        c for c in caps.CELLS if c.name.startswith("MoE qwen3_moe") and c.name.endswith(" x tp")
    ]
    assert others and all("tensor parallel MoE runs" in c.note for c in others)
    assert "| tp x model |" in caps.markdown_table()


def test_a_block_with_sinks_is_refused_for_the_module_tp_native_stopped_at():
    query = caps.Query(
        trainer = "sft",
        tp = 2,
        moe = True,
        direct_params = True,
        family = "nemochonk",
        tp_blocker = "tensor parallelism v1 does not support multi-head latent attention (indexer.q_b_proj)",
    )
    with pytest.raises(NotImplementedError) as refused:
        caps.check(query)
    assert "attention sinks" not in str(refused.value) and "indexer.q_b_proj" in str(refused.value)
