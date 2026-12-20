# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LFM2 / LFM2-MoE parameter counts match the real models.

Expected numbers are each model's parameters as transformers 5.23 builds it on the meta device,
and the LoRA parameters Unsloth attaches: rank 16 on every nn.Linear whose name is a target, plus
the fused routed experts when gate_proj / up_proj / down_proj are named."""

from types import SimpleNamespace

import pytest

from utils.hardware.vram_estimation import (
    DEFAULT_TARGET_MODULES,
    compute_lora_params,
    compute_total_params,
    extract_arch_config,
)

_LFM2_DEFAULT = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]
_LFM2_MOE_DEFAULT = _LFM2_DEFAULT + ["gate_proj", "up_proj", "down_proj"]


def _layer_types(layers, attention):
    return ["full_attention" if i in attention else "conv" for i in range(layers)]


# LiquidAI/LFM2-1.2B, LFM2-8B-A1B and LFM2-24B-A2B config.json (the fields the estimate reads).
LFM2_1B = dict(
    model_type = "lfm2",
    hidden_size = 2048,
    num_hidden_layers = 16,
    num_attention_heads = 32,
    num_key_value_heads = 8,
    intermediate_size = 12288,
    vocab_size = 65536,
    tie_word_embeddings = True,
    block_auto_adjust_ff_dim = True,
    block_ffn_dim_multiplier = 1.0,
    block_multiple_of = 256,
    layer_types = _layer_types(16, {2, 5, 8, 10, 12, 14}),
)
LFM2_8B_A1B = dict(
    model_type = "lfm2_moe",
    hidden_size = 2048,
    num_hidden_layers = 24,
    num_attention_heads = 32,
    num_key_value_heads = 8,
    intermediate_size = 7168,
    moe_intermediate_size = 1792,
    num_experts = 32,
    num_experts_per_tok = 4,
    num_dense_layers = 2,
    vocab_size = 65536,
    tie_word_embeddings = True,
    layer_types = _layer_types(24, {2, 6, 10, 14, 18, 21}),
)

CASES = {
    # name: (config, total params, {targets: LoRA params})
    "lfm2": (
        LFM2_1B,
        1_170_340_608,
        {"studio": 884_736, "lfm2": 11_108_352, "all-linear": 11_108_352},
    ),
    "lfm2_moe": (
        LFM2_8B_A1B,
        8_339_929_856,
        {"studio": 130_646_016, "lfm2": 135_462_912, "all-linear": 5_701_632},
    ),
}
TARGETS = {
    "studio": list(DEFAULT_TARGET_MODULES),
    "all-linear": ["all-linear"],
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_lfm2_total_params_match_the_model(name):
    config, total, _ = CASES[name]
    arch = extract_arch_config(SimpleNamespace(**config))
    # Norms, the depthwise conv kernel and the expert bias are not counted (under 0.01%).
    assert abs(compute_total_params(arch) - total) / total < 1e-4


@pytest.mark.parametrize("targets", ["studio", "lfm2", "all-linear"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_lfm2_lora_params_match_the_model(name, targets):
    config, _, lora = CASES[name]
    arch = extract_arch_config(SimpleNamespace(**config))
    modules = TARGETS.get(targets) or (_LFM2_MOE_DEFAULT if name == "lfm2_moe" else _LFM2_DEFAULT)
    assert compute_lora_params(arch, 16, modules) == lora[targets]


def test_lfm2_moe_dense_layers_come_from_num_dense_layers():
    arch = extract_arch_config(SimpleNamespace(**LFM2_8B_A1B))
    assert arch.dense_layer_indices == (0, 1)
