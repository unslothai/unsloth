# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""Qwen4 on-the-fly 4-bit keeps the hyper-connection Linears in 16-bit: NF4 on them alone costs Qwen4-35B-A3B
about 30% held-out perplexity, the rest of the model in NF4 about 1%."""

import ast
from pathlib import Path

VISION_PATH = Path(__file__).resolve().parents[2] / "unsloth" / "models" / "vision.py"
HC = {"input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"}


def _architecture_skip_modules():
    tree = ast.parse(VISION_PATH.read_text(encoding = "utf-8"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_architecture_skip_modules"
    )
    ns = {}
    exec(compile(ast.Module([node], []), str(VISION_PATH), "exec"), ns)
    return ns["_architecture_skip_modules"]


def test_qwen4_families_keep_hyper_connections_unquantized():
    skip = _architecture_skip_modules()
    for model_types in (
        ["qwen4_moe"],
        ["qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision"],
        ["qwen4_exp", "qwen4_exp_text"],
        ["qwen4"],
    ):
        assert HC <= set(skip(model_types)), model_types


def test_other_models_unchanged():
    skip = _architecture_skip_modules()
    for model_types in (["qwen3_5_moe"], ["qwen3_moe"], ["qwen2"], ["llama"], [], None):
        assert not HC & set(skip(model_types)), model_types


def test_hyper_connection_linears_match_the_transformers_skip_matcher():
    """transformers 5 skips a Linear only when a key matches its full name (suffix or start-anchored regex)."""
    import pytest

    utils = pytest.importorskip("transformers.quantizers.quantizers_utils")
    should_convert = getattr(utils, "should_convert_module", None)
    if should_convert is None:
        pytest.skip("transformers < 5 matches skip keys per path component")
    skip = _architecture_skip_modules()(["qwen4_moe", "qwen4_moe_text"])
    for name in (
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up",
        "model.language_model.layers.3.mlp_hyper_connection.block_inject_weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up",
    ):
        assert not should_convert(name, skip), name
    for name in (
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.0.mlp.shared_expert.down_proj",
        "model.language_model.layers.1.ple.key_proj",
    ):
        assert should_convert(name, skip), name
