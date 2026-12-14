# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""load_in_fp8 = True with fast_inference on a repo that is already FP8 (unsloth/gemma-3-1b-it-FP8-Dynamic) ran the
on-the-fly FP8 check meant for 16-bit models ("requires H100 GPUs or after"), refusing sm89, and asked vLLM to
quantize an FP8 checkpoint again. The loaders now drop the flag for such a repo, like a mapper remap does."""

import ast
import json
from pathlib import Path

import pytest

from unsloth.models import loader_utils

REPO_ROOT = Path(__file__).resolve().parents[1]

_TEXT = {
    "architectures": ["Gemma3ForCausalLM"],
    "model_type": "gemma3_text",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "num_hidden_layers": 1,
    "vocab_size": 128,
}

_CT_CHANNEL_FP8 = {
    "quant_method": "compressed-tensors",
    "format": "float-quantized",
    "config_groups": {
        "group_0": {
            "targets": ["Linear"],
            "weights": {"num_bits": 8, "type": "float", "strategy": "channel", "symmetric": True},
            "input_activations": {
                "num_bits": 8,
                "type": "float",
                "strategy": "token",
                "dynamic": True,
            },
        }
    },
    "ignore": ["lm_head"],
}


def _repo(tmp_path, name, quant):
    path = tmp_path / name
    path.mkdir()
    config = dict(_TEXT)
    if quant is not None:
        config["quantization_config"] = quant
    (path / "config.json").write_text(json.dumps(config))
    return str(path)


def test_imports_this_tree():
    assert Path(loader_utils.__file__).resolve().is_relative_to(REPO_ROOT)


@pytest.mark.parametrize(
    "quant, expected",
    [
        (_CT_CHANNEL_FP8, True),
        (
            {
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "activation_scheme": "dynamic",
            },
            True,
        ),
        (None, False),
        ({"quant_method": "bitsandbytes", "load_in_4bit": True}, False),
    ],
)
def test_prequantized_fp8_checkpoint_detection(tmp_path, quant, expected):
    repo = _repo(tmp_path, "repo", quant)
    assert loader_utils._fp8_checkpoint_is_prequantized(repo) is expected


def test_unreadable_config_is_not_prequantized(tmp_path):
    assert loader_utils._fp8_checkpoint_is_prequantized(str(tmp_path / "missing")) is False


def _gate_ifs(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "_fp8_checkpoint_is_prequantized" in ast.unparse(node.test):
            yield node


def test_both_loaders_drop_load_in_fp8_before_the_online_fp8_check():
    # FastLanguageModel and FastModel: the prequantized check sets load_in_fp8 = False, gated on fast_inference,
    # before the on-the-fly gate that calls _get_fp8_mode_and_check_settings.
    source = (REPO_ROOT / "unsloth" / "models" / "loader.py").read_text()
    tree = ast.parse(source)
    gates = list(_gate_ifs(tree))
    assert len(gates) == 2
    for gate in gates:
        assert "fast_inference" in ast.unparse(gate.test)
        assert "load_in_fp8 = False" in ast.unparse(gate)
        func = next(
            f
            for f in ast.walk(tree)
            if isinstance(f, ast.FunctionDef) and f.lineno <= gate.lineno <= f.end_lineno
        )
        check_lines = [
            n.lineno
            for n in ast.walk(func)
            if isinstance(n, ast.Call) and ast.unparse(n.func) == "_get_fp8_mode_and_check_settings"
        ]
        assert check_lines and all(gate.lineno < line for line in check_lines)
