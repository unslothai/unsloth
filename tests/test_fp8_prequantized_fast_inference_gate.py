# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Already-FP8 repos must not get load_in_fp8 on fast_inference: the online FP8 check runs and vLLM re-quantizes."""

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


@pytest.mark.parametrize("algo, expected", [("FP8", True), ("NVFP4", False)])
def test_format_declared_only_in_hf_quant_config(tmp_path, algo, expected):
    repo = _repo(tmp_path, "repo", None)
    block = {"quant_algo": algo, "kv_cache_quant_algo": "FP8", "exclude_modules": ["lm_head"]}
    (tmp_path / "repo" / "hf_quant_config.json").write_text(
        json.dumps({"producer": {"name": "modelopt", "version": "0.27.0"}, "quantization": block})
    )
    assert loader_utils._fp8_checkpoint_is_prequantized(repo) is expected


def test_unreadable_config_is_not_prequantized(tmp_path):
    assert loader_utils._fp8_checkpoint_is_prequantized(str(tmp_path / "missing")) is False


def _gate_ifs(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "_fp8_checkpoint_is_prequantized" in ast.unparse(node.test):
            yield node


def test_both_loaders_drop_load_in_fp8_before_the_online_fp8_check():
    source = (REPO_ROOT / "unsloth" / "models" / "loader.py").read_text(encoding = "utf-8")
    tree = ast.parse(source)
    gates = [
        gate
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name in ("FastLanguageModel", "FastModel")
        for gate in _gate_ifs(cls)
    ]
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


@pytest.mark.parametrize(
    "prequantized, left, requested, flags, expected",
    [
        (True, False, True, (False, False, False), True),  # the caller named an FP8 repo
        (False, False, True, (False, False, False), True),  # the mapper moved the name to one
        (False, False, "block", (False, False, False), "block"),
        (False, True, True, (False, False, False), True),  # still to be quantized on the fly
        (False, False, True, (False, False, True), False),  # a -bf16 adapter base loads in 16bit
        (False, False, True, (True, False, False), False),  # 4bit left on, as by default
        (False, False, False, (True, False, False), False),
    ],
)
def test_fastmodel_delegation_repeats_the_fp8_request(
    prequantized, left, requested, flags, expected
):
    """FastModel maps the caller's name again: without the request it lands on the 16-bit copy."""
    source = (REPO_ROOT / "unsloth" / "models" / "loader.py").read_text(encoding = "utf-8")
    tree = ast.parse(source)
    flm = next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "FastLanguageModel"
    )
    gate = next(_gate_ifs(flm))
    delegations = [
        n
        for n in ast.walk(flm)
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) == "FastModel.from_pretrained"
        and n.lineno > gate.lineno
    ]
    assert len(delegations) == 1
    value = next(k.value for k in delegations[0].keywords if k.arg == "load_in_fp8")
    conflict = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_precision_flags_conflict"
    )
    scope = dict(fp8_prequantized_request = prequantized, load_in_fp8 = left, requested_fp8 = requested)
    scope.update(zip(("load_in_4bit", "load_in_8bit", "load_in_16bit"), flags))
    exec(compile(ast.Module(body = [conflict], type_ignores = []), "loader.py", "exec"), scope)
    assert eval(compile(ast.Expression(value), "loader.py", "eval"), scope) == expected


def test_mapper_sends_an_fp8_name_without_the_flag_to_16bit():
    name = "unsloth/Qwen3-VL-8B-Instruct-FP8"
    kept = loader_utils.get_model_name(name, load_in_4bit = False, load_in_fp8 = True)
    if not str(kept).lower().endswith("-fp8"):
        pytest.skip(reason = "this mapper does not list the Qwen3-VL FP8 repo")
    remapped = loader_utils.get_model_name(name, load_in_4bit = False, load_in_fp8 = False)
    assert not str(remapped).lower().endswith("-fp8")
