# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""unsloth/model_capabilities.py: stdlib only (Studio loads it by path), and its answers for
architectures it has never seen are the generic ones."""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "unsloth" / "model_capabilities.py"


def _load():
    spec = importlib.util.spec_from_file_location("_test_model_capabilities", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


caps = _load()


def test_imports_only_the_standard_library():
    tree = ast.parse(PATH.read_text(encoding = "utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no package-relative imports: Studio loads this file by path"
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            assert top == "__future__" or top in sys.stdlib_module_names, name


DENSE_NEW = {"model_type": "brand_new_dense", "hidden_size": 64, "num_hidden_layers": 2}
MOE_NEW = {"model_type": "brand_new_moe", "num_experts": 8, "num_experts_per_tok": 2}
NESTED_MOE_NEW = {
    "model_type": "brand_new_vlm",
    "text_config": {"model_type": "brand_new_vlm_text", "n_routed_experts": 64},
    "vision_config": {"model_type": "brand_new_vision"},
}
INKLING2 = {
    "model_type": "inkling2_loop",
    "text_config": {"model_type": "inkling2_loop_text", "num_experts": 128},
    "vision_config": {"model_type": "inkling2_vision"},
}
BNB_MOE = {**MOE_NEW, "quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": True}}


@pytest.mark.parametrize(
    "config, four_bit",
    [
        (DENSE_NEW, True),
        (MOE_NEW, False),
        (NESTED_MOE_NEW, False),
        (INKLING2, True),
        ({"model_type": "inkling2_text", "num_experts": 128}, True),
        (BNB_MOE, True),
        (None, False),
        ({}, False),
        ({"hidden_size": 64}, False),
        ("not a dict", False),
    ],
)
def test_four_bit_load(config, four_bit):
    ok, why = caps.four_bit_load(config)
    assert ok is four_bit and why


def test_model_types_and_experts_read_nested_configs():
    types = caps.model_types(NESTED_MOE_NEW)
    assert types[0] == "brand_new_vlm"
    assert set(types) == {"brand_new_vlm", "brand_new_vlm_text", "brand_new_vision"}
    assert caps.num_experts(NESTED_MOE_NEW) == 64
    assert caps.num_experts(DENSE_NEW) is None
    assert caps.num_experts({"num_experts": True}) is None


def test_capabilities_carries_every_answer():
    out = caps.capabilities(INKLING2)
    assert out["four_bit"] is True and out["num_experts"] == 128
    assert out["model_types"][0] == "inkling2_loop"


def test_inkling2_core_types_are_all_declared():
    """Core's Inkling 2 path loads experts in 4-bit itself, so every type it handles is declared here."""
    tree = ast.parse((ROOT / "unsloth" / "models" / "inkling2.py").read_text(encoding = "utf-8"))
    declared = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == "INKLING2_MODEL_TYPES" for t in node.targets)
    )
    types = {elt.value for elt in ast.walk(declared) if isinstance(elt, ast.Constant)}
    assert types and types <= caps.EXPERT_4BIT_MODEL_TYPES
