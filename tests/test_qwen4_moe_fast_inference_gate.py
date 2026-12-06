# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Qwen4 MoE (qwen4_moe, Qwen4-35B-A3B) under fast_inference: the vision-model gate lets it through only with an
unsloth_zoo that serves it on vLLM's Qwen4Exp model, and its norms keep aliasing vLLM's bf16 weights."""

import ast
import os
import sys
import types
from pathlib import Path

import pytest

VISION_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "vision.py"
SOURCE = VISION_PATH.read_text(encoding = "utf-8")
TREE = ast.parse(SOURCE)


def _module_constant(name):
    for node in TREE.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found")


def _function(name):
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            namespace = {}
            exec(
                compile(ast.Module(body = [node], type_ignores = []), str(VISION_PATH), "exec"),
                namespace,
            )
            return namespace[name]
    raise AssertionError(f"{name} not found")


def _gate_if(marker):
    for node in ast.walk(TREE):
        if isinstance(node, ast.If) and marker in ast.get_source_segment(SOURCE, node.test):
            return node
    raise AssertionError(f"no if-statement testing {marker}")


def test_qwen4_moe_passes_the_vision_allowlist():
    supported = _module_constant("VLLM_SUPPORTED_VLM")
    assert "qwen4_moe" in supported and "qwen4_exp" in supported
    assert len(supported) == len(set(supported))
    # dense Qwen4 has no vLLM model
    assert "qwen4" not in supported


def test_zoo_probe_needs_the_qwen4_moe_engine_args(monkeypatch):
    probe = _function("_zoo_supports_qwen4_moe_fast_inference")
    monkeypatch.setitem(sys.modules, "unsloth_zoo.vllm_qwen4_exp", None)
    assert probe() is False
    old = types.ModuleType("unsloth_zoo.vllm_qwen4_exp")
    old.is_qwen4_exp_config = lambda config: True
    monkeypatch.setitem(sys.modules, "unsloth_zoo.vllm_qwen4_exp", old)
    assert probe() is False
    new = types.ModuleType("unsloth_zoo.vllm_qwen4_exp")
    new.qwen4_moe_vllm_engine_args = lambda *a, **k: {}
    monkeypatch.setitem(sys.modules, "unsloth_zoo.vllm_qwen4_exp", new)
    assert probe() is True


def test_old_zoo_refuses_qwen4_moe_before_loading():
    gate = _gate_if("_zoo_supports_qwen4_moe_fast_inference")
    test = compile(ast.Expression(gate.test), str(VISION_PATH), "eval")
    for fast_inference, model_types, supported, refused in (
        (True, ["qwen4_moe", "qwen4_moe_vision"], False, True),
        (True, ["qwen4_moe", "qwen4_moe_vision"], True, False),
        (False, ["qwen4_moe"], False, False),
        (True, ["qwen4_exp"], False, False),
    ):
        env = dict(
            fast_inference = fast_inference,
            model_types = model_types,
            _zoo_supports_qwen4_moe_fast_inference = lambda s = supported: s,
        )
        assert eval(test, env) is refused
    assert any(isinstance(n, ast.Raise) for n in ast.walk(gate))


@pytest.mark.parametrize(
    "fast_inference,model_types,upcast",
    [
        (True, ["qwen4_moe"], False),
        (True, ["qwen4_exp"], False),
        (False, ["qwen4_moe"], True),
        (True, ["qwen3_5_moe"], True),
    ],
)
def test_high_precision_norm_upcast_skips_shared_qwen4_moe_norms(
    monkeypatch, fast_inference, model_types, upcast
):
    gate = _gate_if("UNSLOTH_HIGH_PRECISION_LAYERNORM")
    test = compile(ast.Expression(gate.test), str(VISION_PATH), "eval")
    monkeypatch.setenv("UNSLOTH_HIGH_PRECISION_LAYERNORM", "1")
    env = {
        "os": os,
        "fast_inference": fast_inference,
        "model_types": model_types,
        "model": object(),
    }
    assert eval(test, env) is upcast
