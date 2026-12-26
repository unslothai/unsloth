# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Attention gets hidden_states * attention_in_multiplier, Mamba the plain norm (transformers FalconH1DecoderLayer)."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from typing import Optional, Tuple

import pytest
import torch

SOURCE_PATH = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "falcon_h1.py"
FUNCTION = "FalconH1DecoderLayer_fast_forward"
HELPERS = (FUNCTION, "_attention_input")


def _rms_norm(norm, x, *args, **kwargs):
    x32 = x.float()
    x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim = True) + norm.variance_epsilon)
    return (x32 * norm.weight).to(x.dtype)


def _load_layer_forward():
    text = SOURCE_PATH.read_text(encoding = "utf-8")
    tree = ast.parse(text, filename = str(SOURCE_PATH))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    assert len(nodes) == len(HELPERS)
    namespace = {
        "torch": torch,
        "Optional": Optional,
        "Tuple": Tuple,
        "fast_rms_layernorm": _rms_norm,
        "fast_rms_layernorm_inference": _rms_norm,
        "fast_swiglu_inference": lambda mlp, x: mlp(x),
    }
    module = ast.Module(body = nodes, type_ignores = [])
    exec(compile(module, str(SOURCE_PATH), "exec"), namespace)
    return namespace[FUNCTION]


@pytest.mark.parametrize("multiplier", [0.25, 1.0])
@pytest.mark.parametrize("generation", [False, True], ids = ["training", "generation_flag"])
def test_attention_input_is_scaled_by_attention_in_multiplier(generation, multiplier):
    torch.manual_seed(0)
    hidden = 8
    seen = {}

    def mamba(hidden_states, **kwargs):
        seen["mamba"] = hidden_states.clone()
        return hidden_states * 0.5

    def self_attn(hidden_states, **kwargs):
        seen["attn"] = hidden_states.clone()
        return hidden_states + 1.0, None, None

    layer = types.SimpleNamespace(
        input_layernorm = types.SimpleNamespace(
            weight = torch.rand(hidden) + 0.5, variance_epsilon = 1e-5
        ),
        pre_ff_layernorm = types.SimpleNamespace(
            weight = torch.rand(hidden) + 0.5, variance_epsilon = 1e-5
        ),
        mamba = mamba,
        self_attn = self_attn,
        feed_forward = lambda x: x * 2.0,
        attention_in_multiplier = multiplier,
        attn_out_multiplier = 0.9,
        ssm_out_multiplier = 0.4,
    )
    if generation:
        layer._flag_for_generation = True

    x = torch.randn(1, 3, hidden)
    forward = _load_layer_forward()
    out = forward(layer, x.clone(), use_cache = generation)[0]

    normed = _rms_norm(layer.input_layernorm, x)
    torch.testing.assert_close(seen["mamba"], normed)
    torch.testing.assert_close(seen["attn"], normed * multiplier)

    mixed = (normed * 0.5) * 0.4 + (normed * multiplier + 1.0) * 0.9
    stream = x + mixed
    expected = stream + _rms_norm(layer.pre_ff_layernorm, stream) * 2.0
    torch.testing.assert_close(out, expected)


REMEDY = "does not support FalconH1.\nThe minimum required version is 4.53.0."


def _try_node(path, needle):
    text = path.read_text(encoding = "utf-8")
    for node in ast.parse(text).body:
        if isinstance(node, ast.Try) and needle in ast.get_source_segment(text, node.body[0]):
            return ast.Module(body = [node], type_ignores = [])
    raise AssertionError(f"no try block importing {needle} in {path}")


def _run_models_init_falcon_import(monkeypatch, error):
    pkg = types.ModuleType("fake_unsloth_models")
    pkg.__path__ = []
    falcon = types.ModuleType("fake_unsloth_models.falcon_h1")

    def __getattr__(name):
        raise error

    falcon.__getattr__ = __getattr__
    monkeypatch.setitem(sys.modules, "fake_unsloth_models", pkg)
    monkeypatch.setitem(sys.modules, "fake_unsloth_models.falcon_h1", falcon)
    init_path = SOURCE_PATH.with_name("__init__.py")
    namespace = {"__name__": "fake_unsloth_models", "__package__": "fake_unsloth_models"}
    exec(compile(_try_node(init_path, ".falcon_h1"), str(init_path), "exec"), namespace)
    return namespace


def test_models_init_keeps_falcon_h1_upgrade_hint(monkeypatch):
    namespace = _run_models_init_falcon_import(monkeypatch, ImportError(REMEDY))
    with pytest.raises(ImportError, match = "4.53.0"):
        namespace["FastFalconH1Model"].from_pretrained("tiiuae/Falcon-H1-0.5B-Instruct")


def test_models_init_does_not_swallow_keyboard_interrupt(monkeypatch):
    with pytest.raises(KeyboardInterrupt):
        _run_models_init_falcon_import(monkeypatch, KeyboardInterrupt())


@pytest.mark.parametrize("version, match", [("4.52.4", "4.53.0"), ("4.56.0", "falcon_h1")])
def test_falcon_h1_missing_transformers_module_raises(monkeypatch, version, match):
    transformers = types.ModuleType("transformers")
    transformers.__version__ = version
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "transformers.models", None)
    module = _try_node(SOURCE_PATH, "transformers.models.falcon_h1")
    from packaging.version import Version

    with pytest.raises(ImportError, match = match):
        exec(compile(module, str(SOURCE_PATH), "exec"), {"Version": Version})
