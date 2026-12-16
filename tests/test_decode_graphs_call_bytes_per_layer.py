# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Decode-graph call sizing must not read head_dim / num_key_value_heads globally.

transformers >= 5.15 builds Gemma 4 with a per_layer_config and raises
AmbiguousGlobalPerLayerAttributeError (a RuntimeError, so a getattr default does not catch it)
on those reads. _call_bytes catches AttributeError/TypeError/ValueError only, so the RuntimeError
escaped instead of returning (None, None, None) or sizing from the widest layer like the other
per-layer readers fixed for #22362."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from decode_graphs_by_path import (
    load_decode_graphs,
)  # tests/_shared, on sys.path via tests/conftest.py


def _call_bytes():
    return load_decode_graphs("_unsloth_decode_graphs_call_bytes")._call_bytes


class AmbiguousGlobalPerLayerAttributeError(RuntimeError):
    """transformers' class subclasses RuntimeError, not AttributeError."""


class HeterogeneousConfig:
    """Refuses global reads of per-layer fields, like a transformers >= 5.15 Gemma 4 config."""

    def __init__(self):
        self.num_hidden_layers = 6
        self.hidden_size = 3840
        self.num_attention_heads = 16
        self.intermediate_size = 2048
        self.vocab_size = 32000
        self._per_layer = {"head_dim", "num_key_value_heads"}
        self.per_layer_config = [SimpleNamespace(head_dim = 256, num_key_value_heads = 8)] * 5 + [
            SimpleNamespace(head_dim = 512, num_key_value_heads = 1)
        ]

    def __getattribute__(self, key):
        if key in object.__getattribute__(self, "__dict__").get("_per_layer", ()):
            raise AmbiguousGlobalPerLayerAttributeError(f"'{key}' is a per-layer attribute")
        return object.__getattribute__(self, key)


def _expected(kv_heads, head_dim):
    rows = 768
    kv = 6 * rows * 2 * 2 * kv_heads * head_dim * 2
    work = 2 * 10 * (4 * 3840 + 3 * 2048 + 2 * 16 * head_dim) * 2 + 2 * 32000 * 4
    return rows, kv, work


def test_call_bytes_sizes_from_the_widest_layer_on_a_heterogeneous_config():
    call_bytes = _call_bytes()
    # Sliding layers carry the widest K/V row (8 heads x 256), ahead of the full layers (1 x 512).
    assert call_bytes(HeterogeneousConfig(), 2, 10, torch.bfloat16, 512) == _expected(8, 256)


def test_call_bytes_homogeneous_config_unchanged():
    call_bytes = _call_bytes()
    config = SimpleNamespace(
        num_hidden_layers = 6,
        hidden_size = 3840,
        num_attention_heads = 16,
        num_key_value_heads = 8,
        head_dim = 256,
        intermediate_size = 2048,
        vocab_size = 32000,
    )
    assert call_bytes(config, 2, 10, torch.bfloat16, 512) == _expected(8, 256)


def test_call_bytes_real_gemma4_config_when_heterogeneous():
    transformers = pytest.importorskip("transformers")
    config_class = getattr(transformers, "Gemma4TextConfig", None)
    if config_class is None:
        pytest.skip("this transformers has no Gemma4TextConfig")
    config = config_class(
        hidden_size = 3840,
        intermediate_size = 2048,
        num_attention_heads = 16,
        num_key_value_heads = 8,
        head_dim = 256,
        global_head_dim = 512,
        num_global_key_value_heads = 1,
        num_hidden_layers = 6,
        layer_types = ["sliding_attention"] * 5 + ["full_attention"],
        vocab_size = 32000,
    )
    if not getattr(config, "is_heterogeneous", False):
        pytest.skip("this transformers keeps Gemma 4 homogeneous (< 5.15)")
    pairs = [(layer.num_key_value_heads, layer.head_dim) for layer in config.per_layer_config]
    kv_heads, head_dim = max(pairs, key = lambda pair: pair[0] * pair[1])
    assert _call_bytes()(config, 2, 10, torch.bfloat16, 512) == _expected(kv_heads, head_dim)


def test_bare_file_path_load_still_imports():
    path = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_decode_graphs.py"
    spec = importlib.util.spec_from_file_location("_unsloth_decode_graphs_bare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "_call_bytes")
