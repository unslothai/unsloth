# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

import unsloth  # noqa: F401

from unsloth.models import vision
from unsloth.utils import flash_impl, mfu

LAYER_TYPES = ["sliding_attention"] * 5 + ["full_attention"]
SLIDING = dict(head_dim = 256, num_key_value_heads = 8)
FULL = dict(head_dim = 512, num_key_value_heads = 1)


class AmbiguousGlobalPerLayerAttributeError(RuntimeError):
    """transformers' class subclasses RuntimeError, not AttributeError."""


class HeterogeneousConfig:
    def __init__(
        self,
        num_attention_heads = 16,
        hidden_size = 3840,
        **extra,
    ):
        self.num_hidden_layers = len(LAYER_TYPES)
        self.num_attention_heads = num_attention_heads
        self.hidden_size = hidden_size
        self.layer_types = list(LAYER_TYPES)
        self.sliding_window = 1024
        self.attention_dropout = 0.0
        self.max_position_embeddings = 4096
        self.is_heterogeneous = True
        self._per_layer = {"head_dim", "num_key_value_heads"}
        self.per_layer_config = [
            SimpleNamespace(
                num_attention_heads = num_attention_heads,
                hidden_size = hidden_size,
                **(FULL if t == "full_attention" else SLIDING),
            )
            for t in LAYER_TYPES
        ]
        self.__dict__.update(extra)

    def __getattribute__(self, key):
        if key in object.__getattribute__(self, "__dict__").get("_per_layer", ()):
            raise AmbiguousGlobalPerLayerAttributeError(f"'{key}' is a per-layer attribute")
        return object.__getattribute__(self, key)

    def get_text_config(self, decoder = False):
        return self


def _homogeneous(**overrides):
    values = dict(
        num_hidden_layers = 6,
        num_attention_heads = 16,
        num_key_value_heads = 8,
        head_dim = 256,
        hidden_size = 3840,
        layer_types = ["full_attention"] * 6,
        attention_dropout = 0.0,
        max_position_embeddings = 4096,
    )
    values.update(overrides)
    config = SimpleNamespace(**values)
    config.get_text_config = lambda decoder = False: config
    return config


def test_fake_config_raises_like_transformers():
    config = HeterogeneousConfig()
    with pytest.raises(RuntimeError):
        getattr(config, "head_dim", None)


def test_helpers_on_heterogeneous_and_homogeneous_configs():
    from unsloth.utils.per_layer_config import config_value, kv_heads_and_head_dim, per_layer_values

    config = HeterogeneousConfig()
    assert per_layer_values(config, "head_dim") == [256] * 5 + [512]
    assert config_value(config, "head_dim") == 512
    assert config_value(config, "num_key_value_heads") == 8
    assert config_value(config, "num_attention_heads") == 16
    assert kv_heads_and_head_dim(config, 16, 3840) == (8, 256)

    plain = _homogeneous()
    assert config_value(plain, "head_dim") == 256
    assert config_value(plain, "missing", "default") == "default"
    assert kv_heads_and_head_dim(plain, 16, 3840) == (8, 256)
    assert kv_heads_and_head_dim(
        _homogeneous(head_dim = None, num_key_value_heads = None), 16, 3840
    ) == (16, 240)
    assert per_layer_values(plain, "head_dim") == []


def test_mfu_attention_flops_sum_each_layer():
    config = HeterogeneousConfig()
    expected = (5 * 2 * 16 * (256 + 256) + 2 * 16 * (512 + 512)) * 4
    assert mfu.count_attention_flops_per_pair(config, gradient_checkpointing = True) == expected
    assert (
        mfu.count_attention_flops_per_pair(config, gradient_checkpointing = False)
        == expected // 4 * 3
    )


def test_mfu_and_flash_impl_handle_per_layer_num_attention_heads():
    config = HeterogeneousConfig()
    config._per_layer.add("num_attention_heads")
    config.per_layer_config = [
        SimpleNamespace(
            num_attention_heads = 32 if t == "full_attention" else 8,
            hidden_size = 3840,
            **(FULL if t == "full_attention" else SLIDING),
        )
        for t in LAYER_TYPES
    ]
    expected = (5 * 2 * 8 * (256 + 256) + 2 * 32 * (512 + 512)) * 4
    assert mfu.count_attention_flops_per_pair(config, gradient_checkpointing = True) == expected
    assert (
        mfu.count_attention_flops_per_pair(config, gradient_checkpointing = False)
        == expected // 4 * 3
    )

    # Also handle configs where global num_attention_heads is None but per_layer_config is populated.
    config_none = HeterogeneousConfig(num_attention_heads = None)
    config_none.per_layer_config = config.per_layer_config
    assert mfu.count_attention_flops_per_pair(config_none, gradient_checkpointing = True) == expected

    dropout, dims, heads, kv, window, dtype = flash_impl.model_facts(
        SimpleNamespace(config = config, dtype = torch.bfloat16)
    )
    assert (256, 256) in dims and (512, 512) in dims
    assert (heads, kv, window, dropout) == (32, 8, 1024, False)


@pytest.mark.parametrize(
    "overrides, per_layer_head_dim",
    [
        ({}, 256),
        ({"head_dim": None}, 3840 // 16),
        ({"layer_types": ["full_attention", "linear_attention"] * 3}, 256),
    ],
)
def test_mfu_attention_flops_homogeneous_unchanged(overrides, per_layer_head_dim):
    config = _homogeneous(**overrides)
    layers = sum(1 for t in config.layer_types if "linear" not in t)
    expected = 2 * layers * 16 * (per_layer_head_dim + per_layer_head_dim) * 4
    assert mfu.count_attention_flops_per_pair(config, gradient_checkpointing = True) == expected


def test_flash_model_facts_see_every_layer_head_dim():
    model = SimpleNamespace(config = HeterogeneousConfig(), dtype = torch.bfloat16)
    dropout, dims, heads, kv, window, dtype = flash_impl.model_facts(model)
    assert (256, 256) in dims and (512, 512) in dims
    assert (heads, kv, window, dropout) == (16, 8, 1024, False)


def test_flash_model_facts_homogeneous_unchanged():
    model = SimpleNamespace(config = _homogeneous(sliding_window = 512), dtype = torch.bfloat16)
    assert flash_impl.model_facts(model) == (False, [(256, 256)], 16, 8, 512, torch.bfloat16)


class _CacheModel:
    dtype = torch.bfloat16
    generation_config = None
    _previous_max_cache_length = -1

    def __init__(self, config):
        self.config = config


@pytest.mark.parametrize("heterogeneous", [True, False])
def test_static_cache_bytes_reads_the_widest_layer(heterogeneous, monkeypatch):
    monkeypatch.setattr(vision, "_compiles_decode", lambda model: False)
    config = HeterogeneousConfig() if heterogeneous else _homogeneous()
    config.is_encoder_decoder = False
    input_ids = torch.zeros(1, 10, dtype = torch.long)
    need = vision._static_cache_bytes(
        _CacheModel(config), input_ids, {"max_new_tokens": 91}, exact = False
    )
    assert need == 6 * 100 * 8 * 512 * 2


def test_real_transformers_gemma4_config():
    transformers = pytest.importorskip("transformers")
    config_class = getattr(transformers, "Gemma4TextConfig", None)
    if config_class is None:
        pytest.skip(reason = "Gemma4TextConfig needs transformers >= 5.5")
    config = config_class(
        hidden_size = 64,
        intermediate_size = 128,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        global_head_dim = 32,
        num_global_key_value_heads = 1,
        attention_k_eq_v = True,
        num_hidden_layers = 6,
        layer_types = ["sliding_attention", "sliding_attention", "full_attention"] * 2,
        vocab_size = 128,
    )
    if not getattr(config, "is_heterogeneous", False):
        pytest.skip(reason = "per-layer Gemma 4 configs need transformers >= 5.15")
    from unsloth.utils.per_layer_config import config_value, kv_heads_and_head_dim, per_layer_values

    with pytest.raises(RuntimeError):
        getattr(config, "head_dim", None)
    assert config_value(config, "head_dim") == 32
    assert sorted(set(per_layer_values(config, "head_dim"))) == [16, 32]
    assert kv_heads_and_head_dim(config, 4, 64) == (2, 16)
    expected = (4 * 2 * 4 * (16 + 16) + 2 * 2 * 4 * (32 + 32)) * 3
    assert mfu.count_attention_flops_per_pair(config, gradient_checkpointing = False) == expected
    _, dims, *_ = flash_impl.model_facts(SimpleNamespace(config = config, dtype = torch.bfloat16))
    assert (16, 16) in dims and (32, 32) in dims


def _real_gemma4_config():
    transformers = pytest.importorskip("transformers")
    config_class = getattr(transformers, "Gemma4TextConfig", None)
    if config_class is None:
        pytest.skip(reason = "Gemma4TextConfig needs transformers >= 5.5")
    config = config_class(
        hidden_size = 64,
        intermediate_size = 128,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        global_head_dim = 32,
        num_global_key_value_heads = 1,
        attention_k_eq_v = True,
        num_hidden_layers = 3,
        layer_types = ["sliding_attention", "sliding_attention", "full_attention"],
        vocab_size = 128,
    )
    if not getattr(config, "is_heterogeneous", False):
        pytest.skip(reason = "per-layer Gemma 4 configs need transformers >= 5.15")
    return config


@pytest.mark.parametrize("layer_idx, kv_heads, head_dim", [(0, 2, 16), (2, 1, 32)])
def test_packed_block_kernel_reads_the_layer_kv_heads(layer_idx, kv_heads, head_dim, monkeypatch):
    config = _real_gemma4_config()
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextDecoderLayer
    from unsloth.utils import attention_dispatch

    seen = []
    monkeypatch.setattr(
        attention_dispatch,
        "_packed_varlen_ok_eager",
        lambda index, dtype, d, heads, kv, *rest: seen.append((d, heads, kv)) or True,
    )
    monkeypatch.setattr(torch.backends.cuda, "flash_sdp_enabled", lambda: True)
    layer = Gemma4TextDecoderLayer(config, layer_idx).train()
    hidden = torch.zeros(1, 8, 64, dtype = torch.bfloat16)
    assert attention_dispatch._packed_block_kernel(layer, hidden) is True
    assert set(seen) == {(head_dim, 4, kv_heads)}


def test_dpo_prefix_share_layer_params_on_per_layer_config():
    from unsloth.models import dpo_prefix_share

    config = _real_gemma4_config()
    params = dpo_prefix_share._layer_params(SimpleNamespace(config = config))
    assert params == 2 * 64 * 4 * 16 + 2 * 64 * 2 * 16 + 3 * 64 * 128
