# SPDX-License-Identifier: AGPL-3.0-only
"""Gemma 3 keeps its decoder on flex_attention while its SigLIP vision tower runs SDPA."""

from types import SimpleNamespace

import pytest

import unsloth  # noqa: F401
from transformers import (
    Gemma3Config,
    Gemma3ForCausalLM,
    Gemma3ForConditionalGeneration,
    Gemma3TextConfig,
)
from transformers.utils import import_utils

from unsloth.models import _utils

A100 = 166912


@pytest.fixture
def a100(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ENABLE_FLEX_ATTENTION", "1")
    monkeypatch.delenv("UNSLOTH_VISION_TOWER_SDPA", raising = False)
    monkeypatch.setattr(import_utils, "is_torch_flex_attn_available", lambda: True, raising = False)
    monkeypatch.setattr(_utils, "HAS_FLASH_ATTENTION", False)
    monkeypatch.setattr(_utils, "_flex_attention_gpu_is_supported", lambda: True)
    monkeypatch.setattr(_utils.torch.version, "hip", None, raising = False)
    monkeypatch.setattr(_utils.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(_utils.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        _utils.torch.cuda,
        "get_device_properties",
        lambda index = 0: SimpleNamespace(shared_memory_per_block_optin = A100),
    )
    monkeypatch.setattr(_utils.torch.cuda, "get_device_capability", lambda index = 0: (8, 0))


def _vlm_config():
    return Gemma3Config(
        text_config = dict(
            hidden_size = 64,
            intermediate_size = 128,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 256,
            vocab_size = 512,
        ),
        vision_config = dict(
            hidden_size = 72,
            intermediate_size = 144,
            num_hidden_layers = 2,
            num_attention_heads = 2,
            image_size = 56,
            patch_size = 14,
        ),
    )


def test_vision_tower_runs_sdpa_while_the_decoder_keeps_flex(a100):
    config = _vlm_config()
    impl = _utils.resolve_attention_implementation(
        Gemma3ForConditionalGeneration, config, supports_sdpa = False
    )
    assert impl == {"": "flex_attention", "text_config": "flex_attention", "vision_config": "sdpa"}
    assert config.text_config._attn_implementation == "flex_attention"
    assert config.vision_config._attn_implementation == "sdpa"


def test_kill_switch_keeps_the_vision_tower_on_flex(a100, monkeypatch):
    monkeypatch.setenv("UNSLOTH_VISION_TOWER_SDPA", "0")
    config = _vlm_config()
    assert (
        _utils.resolve_attention_implementation(
            Gemma3ForConditionalGeneration, config, supports_sdpa = False
        )
        == "flex_attention"
    )
    assert config.vision_config._attn_implementation == "flex_attention"


def test_text_only_gemma3_is_unchanged(a100):
    config = Gemma3TextConfig(
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 256,
        vocab_size = 512,
    )
    assert (
        _utils.resolve_attention_implementation(Gemma3ForCausalLM, config, supports_sdpa = False)
        == "flex_attention"
    )


@pytest.fixture
def t4(a100, monkeypatch):
    # Turing: no flex (below Ampere) and gemma3 is SDPA-excluded, so the decoder lands on eager.
    monkeypatch.setattr(_utils, "_flex_attention_gpu_is_supported", lambda: False)
    monkeypatch.setattr(
        _utils.torch.cuda,
        "get_device_properties",
        lambda index = 0: SimpleNamespace(shared_memory_per_block_optin = 65536),
    )
    monkeypatch.setattr(_utils.torch.cuda, "get_device_capability", lambda index = 0: (7, 5))


def test_pre_ampere_eager_decoder_keeps_an_sdpa_vision_tower(t4):
    config = _vlm_config()
    _utils.resolve_attention_implementation(
        Gemma3ForConditionalGeneration, config, supports_sdpa = False
    )
    assert config.text_config._attn_implementation == "eager"
    assert config.vision_config._attn_implementation == "sdpa"


def test_pre_ampere_kill_switch_keeps_every_tower_eager(t4, monkeypatch):
    monkeypatch.setenv("UNSLOTH_VISION_TOWER_SDPA", "0")
    config = _vlm_config()
    assert (
        _utils.resolve_attention_implementation(
            Gemma3ForConditionalGeneration, config, supports_sdpa = False
        )
        == "eager"
    )
    assert config.vision_config._attn_implementation == "eager"


def test_pre_ampere_text_only_gemma3_stays_eager(t4):
    config = Gemma3TextConfig(
        hidden_size = 64,
        intermediate_size = 128,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 256,
        vocab_size = 512,
    )
    assert (
        _utils.resolve_attention_implementation(Gemma3ForCausalLM, config, supports_sdpa = False)
        == "eager"
    )


def _t4_model():
    config = _vlm_config()
    _utils.resolve_attention_implementation(
        Gemma3ForConditionalGeneration, config, supports_sdpa = False
    )
    return SimpleNamespace(config = config)


def test_pre_ampere_frozen_tower_goes_back_to_eager(t4):
    model = _t4_model()
    assert _utils._pre_ampere_frozen_tower_keeps_eager(model, finetune_vision_layers = False)
    assert model.config.vision_config._attn_implementation == "eager"
    assert model.config.text_config._attn_implementation == "eager"


def test_pre_ampere_trained_tower_keeps_sdpa(t4):
    model = _t4_model()
    assert not _utils._pre_ampere_frozen_tower_keeps_eager(model, finetune_vision_layers = True)
    assert model.config.vision_config._attn_implementation == "sdpa"


def test_pre_ampere_frozen_tower_sdpa_on_request(t4, monkeypatch):
    model = _t4_model()
    monkeypatch.setenv("UNSLOTH_VISION_TOWER_SDPA", "1")
    assert not _utils._pre_ampere_frozen_tower_keeps_eager(model, finetune_vision_layers = False)
    assert model.config.vision_config._attn_implementation == "sdpa"


def test_ampere_frozen_tower_keeps_sdpa(a100):
    config = _vlm_config()
    _utils.resolve_attention_implementation(
        Gemma3ForConditionalGeneration, config, supports_sdpa = False
    )
    model = SimpleNamespace(config = config)
    assert not _utils._pre_ampere_frozen_tower_keeps_eager(model, finetune_vision_layers = False)
    assert config.vision_config._attn_implementation == "sdpa"
