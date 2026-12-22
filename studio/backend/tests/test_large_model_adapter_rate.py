# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Studio starts LoRA / QLoRA at 5e-4 on language models of 7B and more, and at the recipe's rate on everything else."""

import asyncio
import json

import pytest

import routes.models as models_route
import utils.models.model_config as model_config_module
import utils.transformers_version as transformers_version
from utils.models.model_config import load_model_defaults


def _config(hidden, layers, heads, kv_heads, intermediate, vocab, **extra):
    return {
        "model_type": "llama",
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "intermediate_size": intermediate,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
        **extra,
    }


LLAMA_3B = _config(3072, 28, 24, 8, 8192, 128256, head_dim = 128, tie_word_embeddings = True)
QWEN3_4B = _config(2560, 36, 32, 8, 9728, 151936, head_dim = 128, tie_word_embeddings = True)
LLAMA_2_7B = _config(4096, 32, 32, 32, 11008, 32000)
MISTRAL_7B = _config(4096, 32, 32, 8, 14336, 32768)
LLAMA_8B = _config(4096, 32, 32, 8, 14336, 128256)
GEMMA_4_E4B = {
    "model_type": "gemma4",
    "text_config": _config(
        2560,
        42,
        8,
        2,
        10240,
        262144,
        head_dim = 256,
        tie_word_embeddings = True,
        hidden_size_per_layer_input = 256,
        vocab_size_per_layer_input = 262144,
    ),
}
QWEN3_5_9B = {
    "model_type": "qwen3_5",
    "text_config": _config(4096, 32, 32, 8, 12288, 248320, head_dim = 128),
}
# As google/gemma-3-27b-it ships it: no vocab_size.
GEMMA_3_27B = {
    "model_type": "gemma3",
    "text_config": {
        "model_type": "gemma3_text",
        "hidden_size": 5376,
        "intermediate_size": 21504,
        "num_attention_heads": 32,
        "num_hidden_layers": 62,
        "num_key_value_heads": 16,
        "head_dim": 128,
    },
}


@pytest.fixture
def picked_rate(monkeypatch):
    """The learning rate and the config.json reads of one pick on the Train page."""

    def pick(
        model,
        config,
        *,
        vision = False,
        embedding = False,
        audio = None,
    ):
        reads = []

        def _read(name, hf_token = None):
            reads.append(name)
            return config

        class _Model:
            is_lora = False
            base_model = None

        def _identify(
            cls,
            name,
            hf_token = None,
        ):
            return _Model()

        monkeypatch.setattr(models_route, "is_local_path", lambda _: False)
        monkeypatch.setattr(models_route, "resolve_cached_repo_id_case", lambda name: name)
        monkeypatch.setattr(models_route, "is_vision_model", lambda *a, **k: vision)
        monkeypatch.setattr(models_route, "is_embedding_model", lambda *a, **k: embedding)
        monkeypatch.setattr(models_route, "decision_layout", lambda *a, **k: None)
        monkeypatch.setattr(
            model_config_module, "detect_audio_type_checked", lambda *a, **k: (audio, True)
        )
        monkeypatch.setattr(models_route.ModelConfig, "from_identifier", classmethod(_identify))
        monkeypatch.setattr(models_route, "_get_max_position_embeddings", lambda _: 4096)
        monkeypatch.setattr(models_route, "_get_model_size_bytes", lambda *a, **k: 123)
        monkeypatch.setattr(transformers_version, "_load_config_json", _read)
        details = asyncio.run(
            models_route.get_model_config(
                model_name = model, hf_token = None, current_subject = "test-subject"
            )
        )
        json.dumps(details.config)
        return float(details.config["training"]["learning_rate"]), reads

    return pick


@pytest.mark.parametrize(
    "model, config, vision",
    [
        ("unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", LLAMA_8B, False),
        ("unsloth/mistral-7b-v0.3-bnb-4bit", MISTRAL_7B, False),
        ("someone/llama-2-7b-finetune", LLAMA_2_7B, False),
        ("unsloth/Qwen3.5-9B", QWEN3_5_9B, True),
        ("google/gemma-3-27b-it", GEMMA_3_27B, True),
    ],
)
def test_7b_and_more_start_at_5e_4_without_another_read(picked_rate, model, config, vision):
    rate, reads = picked_rate(model, config, vision = vision)
    assert rate == pytest.approx(5e-4)
    assert len(reads) == 1


@pytest.mark.parametrize(
    "model, config, vision, rate",
    [
        ("unsloth/Llama-3.2-3B-Instruct", LLAMA_3B, False, 1e-3),
        ("unsloth/Qwen3-4B-Instruct-2507", QWEN3_4B, False, 1e-3),
        ("unsloth/gemma-4-E4B-it", GEMMA_4_E4B, True, 1e-3),
        ("unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", {}, False, 1e-3),
        ("unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", None, False, 1e-3),
        ("someone/a-vision-model", LLAMA_8B, True, 2e-4),
        ("unsloth/gpt-oss-20b", LLAMA_8B, False, 2e-4),
    ],
)
def test_smaller_unknown_and_lower_rates_stay(picked_rate, model, config, vision, rate):
    assert picked_rate(model, config, vision = vision)[0] == pytest.approx(rate)


def test_speech_and_embedding_models_keep_their_rate(picked_rate):
    model = "unsloth/orpheus-3b-0.1-ft"
    assert picked_rate(model, LLAMA_8B, audio = "snac")[0] == pytest.approx(1e-3)
    model = "unsloth/all-MiniLM-L6-v2"
    assert picked_rate(model, LLAMA_8B, embedding = True)[0] == pytest.approx(1e-3)


def test_a_recipe_with_another_optimizer_keeps_its_rate(picked_rate, monkeypatch):
    recipe = load_model_defaults("unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit")
    recipe["training"]["optim"] = "muon"
    monkeypatch.setattr(models_route, "load_model_defaults", lambda name: recipe)
    assert picked_rate("someone/model", LLAMA_8B)[0] == pytest.approx(1e-3)
