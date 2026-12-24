# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

# From 7B up the recipes' shared LoRA rate of 1e-3 overshoots on narrow data: 5e-4 reached a lower held-out loss on
# Llama 3.1 8B and Mistral 7B. Llama 2 7B counts 6.7B, so the line sits below it.
ADAPTER_LEARNING_RATE = 1e-3
LARGE_MODEL_ADAPTER_LEARNING_RATE = 5e-4
LARGE_MODEL_MIN_PARAMS = 6_500_000_000


def language_model_params(model_config: Optional[dict]) -> Optional[int]:
    """Parameters of the language model a raw config.json describes, None when it does not say. Gemma's per-layer
    embedding tables are left out: they make an E4B look like a 7B."""

    def namespace(value):
        if isinstance(value, dict):
            return SimpleNamespace(**{k: namespace(v) for k, v in value.items()})
        return value

    try:
        from utils.hardware.vram_estimation import compute_total_params, extract_arch_config

        config = namespace(model_config)
        text = getattr(config, "text_config", None) or config
        # Google's Gemma 3 configs omit vocab_size: count the layers alone rather than nothing.
        if getattr(text, "vocab_size", None) is None:
            text.vocab_size = 0
        arch = extract_arch_config(config)
        tables = (
            arch.vocab_size_per_layer_input
            * arch.hidden_size_per_layer_input
            * arch.num_hidden_layers
        )
        return int(compute_total_params(arch) - tables)
    except Exception:
        return None


def _takes_large_model_rate(training: dict, num_params: Optional[int]) -> bool:
    try:
        return (
            num_params is not None
            and num_params >= LARGE_MODEL_MIN_PARAMS
            and float(training["learning_rate"]) == ADAPTER_LEARNING_RATE
            and str(training.get("optim", "")).startswith("adamw")
        )
    except (KeyError, TypeError, ValueError):
        return False


def model_training_recommendations(
    config: dict,
    *,
    is_vision: bool,
    is_audio: bool,
    is_embedding: bool,
    is_decision: bool,
    num_params: Optional[int] = None,
) -> dict:
    # Model-picker recommendations, not user opt-outs; data/objective restrictions apply later.
    chat = not (is_embedding or is_decision or (is_audio and not is_vision))
    training = {
        **(config.get("training") or {}),
        "packing": chat,
        "train_on_completions": chat,
    }
    if chat and _takes_large_model_rate(training, num_params):
        training["learning_rate"] = LARGE_MODEL_ADAPTER_LEARNING_RATE
    return {**config, "training": training}


# default.yaml's 1e-3 was only measured on text: non-text models with no recipe, or no readable config.json, keep 2e-4.
NON_TEXT_FALLBACK_TRAINING = {"optim": "adamw_8bit", "learning_rate": 2e-4}


def non_text_fallback_defaults(
    config: dict,
    *,
    is_vision: bool,
    is_audio: bool,
    is_embedding: bool,
    modality_known: bool = True,
) -> dict:
    if modality_known and not (is_vision or is_audio or is_embedding):
        return config
    return {
        **config,
        "training": {**(config.get("training") or {}), **NON_TEXT_FALLBACK_TRAINING},
    }
