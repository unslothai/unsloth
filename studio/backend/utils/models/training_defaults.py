# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations


def model_training_recommendations(
    config: dict, *, is_vision: bool, is_audio: bool, is_embedding: bool, is_decision: bool
) -> dict:
    # Model-picker recommendations, not user opt-outs; data/objective restrictions apply later.
    chat = not (is_embedding or is_decision or (is_audio and not is_vision))
    return {
        **config,
        "training": {
            **(config.get("training") or {}),
            "packing": chat,
            "train_on_completions": chat,
        },
    }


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
