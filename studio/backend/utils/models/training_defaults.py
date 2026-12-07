# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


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


# default.yaml is a text recipe on Muon. Muon lost to AdamW 8-bit on Whisper and on image training and was not
# measured on other non-text models, so those keep the AdamW recipe when they have no recipe of their own.
NON_TEXT_FALLBACK_TRAINING = {"optim": "adamw_8bit", "learning_rate": 2e-4}


def non_text_fallback_defaults(
    config: dict, *, is_vision: bool, is_audio: bool, is_embedding: bool
) -> dict:
    if not (is_vision or is_audio or is_embedding):
        return config
    return {
        **config,
        "training": {**(config.get("training") or {}), **NON_TEXT_FALLBACK_TRAINING},
    }
