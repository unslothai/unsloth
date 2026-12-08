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


# Unsloth's Muon scales its updates to AdamW's long-run RMS of 0.2, which fits full fine-tuning and continued
# pretraining. A LoRA adapter needs about 5x that to train as fast as AdamW 8-bit, so adapter runs use the unit RMS
# target: Muon picked on the Train page trains at the same learning rate as AdamW 8-bit, and parameters Muon hands
# to AdamW (classifier heads, modules_to_save) keep that rate too.
MUON_ADAPTER_OPTIM_ARGS = "adjust_lr_fn=match_rms_adamw_unit"


def muon_optim_args(
    optim,
    *,
    adapter: bool,
    optim_args: str | None = None,
) -> str | None:
    if not adapter or str(optim or "").strip().lower() not in ("muon", "muon_8bit"):
        return optim_args
    if optim_args and "adjust_lr_fn" in optim_args:
        return optim_args
    return f"{optim_args},{MUON_ADAPTER_OPTIM_ARGS}" if optim_args else MUON_ADAPTER_OPTIM_ARGS


def is_adapter_model(model) -> bool:
    return bool(getattr(model, "peft_config", None))
