# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which layers get LoRA when a model with an audio tower trains on audio and some layer switches are off."""

from __future__ import annotations

import re

_AUDIO = re.compile(r"audio|(?:^|\.)apm(?:\.|$)")
_VISION = re.compile(r"vision|visual|image|(?:^|\.)(?:vpm|resampler)(?:\.|$)")
_LANGUAGE = re.compile(r"language|text|(?:^|\.)(?:lm_head|llm|tts)(?:\.|$)|^(?:model\.)?layers\.")
_ATTENTION_LEAVES = frozenset({"q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "qkv"})
_MLP_LEAVES = frozenset({"gate_proj", "up_proj", "down_proj", "fc1", "fc2", "w1", "w2", "w3"})


def _part(name: str, sees_images: bool) -> str:
    if _AUDIO.search(name):
        return "audio"
    if _VISION.search(name):
        return "vision"
    # Granite Speech calls its audio tower `encoder` and `projector`.
    return "language" if sees_images or _LANGUAGE.search(name) else "audio"


def _parts_regex(model, off: set) -> str | None:
    """Matches every module of the parts in `off`, as whole subtrees where nothing else lives in them."""
    owners = [
        name
        for name, module in model.named_modules()
        if name and next(module.parameters(recurse = False), None) is not None
    ]
    sees_images = any(_part(name, True) == "vision" for name in owners)
    prefixes = lambda name: [name[: m.start()] for m in re.finditer(r"\.|$", name)]  # noqa: E731
    kept, dropped = set(), []
    for name in owners:
        if _part(name, sees_images) in off:
            dropped.append(name)
        else:
            kept.update(prefixes(name))
    roots = sorted({next(p for p in prefixes(name) if p not in kept) for name in dropped})
    if not roots:
        return None
    return r"(?:" + "|".join(map(re.escape, roots)) + r")(?:\..*)?"


def audio_lora_kwargs(
    model, target_modules, *, vision: bool, language: bool, audio: bool, attention: bool, mlp: bool
) -> dict:
    """get_peft_model arguments that train what a run with every switch on trains, less the parts switched off."""
    if target_modules:
        off = (_ATTENTION_LEAVES if not attention else set()) | (_MLP_LEAVES if not mlp else set())
        target_modules = [name for name in target_modules if name.rsplit(".", 1)[-1] not in off]
        if not target_modules:
            raise ValueError("Nothing to train: every target module is switched off.")
    off = {
        part
        for part, on in (("vision", vision), ("language", language), ("audio", audio))
        if not on
    }
    by_switches = not target_modules
    # Alone, a vision tower also trains the layers that core adds for vision-only runs.
    only_vision = by_switches and off == {"language", "audio"}
    return {
        "target_modules": target_modules or None,
        "finetune_vision_layers": True,
        "finetune_language_layers": not only_vision,
        "finetune_audio_layers": by_switches and not only_vision,
        "finetune_attention_modules": attention or not by_switches,
        "finetune_mlp_modules": mlp or not by_switches,
        "exclude_modules": _parts_regex(model, off) if off else None,
    }
