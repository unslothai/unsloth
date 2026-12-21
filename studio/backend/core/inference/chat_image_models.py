# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The on-device image models a chat can render with. The chat picker lists these and the chat swap
resolves names against the same list, so a listed model is one the swap can load."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

from core.inference.media_model_index import (
    IMAGE_TASK,
    MediaModelPick,
    identity_key,
    picks_by_row,
    same_identity,
)


@dataclass(frozen = True)
class ChatImageModel:
    name: str
    pick: MediaModelPick
    # The Hub repo id, for a model in the Hugging Face cache.
    repo_id: Optional[str] = None


def generator_name(model: str, filename: Optional[str]) -> str:
    """The name chat sends for a loaded model; the frontend's generatorName builds the same one."""
    return f"{model}:{filename}" if filename else model


def chat_image_models() -> list[ChatImageModel]:
    from core.inference.media_locality import is_edit_only, normalized_pick
    from hub.utils.inventory_scan import snapshot_pipeline_missing_denoiser

    models: dict[tuple[str, Optional[str]], ChatImageModel] = {}
    for info, picks in picks_by_row(IMAGE_TASK):
        repo_id = info.model_id if info.source == "hf_cache" else None
        for pick in map(normalized_pick, picks):
            key = (identity_key(repo_id or pick.model_path), pick.gguf_filename)
            if key in models or is_edit_only(pick):
                continue
            # A base repo cached only for the configs another checkpoint borrowed.
            if not pick.gguf_filename and snapshot_pipeline_missing_denoiser(Path(pick.model_path)):
                continue
            # A local model loads under its path, as from the Images page: names can repeat across folders.
            model_id = repo_id or pick.model_path
            models[key] = ChatImageModel(pick.model_id, replace(pick, model_id = model_id), repo_id)
    return sorted(models.values(), key = lambda m: (m.name.lower(), m.pick.gguf_filename or ""))


def resolve_chat_image_model(name: str) -> Optional[MediaModelPick]:
    models = chat_image_models()
    for model in models:
        if same_identity(name, generator_name(model.pick.model_path, model.pick.gguf_filename)):
            return model.pick
    named = [m for m in models if same_identity(name, generator_name(m.name, m.pick.gguf_filename))]
    return named[0].pick if len(named) == 1 else None
