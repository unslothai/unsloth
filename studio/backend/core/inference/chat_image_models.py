# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The on-device image models chat can render with: the list its picker shows and its swap resolves against."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

from core.inference.media_model_index import (
    IMAGE_TASK,
    MediaModelPick,
    _cached_repo_file,
    identity_key,
    picks_by_row,
    same_identity,
)


@dataclass(frozen = True)
class ChatImageModel:
    name: str
    pick: MediaModelPick
    repo_id: Optional[str] = None


def generator_name(model: str, filename: Optional[str]) -> str:
    """The name chat sends for a loaded model; the frontend's generatorName builds the same one."""
    return f"{model}:{filename}" if filename else model


def _loads_for_chat(pick: MediaModelPick) -> bool:
    """Asks the loader, so the list has no idea of its own about what loads."""
    from core.inference.diffusion import _family_workflows, get_diffusion_backend
    from core.inference.diffusion_content import assert_local_pick_is_dit

    path, filename = pick.model_path, pick.gguf_filename
    try:
        # The loader judges a Hub GGUF by its repo name; here the file is on disk, so its header answers.
        if filename and (cached := _cached_repo_file(path, filename)):
            assert_local_pick_is_dit(str(cached.parent), cached.name, "image")
        family = get_diffusion_backend().validate_load_request(
            path, gguf_filename = filename, model_kind = pick.model_kind or "pipeline"
        )
    except Exception:  # noqa: BLE001 -- whatever the loader refuses is not offered
        return False
    return "txt2img" in _family_workflows(family)


def chat_image_models() -> list[ChatImageModel]:
    from core.inference.media_locality import normalized_pick

    models: dict[tuple[str, Optional[str]], ChatImageModel] = {}
    for info, picks in picks_by_row(IMAGE_TASK):
        repo_id = info.model_id if info.source == "hf_cache" else None
        for pick in map(normalized_pick, picks):
            key = (identity_key(repo_id or pick.model_path), pick.gguf_filename)
            if key in models or not _loads_for_chat(pick):
                continue
            # A local model loads under its path, as from the Images page: names can repeat across folders.
            model_id = repo_id or pick.model_path
            models[key] = ChatImageModel(pick.model_id, replace(pick, model_id = model_id), repo_id)
    return sorted(models.values(), key = lambda m: (m.name.lower(), m.pick.gguf_filename or ""))


def _cached_checkpoint(name: str) -> Optional[MediaModelPick]:
    """A single file in the Hub cache: the scan misses one whose repo does not say it is an image model."""
    from utils.paths.path_utils import is_network_or_device_path

    repo_id, _, filename = name.partition(":")
    # The cache lookup joins and stats the filename, and on Windows a UNC one authenticates over SMB.
    if not filename.lower().endswith(".safetensors") or is_network_or_device_path(filename):
        return None
    if not _cached_repo_file(repo_id, filename):
        return None
    pick = MediaModelPick(repo_id, repo_id, filename, "single_file")
    return pick if _loads_for_chat(pick) else None


def resolve_chat_image_model(name: str) -> Optional[MediaModelPick]:
    models = chat_image_models()
    for model in models:
        if same_identity(name, generator_name(model.pick.model_path, model.pick.gguf_filename)):
            return model.pick
    named = [m for m in models if same_identity(name, generator_name(m.name, m.pick.gguf_filename))]
    if named:
        return named[0].pick if len(named) == 1 else None
    return _cached_checkpoint(name)
