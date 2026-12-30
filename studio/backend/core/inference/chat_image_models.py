# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

from core.inference.media_model_index import (
    IMAGE_TASK,
    MediaModelPick,
    _cached_repo_file,
    cached_checkpoints,
    identity_key,
    picks_by_row,
    same_identity,
)


DRAWS = frozenset({"txt2img"})
EDITS = frozenset({"edit", "reference"})


@dataclass(frozen = True)
class ChatImageModel:
    name: str
    pick: MediaModelPick
    repo_id: Optional[str] = None


def generator_name(model: str, filename: Optional[str]) -> str:
    """Keep in step with the frontend's generatorName."""
    return f"{model}:{filename}" if filename else model


def _loads_for_chat(pick: MediaModelPick, workflows: frozenset[str] = DRAWS) -> bool:
    from core.inference.diffusion import _family_workflows, get_diffusion_backend
    from core.inference.diffusion_content import assert_local_pick_is_dit

    path, filename = pick.model_path, pick.gguf_filename
    try:
        # Judge the on-disk header: the loader would go by the repo name.
        if filename and (cached := _cached_repo_file(path, filename)):
            assert_local_pick_is_dit(str(cached.parent), cached.name, "image")
        family = get_diffusion_backend().validate_load_request(
            path, gguf_filename = filename, model_kind = pick.model_kind or "pipeline"
        )
    except Exception:  # noqa: BLE001 -- whatever the loader refuses is not offered
        return False
    return not workflows.isdisjoint(_family_workflows(family)) and _runs_here(pick)


def _runs_here(pick: MediaModelPick) -> bool:
    """False for a checkpoint only PyTorch runs, on a computer without it or without a GPU it can use."""
    from core.inference.media_locality import detected_image_family, predicted_engine
    from core.inference.sd_cpp_engine import ENGINE_DIFFUSERS
    from core.inference.torch_free import torch_absent

    family = detected_image_family(pick)
    if family is None:
        return True
    try:
        engine = predicted_engine(pick, family)
    except ValueError:
        return False
    return engine != ENGINE_DIFFUSERS or not torch_absent()


def chat_image_models(workflows: frozenset[str] = DRAWS) -> list[ChatImageModel]:
    from core.inference.media_locality import normalized_pick

    models: dict[tuple[str, Optional[str]], ChatImageModel] = {}
    for info, picks in picks_by_row(IMAGE_TASK):
        repo_id = info.model_id if info.source == "hf_cache" else None
        for pick in map(normalized_pick, picks):
            key = (identity_key(repo_id or pick.model_path), pick.gguf_filename)
            if key in models or not _loads_for_chat(pick, workflows):
                continue
            model_id = repo_id or pick.model_path
            models[key] = ChatImageModel(pick.model_id, replace(pick, model_id = model_id), repo_id)
    for repo_id, filename in cached_checkpoints(IMAGE_TASK):
        key = (identity_key(repo_id), filename)
        pick = MediaModelPick(repo_id, repo_id, filename, "single_file")
        if key not in models and _loads_for_chat(pick, workflows):
            models[key] = ChatImageModel(repo_id, pick, repo_id)
    return sorted(models.values(), key = lambda m: (m.name.lower(), m.pick.gguf_filename or ""))


def _cached_checkpoint(name: str) -> Optional[MediaModelPick]:
    from utils.paths.path_utils import is_network_or_device_path

    repo_id, _, filename = name.partition(":")
    # Before the cache lookup stats the filename: on Windows, a UNC name authenticates over SMB.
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
