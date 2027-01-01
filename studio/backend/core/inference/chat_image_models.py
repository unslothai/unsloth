# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Optional

from core.inference.media_model_index import (
    IMAGE_TASK,
    MediaModelPick,
    _cached_repo_file,
    identity_key,
    picks_by_row,
    same_identity,
)
from loggers import get_logger
from utils.scan_memo import in_scan_memo, memoized

logger = get_logger(__name__)

DRAWS = frozenset({"txt2img"})
EDITS = frozenset({"edit", "reference"})


@dataclass(frozen = True)
class ChatImageModel:
    name: str
    pick: MediaModelPick
    repo_id: Optional[str] = None
    # The picture to change counts as one. Only in the list of models that edit.
    max_condition_images: Optional[int] = None


def generator_name(model: str, filename: Optional[str]) -> str:
    """Keep in step with the frontend's generatorName."""
    return f"{model}:{filename}" if filename else model


def _loads_for_chat(pick: MediaModelPick, workflows: frozenset[str] = DRAWS) -> Any:
    """The family of a model that loads here and does one of ``workflows``, else None."""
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
        return None
    if workflows == EDITS and getattr(family, "layer_count", 0):
        return None
    if workflows.isdisjoint(_family_workflows(family)) or not _runs_here(pick, family, workflows):
        return None
    return family


def _runs_here(pick: MediaModelPick, family: Any, workflows: frozenset[str]) -> bool:
    from core.inference.diffusion_engine_router import refuse_diffusers_without_torch
    from core.inference.media_locality import predicted_engine
    from core.inference.openai_image_edits import can_edit

    kind = pick.model_kind or "pipeline"
    try:
        engine = predicted_engine(pick, family)
        refuse_diffusers_without_torch(family, kind, engine)
        if workflows == EDITS:
            return memoized((can_edit, engine, family.name), lambda: can_edit(engine, family))
    except (ValueError, RuntimeError):
        return False
    except Exception as exc:  # noqa: BLE001
        logger.debug("engine probe for %s failed: %s", pick.model_id, type(exc).__name__)
    return True


def _most_pictures(pick: MediaModelPick, family: Any) -> int:
    from core.inference.diffusion_conditioning import conditioning_capabilities
    from core.inference.diffusion_families import family_for_checkpoint

    own = family_for_checkpoint(family, pick.gguf_filename, pick.model_path, pick.model_id)
    return conditioning_capabilities(own, ())["max_condition_images"]


@in_scan_memo
def chat_image_models(workflows: frozenset[str] = DRAWS) -> list[ChatImageModel]:
    from core.inference.media_auto_switch import _prequant_base_as_repo
    from core.inference.media_locality import normalized_pick

    found, of_fp8_repos = [], []
    for info, picks in picks_by_row(IMAGE_TASK):
        repo_id = info.model_id if info.source == "hf_cache" else None
        for pick in map(normalized_pick, picks):
            named = _prequant_base_as_repo(pick) if repo_id else pick
            if named.model_id != pick.model_id:
                of_fp8_repos.append((named.model_id, named))
            else:
                found.append((repo_id, named))
    models: dict[tuple[str, Optional[str]], ChatImageModel] = {}
    # FP8 repositories last: a model's own files win.
    for repo_id, pick in found + of_fp8_repos:
        model_id = repo_id or pick.model_path
        key = (identity_key(model_id), pick.gguf_filename)
        if key in models or (family := _loads_for_chat(pick, workflows)) is None:
            continue
        most = _most_pictures(pick, family) if workflows == EDITS else None
        models[key] = ChatImageModel(pick.model_id, replace(pick, model_id = model_id), repo_id, most)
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
    return pick if _loads_for_chat(pick) is not None else None


def resolve_chat_image_model(name: str) -> Optional[MediaModelPick]:
    models = chat_image_models()
    for model in models:
        if same_identity(name, generator_name(model.pick.model_path, model.pick.gguf_filename)):
            return model.pick
    named = [m for m in models if same_identity(name, generator_name(m.name, m.pick.gguf_filename))]
    if named:
        return named[0].pick if len(named) == 1 else None
    return _cached_checkpoint(name)
