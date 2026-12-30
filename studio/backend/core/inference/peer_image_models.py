# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The image models another computer running Unsloth, holding a key of this one, may load here."""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

from core.inference.media_model_index import MediaModelPick
from loggers import get_logger

logger = get_logger(__name__)

MAKING_IMAGE = "It is making an image right now. Try again when it is done."
MAKING_VIDEO = "It is making a video right now. Try again when it is done."
ANSWERING = "A chat is being answered there right now. Try again when it is done."
LOADING = "It is loading another model right now. Try again when it is done."
FILES_MISSING = "files_missing"


def files_missing(pick: MediaModelPick) -> dict[str, Any]:
    """The refusal of a load that would have to download. The asking computer says it in its own words."""
    from core.inference.gpu_arbiter import DIFFUSION
    from core.inference.media_locality import missing_parts

    return {
        "code": FILES_MISSING,
        "message": "Files this model needs are missing there. Load it once on the Images page of that computer.",
        "missing": missing_parts(DIFFUSION, pick),
    }


def _listed() -> dict[str, tuple[str, MediaModelPick]]:
    """{id: (label, pick)}. Two models of one name are left out: a load could not tell them apart."""
    from core.inference.chat_image_models import DRAWS, EDITS, chat_image_models
    from core.inference.model_ids import public_model_id
    from core.inference.remote_unsloth_images import model_id, model_label
    from hub.utils.gguf import extract_quant_token

    rows = []
    for model in chat_image_models(DRAWS | EDITS):
        name = model.repo_id or model.name
        filename = model.pick.gguf_filename
        gguf = model.pick.model_kind == "gguf"
        quant = extract_quant_token(filename) if filename and gguf else None
        folder = None if model.repo_id else model.pick.model_path
        label = model_label(name, filename, quant, folder)
        id = model_id({"repo_id": name, "gguf_filename": filename})
        rows.append((id, label, name, model.pick))
    seen = Counter(id for id, *_ in rows)
    same = Counter(label.lower() for _, label, *_ in rows)
    return {
        id: (
            (f"{label} ({public_model_id(name)})" if same[label.lower()] > 1 else label)[:300],
            pick,
        )
        for id, label, name, pick in rows
        if seen[id] == 1 and len(id) <= 300
    }


def listed_models(status: dict) -> list[dict[str, str]]:
    from core.inference.media_model_index import resident_is_pick
    return [
        {"id": id, "label": label}
        for id, (label, pick) in _listed().items()
        if not resident_is_pick(status, pick.model_id, pick)
    ][:500]


def find_listed(id: str) -> Optional[MediaModelPick]:
    found = _listed().get(id)
    return found[1] if found is not None else None


def may_unload() -> list[dict[str, str]]:
    """What an image load may take out of memory here, by this computer's own rules."""
    from core.inference import gpu_arbiter
    from core.inference.model_ids import public_model_id
    from utils.multi_model_settings import get_multi_model_mode

    policy = get_multi_model_mode()
    if policy == "always":  # such a load is refused instead
        return []
    slots = gpu_arbiter.resident_slots(gpu_arbiter.DIFFUSION)
    for owner in (gpu_arbiter.CHAT, gpu_arbiter.VIDEO):
        if gpu_arbiter.holds(owner) and (
            owner != gpu_arbiter.CHAT
            or gpu_arbiter.would_evict(gpu_arbiter.DIFFUSION, policy = policy)
        ):
            slots += gpu_arbiter.resident_slots(owner)
    return [
        {"kind": slot["kind"], "model": (public_model_id(slot["model"]) or "")[:300]}
        for slot in gpu_arbiter.public_slots(slots)
    ][:16]


def _going(engine: Any) -> Optional[str]:
    if engine is None:
        return None
    if engine.loading_repo_ids():
        return "loading"
    return "drawing" if (engine.generate_progress() or {}).get("active") else None


def _chat_loading() -> bool:
    from core.inference import model_slots
    from core.inference.llama_cpp import chat_load_active
    from core.inference.orchestrator import peek_inference_backend

    # chat_load_active sees GGUF loads only.
    return bool(
        chat_load_active()
        or model_slots.any_loading()
        or getattr(peek_inference_backend(), "loading_models", None)
    )


def in_use(load_token: str, queue: Any = None) -> Optional[str]:
    """Why a load asked for by another computer must wait: it never stops work that is going on here.
    Takes no arbiter lock, as the arbiter calls it while holding its own."""
    from core.inference.chat_swap_kv import other_load_preparing
    from core.inference.gpu_arbiter import DIFFUSION, VIDEO
    from core.inference.image_queue import QUEUED, RUNNING
    from core.inference.media_keepwarm import engine_if_imported
    from state import active_generations

    image, video = _going(engine_if_imported(DIFFUSION)), _going(engine_if_imported(VIDEO))
    if image == "drawing" or (queue is not None and queue.holds(QUEUED, RUNNING)):
        return MAKING_IMAGE
    if video == "drawing":
        return MAKING_VIDEO
    if "loading" in (image, video) or _chat_loading() or other_load_preparing(load_token):
        return LOADING
    if active_generations.count(include_external = False):
        return ANSWERING
    return None
