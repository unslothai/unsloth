# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
from typing import Optional

MEDIA_CHAT_TOOLS = frozenset({"generate_image", "edit_picture", "generate_video"})
PICTURE_CHAT_TOOLS = MEDIA_CHAT_TOOLS - {"generate_video"}

# A small model drew changed pictures for nearly every question about a photo; this answers in words instead.
ANSWER_QUESTION = "answer_question"
_ANSWER_QUESTION_TOOL = {
    "type": "function",
    "function": {
        "name": ANSWER_QUESTION,
        "description": "Answer a question about a picture of this chat or about anything else. Use this whenever the "
        "user asks something and does not want a picture made or changed.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

# Not an "Error: ..." text: the loop would tell the model to try another way, and draw a new picture.
CANNOT_EDIT = (
    "The image model in use makes new pictures only and cannot change one. No picture was made. Do not call another "
    "tool: tell the user this in text, and that a model that can edit is picked on the Images page."
)

_TOOL_TASKS = (("generate_image", "text-to-image"), ("generate_video", "text-to-video"))

# Tools hand generation coroutines to the server's loop, never to their own.
_server_loop: Optional[asyncio.AbstractEventLoop] = None


def remember_server_loop(loop: asyncio.AbstractEventLoop) -> None:
    global _server_loop
    _server_loop = loop


def server_loop() -> Optional[asyncio.AbstractEventLoop]:
    loop = _server_loop
    if loop is None or loop.is_closed():
        return None
    return loop


def media_chat_status(task: str) -> Optional[dict]:
    from hub.services.models import account_access
    from routes.inference import _resident_media_status

    status = _resident_media_status(task)
    if status is None:
        return None
    if account_access.managed_account():
        modality = "diffusion" if task == "text-to-image" else "video"
        try:
            account_access.require_media_generation_access(status, modality)
        except Exception:  # noqa: BLE001 - a refused account is simply not offered the tool
            return None
    return status


def _workflows_after_swap() -> list[str]:
    from core.inference.chat_media_swap import named_image_model
    from core.inference.diffusion import _family_workflows
    from core.inference.diffusion_families import detect_family

    name = named_image_model()
    family = detect_family(name) if name else None
    return _family_workflows(family) if family else ["txt2img", "edit"]


def edits_after_swap() -> bool:
    """Whether the model a swap would load can change a picture with the engine that opens it."""
    from core.inference.chat_media_swap import (
        default_image_model,
        request_image_build,
        resolve_swap_pick,
    )
    from core.inference.generate_image_tool import edit_workflow
    from core.inference.media_locality import (
        detected_image_family,
        normalized_pick,
        predicted_engine,
    )
    from core.inference.openai_image_edits import can_edit

    if edit_workflow(_workflows_after_swap()) is None:
        return False
    name = default_image_model()
    pick = resolve_swap_pick(name) if name else None
    if pick is None or (family := detected_image_family(pick := normalized_pick(pick))) is None:
        return True
    build = request_image_build.get()
    by_hand = build if pick.gguf_filename and build in ("diffusers", "sd_cpp") else None
    try:
        return can_edit(predicted_engine(pick, family, engine = by_hand), family)
    except ValueError:
        # No engine here loads it; the swap says why.
        return True


def offered_media_chat_tools(enabled_tools) -> list[dict]:
    from core.inference.chat_media_swap import (
        chat_can_swap,
        default_image_model,
        request_image_model,
    )
    from core.inference.generate_image_tool import (
        connected_edit_workflow,
        connected_image_schema,
        edit_picture_schema,
        generate_image_schema,
        is_studio_connection,
        offers_txt2img,
        swap_loras,
    )
    from core.inference.generate_video_tool import generate_video_schema
    from core.inference.hosted_images import parse_generator

    tools: list[dict] = []
    for name, task in _TOOL_TASKS:
        if name not in enabled_tools:
            continue
        if name == "generate_video":
            status = media_chat_status(task)
            if status is not None and status.get("h3_task") != "ref2va":
                tools.append(generate_video_schema(status))
            continue
        connected = parse_generator(request_image_model.get())
        if connected is not None:
            provider, model = connected
            workflow = connected_edit_workflow(model, studio = is_studio_connection(provider))
            tools.append(connected_image_schema(model, workflow is not None))
        else:
            status = media_chat_status(task)
            swapping = status is None
            if swapping:
                if not chat_can_swap():
                    continue
                status = {"workflows": _workflows_after_swap()}
            if offers_txt2img(status):
                offers = swap_loras(default_image_model()) if swapping else None
                tools.append(generate_image_schema(status, offers))
        if editing := edit_picture_schema():
            tools.extend((editing, _ANSWER_QUESTION_TOOL))
    return tools
