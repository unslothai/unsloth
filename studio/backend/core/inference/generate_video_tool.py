# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chat tool: a clip on the loaded video model; never loads, switches or unloads one."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import shutil
import threading
import time
from typing import Any, Optional

from loggers import get_logger

logger = get_logger(__name__)

NOT_LOADED_MSG = (
    "Error: no video model is loaded in Unsloth Studio. "
    "Load one on the Video page, then try again."
)
BUSY_MSG = "Error: another video is rendering in Unsloth Studio; try again when it finishes."
STOPPED_MSG = "Error: video generation was stopped."
# Not "Error: ...": two of these would end the reply as if both clips had failed.
STILL_RENDERING_MSG = "The video is still rendering. Do not order it again; tell the user to find it on the Video page when it finishes."
STILL_RENDERING_TEMPORARY_MSG = (
    "The video is still rendering. Do not order it again. This chat is temporary, so the Video page lists the clip "
    "only after the chat is saved."
)
OTHER_ACCOUNT_MSG = (
    "Error: another account is generating on the video model. Try again when it finishes."
)
NO_LOOP_MSG = "Error: Unsloth Studio could not reach its server loop to run this tool. Try again."
NO_PROMPT_MSG = "Error: generate_video needs a prompt."

_DEFAULT_TIMEOUT_S = 900.0
_CREATE_TIMEOUT_S = 60.0
_STOP_WAIT_S = 30.0
_POLL_S = 1.0

_DESCRIPTION = (
    "Generate one short video clip with the video model loaded in Unsloth Studio. Write the full "
    "prompt yourself from the user's request: subject, motion, setting, style and camera. Length "
    "and size default to the loaded model's own settings. It never loads or unloads a model."
)


_FIRST_FRAME = {
    "type": "string",
    "enum": ["newest"],
    "description": "newest starts the clip on the last picture of this chat, such as the photo the user attached. "
    "Needed to animate that picture or to make a video of it. Leave it out for a clip of something else.",
}


def _seed_supported() -> bool:
    from models.inference import VideoJobCreateRequest
    return "seed" in VideoJobCreateRequest.model_fields


def _number_text(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def generate_video_schema(status: dict) -> dict:
    from core.inference.generate_image_tool import _newest_picture

    description = _DESCRIPTION
    defaults = (status or {}).get("defaults") or {}
    durations = [_number_text(d) for d in defaults.get("duration_presets") or []]
    sizes = [f"{p[0]}x{p[1]}" for p in defaults.get("resolution_presets") or [] if len(p) == 2]
    if durations:
        description += f" This model offers clips of {', '.join(durations)} seconds."
    if sizes:
        description += f" Its sizes include {', '.join(sizes[:4])}."
    offer_frame = bool((status or {}).get("supports_first_frame")) and _newest_picture() is not None
    if offer_frame:
        description += (
            " When the user wants a picture of this chat animated, a photo they attached or one made here, "
            'set first_frame to "newest": the clip then starts on that very picture.'
        )
    if (status or {}).get("prompt_hint"):
        description += " " + str(status["prompt_hint"])
    properties: dict = {
        "prompt": {"type": "string", "description": "Full description of the clip to render"},
        **({"first_frame": dict(_FIRST_FRAME)} if offer_frame else {}),
        "seconds": {"type": "number", "description": "Clip length in seconds (optional)"},
        "width": {"type": "integer", "description": "Width in pixels (optional, with height)"},
        "height": {"type": "integer", "description": "Height in pixels (optional, with width)"},
    }
    if _seed_supported():
        properties["seed"] = {"type": "integer", "description": "Seed to repeat a clip (optional)"}
    return {
        "type": "function",
        "function": {
            "name": "generate_video",
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": ["prompt"]},
        },
    }


def _http_message(exc) -> str:
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        inner = detail.get("error")
        if isinstance(inner, dict) and inner.get("message"):
            return str(inner["message"])
        if detail.get("message"):
            return str(detail["message"])
    return str(detail or exc)


def run_generate_video(
    arguments: dict,
    *,
    workdir: str,
    cancel_event = None,
    timeout: Optional[float] = None,
) -> str:
    try:
        return _run(
            arguments if isinstance(arguments, dict) else {}, workdir, cancel_event, timeout
        )
    except Exception as exc:  # noqa: BLE001 - a tool result, never a crashed tool loop
        logger.warning("generate_video failed: %s", exc, exc_info = True)
        return f"Error: video generation failed: {exc}"


def _still_rendering() -> str:
    from core.inference.temporary_media import temporary_chat
    return STILL_RENDERING_MSG if temporary_chat.get() is None else STILL_RENDERING_TEMPORARY_MSG


def _run(arguments: dict, workdir: str, cancel_event, timeout: Optional[float]) -> str:
    from fastapi import HTTPException

    from core.inference import media_keepwarm
    from core.inference.gpu_arbiter import VIDEO, GpuBusyForAnotherAccountError
    from core.inference.media_chat_tools import media_chat_status, server_loop
    from core.inference.video_families import VIDEO_GENERATION_BUSY_MSG
    from models.inference import VideoJobCreateRequest
    from utils.account_context import arun_as, current_account, run_as

    prompt = str(arguments.get("prompt") or "").strip()
    if not prompt:
        return NO_PROMPT_MSG
    acct = current_account()
    loop = server_loop()
    if loop is None:
        return NO_LOOP_MSG
    if cancel_event is not None and cancel_event.is_set():
        return STOPPED_MSG
    status = run_as(acct, media_chat_status, "text-to-video")
    if status is None:
        return NOT_LOADED_MSG

    fields: dict = {"prompt": prompt}
    reference = None
    if arguments.get("first_frame") not in (None, ""):
        import re

        from core.inference.generate_image_tool import _edit_fields, _newest_picture

        if not status.get("supports_first_frame"):
            return "Error: the loaded video model cannot start on a picture."
        if arguments["first_frame"] != "newest":
            return 'Error: first_frame must be "newest".'
        # Only the chat's picture handle, not a model-supplied path or URL.
        picture = _newest_picture()
        if not picture or not re.fullmatch(
            r"attached-\d+|generated-image-[0-9a-f]{8}\.png", picture
        ):
            return "Error: no picture in this chat to start the video on."
        reference = _edit_fields({"edit_image": picture}, workdir)["init_image"]
        fields["input_reference_is_first_frame"] = True
    # Some models write 0 for what they leave out; a seed of 0 is one.
    if arguments.get("seconds"):
        fields["seconds"] = _number_text(arguments["seconds"])
    width, height = arguments.get("width"), arguments.get("height")
    if width and height:
        fields["size"] = f"{_number_text(width)}x{_number_text(height)}"
    if arguments.get("seed") not in (None, "") and _seed_supported():
        fields["seed"] = arguments["seed"]
    body = VideoJobCreateRequest(**fields)

    cap = _DEFAULT_TIMEOUT_S if timeout is None or timeout >= 9999 else float(timeout)
    deadline = time.monotonic() + cap

    async def _create():
        from routes.video import _create_or_queue_chat_video

        await media_keepwarm.begin_request(VIDEO)
        created = False
        try:
            # No model named: the auto-switch returns at once, so the subject is never consulted.
            job = await _create_or_queue_chat_video(body, acct.username or "", reference = reference)
            created = True
            return job
        finally:
            media_keepwarm.end_request(VIDEO, counted = created)

    future = asyncio.run_coroutine_threadsafe(arun_as(acct, _create()), loop)
    # Never cancel a create in flight: the job may already run and would render with no record.
    create_by = time.monotonic() + min(_CREATE_TIMEOUT_S, max(cap, 1.0))
    while not future.done():
        if cancel_event is not None and cancel_event.is_set():
            concurrent.futures.wait([future], timeout = _STOP_WAIT_S)
            if not future.done():
                future.add_done_callback(lambda f: _cancel_created_job(acct, f, loop))
                return STOPPED_MSG
            break
        if time.monotonic() >= create_by:
            return _still_rendering()
        concurrent.futures.wait([future], timeout = 0.25)
    try:
        job = future.result()
    except concurrent.futures.CancelledError:
        return STOPPED_MSG
    except GpuBusyForAnotherAccountError:
        return OTHER_ACCOUNT_MSG
    except HTTPException as exc:
        message = _http_message(exc)
        if exc.status_code == 409 and message == VIDEO_GENERATION_BUSY_MSG:
            return BUSY_MSG
        if exc.status_code == 503:
            return NOT_LOADED_MSG
        return f"Error: {message}"

    return _await_job(
        acct, job.id, workdir, prompt, getattr(body, "seed", None), cancel_event, deadline, loop
    )


def _stop_job(acct, video_id: str, loop) -> None:
    from routes.video import _cancel_queued_or_running
    from utils.account_context import arun_as

    from fastapi import HTTPException

    deadline = time.monotonic() + _STOP_WAIT_S
    while True:
        try:
            asyncio.run_coroutine_threadsafe(
                arun_as(acct, _cancel_queued_or_running(video_id)), loop
            ).result(_STOP_WAIT_S)
            return
        except HTTPException as exc:
            # 409 while its start is still in flight: stop it once the start lands.
            if exc.status_code != 409 or time.monotonic() >= deadline:
                logger.warning("generate_video: stopping job %s failed: %s", video_id, exc)
                return
            time.sleep(0.25)
        except Exception as exc:  # noqa: BLE001
            logger.warning("generate_video: stopping job %s failed: %s", video_id, exc)
            return


def _cancel_created_job(
    acct,
    future,
    loop = None,
) -> None:
    if future.cancelled() or future.exception() is not None:
        return
    if loop is None:
        from core.inference.media_chat_tools import server_loop
        loop = server_loop()
    # Off the loop thread: the stop waits on the loop, and the backend cancel takes its lock.
    threading.Thread(target = _stop_job, args = (acct, future.result().id, loop), daemon = True).start()


def _await_job(
    acct,
    video_id: str,
    workdir: str,
    prompt: str,
    seed,
    cancel_event,
    deadline,
    loop = None,
) -> str:
    from core.inference import video_gallery
    from core.library import chat_copy_name
    from routes.video import _lookup_video
    from utils.account_context import run_as

    if loop is None:
        from core.inference.media_chat_tools import server_loop
        loop = server_loop()

    while True:
        view = run_as(acct, _lookup_video, video_id)
        if view is None:
            return "Error: the video was removed before it finished."
        if view.status == "completed":
            break
        if view.status == "failed":
            message = view.error.message if view.error else "video generation failed."
            return f"Error: {message}"
        if cancel_event is not None and cancel_event.is_set():
            _stop_job(acct, video_id, loop)
            stop_by = time.monotonic() + _STOP_WAIT_S
            while time.monotonic() < stop_by:
                view = run_as(acct, _lookup_video, video_id)
                if view is None or view.status in ("completed", "failed"):
                    break
                time.sleep(min(_POLL_S, 0.25))
            # A clip that finished inside the stop window is still a saved clip: hand it over.
            if view is None or view.status != "completed":
                return STOPPED_MSG
            break
        if time.monotonic() >= deadline:
            return _still_rendering()
        if cancel_event is not None:
            cancel_event.wait(_POLL_S)
        else:
            time.sleep(_POLL_S)

    source = run_as(acct, video_gallery.owned_video_path, video_id)
    if source is None:
        return "Error: the finished video is missing from the Video page."
    root = os.path.realpath(workdir)
    os.makedirs(root, exist_ok = True)
    name = chat_copy_name("video", video_id)
    target = os.path.join(root, name)
    shutil.copyfile(source, target)
    shown = " ".join(prompt.split())
    if len(shown) > 300:
        shown = shown[:299].rstrip() + "…"
    parts = [f"{view.seconds}s", view.size] + ([f"seed {seed}"] if seed is not None else [])
    text = f"Generated a video ({', '.join(parts)}) saved as {name}. Prompt: {shown}"
    return text + "\n__FILES__:" + json.dumps([{"name": name, "size": os.path.getsize(target)}])
