# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chat tool: run any downloaded model for one call, then put the chat model back, all inside that call."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import json
import threading
import time
import uuid
from typing import Any, Callable, Optional

from loggers import get_logger

logger = get_logger(__name__)

USE_LIBRARY_MODEL_TOOL_NAME = "use_library_model"

ERR_NO_PROMPT = "Error: use_library_model needs a prompt."
ERR_NO_LOOP = "Error: Unsloth Studio could not reach its server loop to run this tool. Try again."
ERR_STOPPED = "Error: the model swap was stopped; the chat model was put back."
ERR_TIMEOUT = "Error: the model swap took too long and was stopped."
ERR_NOT_SWITCHED = (
    "Error: {model} did not load, so nothing was made. Turn on Switch model by request for "
    "{kind} models in Settings, or load it from its own page."
)
ERR_BUSY = (
    "Error: another chat is still running a {kind} model, so this call ran out of time waiting."
)
ERR_CLIP_LATE = (
    "Error: the clip did not finish within this call's time limit, and the video model is unloaded "
    "to bring the chat model back, which stops it."
)
ERR_OWN_MODEL = (
    "Error: '{model}' is the model answering in this chat, so there is nothing to ask it. Answer "
    "directly, or name another model."
)
ERR_EDITS_ONLY = "Error: {model} only edits images, and this tool sends it none."
ERR_REFERENCES_ONLY = (
    "Error: {model} only makes video from reference images or clips, and this tool sends it none."
)
ERR_NEEDS_LYRICS = (
    "Error: {model} makes songs. Give the words in lyrics and describe the music in prompt."
)
ERR_KEPT_MODELS = (
    "Error: other chat models are kept loaded beside this one, and making room would unload them "
    "for good. Unload them first, or call again with unload_chat_model false."
)
ERR_NOT_RESTORABLE = (
    "Error: this chat model could not be loaded back by this chat if it were unloaded, so nothing "
    "was run. Call again with unload_chat_model false."
)
ERR_RESTORE = "The chat model could not be loaded back ({detail}); reload it from the model picker."

_DESCRIPTION = (
    "Use any model downloaded in Unsloth Studio, even when it is not loaded: ask another chat "
    "model (LLM) a question and get its answer, or render an image or a video clip. Unsloth "
    "Studio loads that model, runs it, unloads it and, if it had to unload the chat model, loads "
    "that back, so this can take a minute or more. Prefer generate_image or generate_video when "
    "offered: that model is already loaded. Call without model to list the downloaded models."
)

# The tool's choice, as the Keep multiple models loaded mode the load runs under.
_UNLOAD_MODES = {"true": "off", "auto": "fit", "false": "always"}
ERR_UNLOAD_ARG = "Error: unload_chat_model must be true, false or auto."
ERR_KEEP_NO_FIT = (
    "Error: '{model}' does not fit beside the chat model, so it was not loaded. Call again with "
    "unload_chat_model true (or auto) to unload the chat model for this {kind}."
)

# Load + render + reload of a large model; a no-limit chat still gets this ceiling.
_MAX_WAIT_S = 1800.0
# After a stop, how long the swap may still take to put the chat model back.
_RESTORE_WAIT_S = 300.0
# How long to wait for a model load or request that is just starting before calling the server busy.
_HOLD_WAIT_S = 30.0
# For a request let in before the hold that has not started generating, such as one fetching an image.
_ADMITTED_WAIT_S = 5.0
_LOAD_POLL_S = 1.0
_STOP_GRACE_S = 60.0
_POLL_S = 0.25
_LIST_LIMIT = 40


def use_library_model_schema() -> dict:
    return {
        "type": "function",
        "function": {
            "name": USE_LIBRARY_MODEL_TOOL_NAME,
            "description": _DESCRIPTION,
            "parameters": {
                "type": "object",
                "properties": {
                    "model": {
                        "type": "string",
                        "description": "Id of a downloaded model (chat, image, video, music, text-to-speech, speech-to-text, decision). Omit to list them.",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "For a chat model, the message to send it; for text-to-speech, the text to speak; for an image or video model, the full prompt.",
                    },
                    "width": {"type": "integer", "description": "Width in pixels. Default 1024."},
                    "height": {"type": "integer", "description": "Height in pixels. Default 1024."},
                    "audio": {
                        "type": "string",
                        "description": "For a speech-to-text model: the name of an audio file in this chat.",
                    },
                    "lyrics": {"type": "string", "description": "Song lyrics, for a music model."},
                    "questions": {
                        "type": "object",
                        "description": (
                            "For a decision model: a name per question mapped to {type, instructions, "
                            "criteria}; type noul is yes/no, choice needs criteria per option, score "
                            "needs criteria from 1 to 10."
                        ),
                    },
                    "seconds": {
                        "type": "number",
                        "description": "Clip length in seconds, for a video model.",
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Seed for a repeatable image. Random when omitted.",
                    },
                    "negative_prompt": {
                        "type": "string",
                        "description": "What the image should not show, if the model supports it.",
                    },
                    "unload_chat_model": {
                        "type": "string",
                        "enum": ["auto", "true", "false"],
                        "description": (
                            "true: unload the chat model while the other model runs, then load "
                            "it back. false: keep it loaded, and refuse if both do not fit. auto: "
                            "keep it only if both fit. Omit to follow Keep multiple models loaded "
                            "in Settings."
                        ),
                    },
                },
                "required": ["prompt"],
            },
        },
    }


def offers_use_library_model() -> bool:
    from utils.openai_auto_switch_settings import get_media_auto_switch_enabled
    from utils.account_context import is_owner_context

    # It unloads the shared chat model, which only the owner may do from a chat.
    return is_owner_context() and _may_unload_chat() and get_media_auto_switch_enabled()


def _may_unload_chat() -> bool:
    """As chat_media_swap: not an inference-only or beside-only key, nor keyless API access."""
    from core.inference.load_policy import LoadPolicy, current_load_policy
    from utils.account_context import current_account

    account = current_account()
    keyless = account.via_api_key and account.key_id is None
    return current_load_policy() is LoadPolicy.ANY and not keyless


def _needs_media_input(owner: str, pick) -> Optional[str]:
    """The error for a model that only works from an image or clip, which this text-only tool never sends."""
    from core.inference.gpu_arbiter import VIDEO
    from core.inference.media_locality import is_edit_only, normalized_pick
    from core.inference.media_model_index import expected_partition

    if owner == VIDEO:
        if expected_partition(normalized_pick(pick)) == "ref2va":
            return ERR_REFERENCES_ONLY.format(model = pick.model_id)
    elif is_edit_only(pick):
        return ERR_EDITS_ONLY.format(model = pick.model_id)
    return None


def _listing(groups: tuple = ()) -> str:
    """``groups`` adds (kind, ids) pairs the media index does not cover, such as chat models."""
    from core.inference.gpu_arbiter import DIFFUSION, VIDEO
    from core.inference.media_auto_switch import _resolve_pick
    from core.inference.media_model_index import IMAGE_TASK, VIDEO_TASK, available_media_model_ids

    def runs(owner: str, name: str, task: str) -> bool:
        pick = _resolve_pick(owner, name, task)
        return pick is None or _needs_media_input(owner, pick) is None

    parts = []
    found = [
        (kind, [name for name in available_media_model_ids(task) if runs(owner, name, task)])
        for kind, owner, task in (("image", DIFFUSION, IMAGE_TASK), ("video", VIDEO, VIDEO_TASK))
    ]
    for kind, ids in [*groups, *found]:
        if ids:
            more = f" (and {len(ids) - _LIST_LIMIT} more)" if len(ids) > _LIST_LIMIT else ""
            parts.append(f"Downloaded {kind} models: {', '.join(ids[:_LIST_LIMIT])}{more}.")
    if not parts:
        return (
            "Error: no model is downloaded in Unsloth Studio. Download one from the model "
            "picker, the Images page or the Video page."
        )
    return " ".join(parts) + " Call use_library_model again with one as model."


def _unload_mode(arguments: dict) -> tuple[bool, Optional[str]]:
    """(valid, mode): the load's multi-model mode for unload_chat_model, None for the setting."""
    raw = arguments.get("unload_chat_model")
    if raw is None or raw == "":
        return True, None
    key = str(raw).strip().lower() if not isinstance(raw, bool) else str(raw).lower()
    mode = _UNLOAD_MODES.get(key)
    return mode is not None, mode


def _detail(exc: BaseException) -> str:
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        error = detail.get("error")
        detail = detail.get("message") or (
            error.get("message") if isinstance(error, dict) else error
        )
    return str(detail or exc)


def _http_code(exc: BaseException) -> Optional[str]:
    headers = {k.lower(): v for k, v in (getattr(exc, "headers", None) or {}).items()}
    code = headers.get("x-unsloth-error-code")
    if code:
        return code
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        error = detail.get("error")
        if isinstance(error, dict):
            return error.get("code")
        return detail.get("code")
    return None


def _error_type(exc: BaseException) -> Optional[str]:
    """The Decision API's own error code."""
    detail = getattr(exc, "detail", None)
    return detail.get("error_type") if isinstance(detail, dict) else None


class _Swap:
    """What this call changed, for its result text."""

    def __init__(self) -> None:
        from core.inference.gpu_arbiter import DIFFUSION

        self.owner = DIFFUSION
        self.kind = "image"
        # Names this call's media load, so its unload never drops a model that was there before.
        self.load_token = f"library-model-{uuid.uuid4().hex}"
        self.chat_unloaded = False
        self.chat_stayed = False
        self.note = ""


class _Refused(Exception):
    """The swap cannot start; nothing was changed. The message is the tool result."""


# Calls that load a model take turns from load through unload, or two would unload each other's. A
# transcription runs on its own engine, so those only wait for each other. Touched only on the server loop.
_CALL_LOCKS: dict = {}


def _call_lock(owner: str) -> asyncio.Lock:
    return _CALL_LOCKS.setdefault((owner, asyncio.get_running_loop()), asyncio.Lock())


def _switch_lock(owner: str):
    from core.inference.media_switch_locks import switch_lock
    return switch_lock(owner)


def _gates() -> dict:
    """The locks every model load and new request passes: the chat switch's, then the chat and media gates."""
    from core.inference import llama_keepwarm, media_keepwarm
    from core.inference.gpu_arbiter import DIFFUSION, VIDEO
    from routes.inference import _auto_switch_process_lock

    chat = (_auto_switch_process_lock, llama_keepwarm._load_lock, llama_keepwarm._lifecycle_lock)
    media = tuple(media_keepwarm._TRACKERS[owner].gate for owner in (DIFFUSION, VIDEO))
    return {"chat": chat, "media": media}


async def _snapshot_chat(subject: str):
    """The loaded chat model as the image swap records it, None when there is none. Refuses when unloading it
    would cut off another chat or could not be undone."""
    from core.inference import model_slots
    from core.inference.chat_media_swap import ERR_BUSY as ERR_CHAT_BUSY
    from core.inference.chat_media_swap import StudioChat, SwapUnavailable
    from routes.inference import _chat_model_resident

    end = time.monotonic() + _ADMITTED_WAIT_S
    while not (busy := _other_chats()) and _admitted_requests():
        if _abort_event().is_set():
            raise _Refused(ERR_STOPPED)
        if busy := time.monotonic() >= end:
            break
        await asyncio.sleep(_POLL_S)
    if busy:
        raise _Refused(ERR_CHAT_BUSY)
    if model_slots.slots:
        raise _Refused(ERR_KEPT_MODELS)
    try:
        snap = await StudioChat(subject).snapshot(needs_vram = False)
    except SwapUnavailable:
        raise _Refused(ERR_NOT_RESTORABLE) from None
    if snap is None and _chat_model_resident():
        raise _Refused(ERR_NOT_RESTORABLE)
    return snap


@contextlib.asynccontextmanager
async def _exclusive(
    swap: "_Swap",
    subject: str,
    *,
    evict: bool = False,
    keeps_chat: Optional[Callable[[], bool]] = None,
):
    """One swap as a single step: other loads and new requests wait from the checks below until the chat model is
    back, while this call's own requests pass. ``evict`` unloads the chat model first, and whatever took its
    place afterwards; ``keeps_chat`` tells whether the load cannot unload it, asked once no other load can land."""
    from core.inference import swap_hold
    from core.inference.chat_media_swap import ERR_BUSY as ERR_CHAT_BUSY
    from core.inference.chat_media_swap import ERR_MEDIA_BUSY, StudioChat
    from routes.inference import _chat_model_resident

    gates, abort, chat = _gates(), _abort_event(), StudioChat(subject)
    async with swap_hold.hold((*gates["chat"], *gates["media"]), abort, _HOLD_WAIT_S) as held:
        if held is None or abort.is_set():
            raise _Refused(ERR_STOPPED if abort.is_set() else ERR_CHAT_BUSY)
        if await asyncio.to_thread(_any_media_job):
            raise _Refused(ERR_MEDIA_BUSY)
        keeps = keeps_chat is not None and await asyncio.to_thread(keeps_chat)
        snap = None if keeps else await _snapshot_chat(subject)

        async def chat_may_go() -> None:
            """After a load that left the chat model alone, other chats use it again."""
            nonlocal snap
            if snap is None or await chat.is_resident(snap):
                swap.chat_stayed = _chat_model_resident()
                snap = None
                held.let_go(gates["chat"])

        async def put_back() -> None:
            nonlocal snap
            if evict and _chat_model_resident():
                try:
                    await asyncio.to_thread(_evict_chat_model)
                except Exception as exc:  # noqa: BLE001 - the chat reload replaces it anyway
                    logger.warning("use_library_model: unload failed: %s", exc, exc_info = True)
            if snap is None or await chat.is_resident(snap):
                return
            swap.chat_unloaded = True
            failure = await _reload_chat(chat, snap)
            if failure:
                swap.note = ERR_RESTORE.format(detail = failure)

        try:
            if evict:
                await asyncio.to_thread(_evict_chat_model)
            yield chat_may_go
        finally:
            # Shielded: a stop must never leave the chat without its model.
            await asyncio.shield(put_back())


async def _reload_chat(chat, snap) -> Optional[str]:
    """None on success, else why the chat model is not back."""
    from fastapi import HTTPException

    from utils.multi_model_settings import saved_multi_model_mode

    try:
        # Not under this call's own mode: "off" would unload an idle image or video model too.
        with saved_multi_model_mode():
            await _own_task(chat.reload(snap, None))
        return None
    except Exception as exc:  # noqa: BLE001 - reported in the tool result
        logger.warning("use_library_model: chat model reload failed: %s", exc, exc_info = True)
        return _detail(exc) if isinstance(exc, HTTPException) else "it did not come back up"


async def _await_loaded(
    owner: str, name: str, pick, deadline: float, abort: threading.Event
) -> None:
    from core.inference.media_model_index import satisfied_by
    from core.inference.media_switch_backends import backend_for

    while time.monotonic() < deadline and not abort.is_set():
        backend = backend_for(owner)
        if satisfied_by(await asyncio.to_thread(backend.status), name, pick):
            return
        # The switch's setup holds its lock through preflight, before the backend registers a load.
        if (
            not await asyncio.to_thread(backend.loading_repo_ids)
            and not _switch_lock(owner).locked()
        ):
            if satisfied_by(await asyncio.to_thread(backend.status), name, pick):
                return
            raise RuntimeError(f"'{pick.model_id}' stopped loading before it was ready.")
        await asyncio.sleep(_LOAD_POLL_S)
    raise asyncio.TimeoutError


async def _load_media(
    owner: str, name: str, pick, subject: str, deadline: float, abort, load_token: str
) -> None:
    from fastapi import HTTPException

    from core.inference.media_auto_switch import maybe_auto_switch_media_model

    # openai_errors: only that shape carries the refusal code (model_loading, multi_model_always).
    switch = asyncio.ensure_future(
        maybe_auto_switch_media_model(
            name,
            owner = owner,
            current_subject = subject,
            openai_errors = True,
            load_token = load_token,
        )
    )
    while not (await asyncio.wait({switch}, timeout = _POLL_S))[0]:
        if abort.is_set():
            # Not switch.cancel(): its setup is detached and would still start the load. Asked again until the
            # switch ends, since the load may not be registered yet.
            await _unload_named(owner, load_token, subject)
    if abort.is_set():
        switch.exception()
        return
    try:
        switch.result()
    except HTTPException as exc:
        # The switch answers within ~90 s and leaves a slow load running: wait the rest out here.
        if _http_code(exc) != "model_loading":
            raise
        await _await_loaded(owner, name, pick, deadline, abort)


async def _unload_named(owner: str, load_token: str, subject: str) -> None:
    """Unloads or cancels the media load ``load_token`` names, and no other."""
    from core.inference.gpu_arbiter import VIDEO
    from models.inference import MediaUnloadRequest

    if owner == VIDEO:
        from routes.video import unload_video_model as unload
    else:
        from routes.inference import unload_diffusion_model as unload
    request = MediaUnloadRequest(expected_load_id = load_token)
    try:
        await unload(request, current_subject = subject, via_api_key = False)
    except Exception as exc:  # noqa: BLE001 - the chat reload makes room anyway
        logger.warning("use_library_model: %s unload failed: %s", owner, exc, exc_info = True)


async def _unload_media(swap: "_Swap", subject: str) -> None:
    """Unloads or cancels this call's load, and waits out a switch still setting it up."""
    await _unload_named(swap.owner, swap.load_token, subject)
    end = time.monotonic() + _RESTORE_WAIT_S
    while _switch_lock(swap.owner).locked() and time.monotonic() < end:
        await asyncio.sleep(_POLL_S)


def _any_media_job() -> bool:
    """An image or video load, render or queued job, which a swap would stop."""
    from core.inference.gpu_residency import MEDIA_OWNERS, _media_busy
    from routes.inference import queued_image_count
    from routes.video import queued_video_count

    return bool(
        queued_image_count()
        or queued_video_count()
        or any(any(_media_busy(owner)) for owner in MEDIA_OWNERS)
    )


async def _own_task(coro):
    """A load routes the context it runs in to its slot, so an in-process request runs as its own
    task: a refused beside load would otherwise leave this call reading an empty slot."""
    return await asyncio.ensure_future(coro)


# The call's Stop/deadline event, handed to the in-process requests a non-media model runs on.
_ABORT: contextvars.ContextVar = contextvars.ContextVar("library_model_abort", default = None)


def _abort_event() -> threading.Event:
    return _ABORT.get() or threading.Event()


# The event the calling chat is registered under, None when it is registered under another one.
_OWN_CHAT: contextvars.ContextVar = contextvars.ContextVar("library_model_own_chat", default = None)


def _own_chat(cancel_event) -> Optional[threading.Event]:
    from state import active_generations

    if cancel_event is None:
        return None
    registered = active_generations.count(None) > active_generations.count(None, {cancel_event})
    return cancel_event if registered else None


def _other_chats() -> int:
    """Generations besides the calling chat's. A stopped chat can already be unregistered, so its own is
    excluded by name where it is known."""
    from state import active_generations

    own = _OWN_CHAT.get()
    if own is not None:
        return active_generations.count(None, {own})
    return max(0, active_generations.count(None) - 1)


def _admitted_requests() -> int:
    """Requests already past the lifecycle gate, besides the calling chat's. They register as a generation only
    once they start, and a chat on an external provider is not among them."""
    from core.inference.llama_keepwarm import other_inference_request_count
    from state import active_generations

    own = _OWN_CHAT.get()
    local = active_generations.count(None, include_external = False)
    others = active_generations.count(None, {own}, include_external = False) if own else 0
    return other_inference_request_count(
        current_request_counted = local > others, include_pending = False
    )


def _answers_this_chat(name: str) -> bool:
    """``name`` is the local model running the calling chat. That chat keeps its generation slot while the tool
    runs, so on a model with one slot a request to it would wait forever."""
    from core.inference import model_slots
    from core.scheduled_tasks.scheduler import _primary_serves
    from state import active_generations

    own = _OWN_CHAT.get()
    if own is not None and active_generations.count(
        None, include_external = False
    ) == active_generations.count(None, {own}, include_external = False):
        # The chat runs on an external provider.
        return False
    slot = next((s for s in list(model_slots.slots) if own in s.generations), None)
    return model_slots.in_slot(slot, lambda: _primary_serves(name))


async def _swap_and_render(
    arguments: dict,
    prompt: str,
    swap: "_Swap",
    ticket,
    abort,
    deadline: float,
    workdir: str,
    own_chat: Optional[threading.Event] = None,
):
    from routes.inference import _AUDIO_RUN_CANCEL

    _ABORT.set(abort)
    _OWN_CHAT.set(own_chat)
    # TTS and music read their stop from the audio run's event.
    _AUDIO_RUN_CANCEL.set(abort)
    from core.inference.gpu_arbiter import DIFFUSION, VIDEO
    from core.inference.media_auto_switch import _resolve_pick, _retired_copy_as_base
    from core.inference.media_model_index import IMAGE_TASK, VIDEO_TASK
    from utils.multi_model_settings import multi_model_mode_for_request

    name = str(arguments.get("model") or "").strip()
    if not name and arguments.get("questions"):
        # Only a decision model takes questions, so a dropped model means the one in Settings.
        name = await asyncio.to_thread(_settings_decision_model) or ""
    if not name:
        listing = await _full_listing()
        # A prompt with no model is a dropped argument, not a request for the list.
        return (
            listing
            if not prompt or listing.startswith("Error")
            else "No model was given, so nothing was made. " + listing
        )
    # Resolved as the switch does, or the model it loads would not match this pick.
    pick = await asyncio.to_thread(_resolve_pick, DIFFUSION, name, IMAGE_TASK)
    if pick is None:
        pick = await asyncio.to_thread(_resolve_pick, VIDEO, name, VIDEO_TASK)
        if pick is not None:
            swap.owner, swap.kind = VIDEO, "video"
    else:
        pick = await asyncio.to_thread(_retired_copy_as_base, pick)
    if pick is None:
        from utils.account_context import current_account

        subject = current_account().username

        async def on_seat(model: str, run) -> str:
            # Load through unload takes turns: a second call on this model would be cut off by the unload.
            return await _locked(
                "model",
                "library",
                deadline,
                abort,
                lambda: _on_chat_seat(arguments, model, swap, run),
            )

        music = await asyncio.to_thread(_music_model, name)
        if music is not None:
            return await on_seat(
                music, lambda: _compose_music(music, prompt, arguments, subject, workdir)
            )
        decision = await asyncio.to_thread(_decision_model, name)
        if decision is not None:
            return await _locked(
                "model",
                "library",
                deadline,
                abort,
                lambda: _decide_with(decision, prompt, arguments, swap),
            )
        row = await _catalog_row(name)
        model = name if row is None else row.id
        if row is None:
            row, model = await _pinned_row(name)
        task = "missing" if row is None else getattr(row, "task", None)
        if task == "missing":
            # audio.cpp voices and Whisper are listed apart from the catalog, as /v1/models does.
            tts, stt = await asyncio.to_thread(_speech_ids)
            wanted = name.strip().lower()
            for ids, kind in ((tts, _TTS_TASK), (stt, _STT_TASK)):
                hit = next((i for i in ids if i.lower() == wanted), None)
                if hit is not None:
                    task, model = kind, hit
                    break
        if task in _LLM_TASKS:
            if await asyncio.to_thread(_answers_this_chat, model):
                return ERR_OWN_MODEL.format(model = model)
            return await on_seat(model, lambda: _ask_llm(prompt, model, subject))
        if task == _TTS_TASK:
            if await asyncio.to_thread(_sings_lyrics, model, getattr(row, "path", None)):
                if not str(arguments.get("lyrics") or "").strip():
                    return ERR_NEEDS_LYRICS.format(model = model)
                return await on_seat(
                    model, lambda: _speak_tts(model, prompt, subject, workdir, arguments)
                )
            return await on_seat(model, lambda: _speak_tts(model, prompt, subject, workdir))
        if task == _STT_TASK:
            # Its cleanup reads what is resident, so two transcriptions take turns like media calls.
            return await _locked(
                "stt",
                "speech-to-text",
                deadline,
                abort,
                lambda: _transcribe(model, arguments, workdir),
            )
        return f"Error: no downloaded model matches '{name}'. " + await _full_listing()
    valid, mode = _unload_mode(arguments)
    if not valid:
        return ERR_UNLOAD_ARG
    # Before the chat model is unloaded for a load that could make nothing.
    refusal = await asyncio.to_thread(_needs_media_input, swap.owner, pick)
    if refusal is not None:
        return refusal

    async def render():
        with multi_model_mode_for_request(mode):
            return await _swap_and_render_as(
                arguments, prompt, swap, ticket, abort, deadline, name, pick, mode, workdir
            )

    return await _locked("model", "library", deadline, abort, render)


async def _locked(owner: str, kind: str, deadline: float, abort, run):
    lock = _call_lock(owner)
    # One waiter throughout, so polling for a stop does not lose this call's place.
    waiter = asyncio.ensure_future(lock.acquire())
    try:
        while not waiter.done() and not abort.is_set():
            left = deadline - time.monotonic()
            if left <= 0:
                return ERR_BUSY.format(kind = kind)
            await asyncio.wait({waiter}, timeout = min(_POLL_S, left))
        if abort.is_set():
            return ERR_STOPPED
        return await run()
    finally:
        # False once it is done, so the lock is held.
        if not waiter.cancel():
            lock.release()


async def _swap_and_render_as(
    arguments, prompt, swap, ticket, abort, deadline, name, pick, mode, workdir
):
    from fastapi import HTTPException

    from core.inference import gpu_arbiter
    from core.inference.media_model_index import satisfied_by
    from core.inference.media_switch_backends import backend_for
    from routes.inference import _chat_model_resident
    from utils.account_context import current_account
    from utils.multi_model_settings import get_multi_model_mode

    subject = current_account().username

    async def loaded() -> bool:
        return satisfied_by(await asyncio.to_thread(backend_for(swap.owner).status), name, pick)

    async def render(own_load: bool):
        if abort.is_set():
            return ERR_STOPPED
        if swap.kind == "image":
            return await _render_image(arguments, prompt, name, pick, ticket, abort)
        from core.inference.generate_video_tool import STILL_RENDERING_MSG, STOPPED_MSG

        clip = await _render_video(arguments, prompt, name, abort, deadline, workdir)
        late = clip == STOPPED_MSG and time.monotonic() >= deadline
        if own_load and (late or clip == STILL_RENDERING_MSG):
            # Not on the Video page later: the model is unloaded under it.
            return ERR_CLIP_LATE
        return _Clip(clip)

    no_fit = ERR_KEEP_NO_FIT.format(model = pick.model_id, kind = swap.kind)
    try:
        if await loaded():
            return await render(own_load = False)

        def keeps_chat() -> bool:
            # Not by torch's device: sd.cpp can run on the GPU beside a CPU-only torch.
            fits = not gpu_arbiter.would_evict(swap.owner, policy = get_multi_model_mode())
            if mode == "always" and not fits and _chat_model_resident():
                raise _Refused(no_fit)
            return mode == "always" or fits

        async with _exclusive(swap, subject, keeps_chat = keeps_chat) as chat_may_go:
            try:
                await _load_media(swap.owner, name, pick, subject, deadline, abort, swap.load_token)
                if not await loaded():
                    # The switch is a no-op once Switch model by request is off.
                    return (
                        ERR_STOPPED
                        if abort.is_set()
                        else ERR_NOT_SWITCHED.format(model = pick.model_id, kind = swap.kind)
                    )
                await chat_may_go()
                return await render(own_load = True)
            finally:
                await asyncio.shield(_unload_media(swap, subject))
    except _Refused as exc:
        return str(exc)
    except asyncio.TimeoutError:
        return ERR_STOPPED if abort.is_set() and time.monotonic() < deadline else ERR_TIMEOUT
    except HTTPException as exc:
        # The Always refusal names the setting, which this call overrode.
        if mode == "always" and _http_code(exc) == "multi_model_always":
            return no_fit
        return "Error: " + _detail(exc)


class _Clip(str):
    """A finished video tool result, told apart from an error string."""


async def _render_image(arguments, prompt, name, pick, ticket, abort):
    from fastapi import HTTPException

    from core.inference.generate_image_tool import (
        ERR_EDIT_ONLY,
        _build_request,
        _generate,
        _http_error,
        offers_txt2img,
    )
    from core.inference.media_chat_tools import media_chat_status
    from core.inference.media_model_index import IMAGE_TASK, satisfied_by
    from routes.inference import _resident_load

    status = media_chat_status(IMAGE_TASK)
    if status is None or not satisfied_by(status, name, pick):
        return f"Error: '{pick.model_id}' did not finish loading."
    if not offers_txt2img(status):
        return ERR_EDIT_ONLY
    try:
        request = _build_request(arguments, prompt, status)
    except (TypeError, ValueError) as exc:
        return f"Error: invalid use_library_model arguments: {exc}"
    try:
        return await _generate(request, ticket, pinned_resident = _resident_load(status))
    except HTTPException as exc:
        return ERR_STOPPED if abort.is_set() else _http_error(exc)


async def _render_video(arguments, prompt, name, abort, deadline, workdir) -> str:
    from core.inference.generate_video_tool import run_generate_video

    fields = {
        k: arguments[k]
        for k in ("seconds", "width", "height", "seed")
        if arguments.get(k) is not None
    }
    # Off the loop: generate_video blocks on its own coroutines, which run on this loop.
    budget = max(1.0, deadline - time.monotonic())
    # The whole budget for the create too: the put back unloads the model, which would cancel a
    # clip whose create was still running when generate_video's own short create wait ran out.
    return await asyncio.to_thread(
        run_generate_video,
        {"prompt": prompt, **fields},
        workdir = workdir,
        cancel_event = abort,
        # Past the deadline, so the abort set there stops the clip before the put back.
        timeout = budget + _STOP_GRACE_S,
        create_timeout = budget,
        resident_model = name,
    )


def _run(arguments: dict, workdir: str, cancel_event, timeout: Optional[float]) -> str:
    from core.inference.generate_image_tool import _PROMPT_ECHO_CHARS, _save_to_workdir
    from core.inference.generation_ticket import GenerationTicket
    from core.inference.media_chat_tools import server_loop
    from utils.account_context import arun_as, current_account

    prompt = str(arguments.get("prompt") or "").strip()
    if not prompt and not arguments.get("audio") and str(arguments.get("model") or "").strip():
        return ERR_NO_PROMPT
    account = current_account()
    loop = server_loop()
    if loop is None:
        return ERR_NO_LOOP
    limit = _MAX_WAIT_S if timeout is None or timeout >= 9999 else max(1.0, float(timeout))
    deadline = time.monotonic() + limit
    ticket = GenerationTicket()
    abort = threading.Event()
    swap = _Swap()
    future = asyncio.run_coroutine_threadsafe(
        arun_as(
            account,
            _swap_and_render(
                arguments,
                prompt,
                swap,
                ticket,
                abort,
                deadline,
                workdir,
                _own_chat(cancel_event),
            ),
        ),
        loop,
    )
    stopped = None
    while not future.done():
        if stopped is None and cancel_event is not None and cancel_event.is_set():
            stopped = ERR_STOPPED
        elif stopped is None and time.monotonic() >= deadline:
            stopped = ERR_TIMEOUT
        if stopped:
            # Not future.cancel(): the coroutine still has to put the chat model back.
            abort.set()
            ticket.stop()
            concurrent.futures.wait([future], timeout = _RESTORE_WAIT_S)
            break
        concurrent.futures.wait([future], timeout = _POLL_S)
    if not future.done():
        return stopped or ERR_TIMEOUT
    result = future.result()
    note = swap.note
    if isinstance(result, str) and not (
        isinstance(result, _Clip) and not result.startswith("Error")
    ):
        # Above the file envelope, which has to stay last to be read.
        body, sep, files = result.partition("\n__FILES__")
        return body + (" " + note if note else "") + sep + files
    if swap.chat_unloaded:
        back = "" if note else " and loaded back"
        note = f"The chat model was unloaded for this {swap.kind}{back}. {note}".strip()
    elif swap.chat_stayed:
        note = f"The chat model stayed loaded beside the {swap.kind} model. {note}".strip()
    if isinstance(result, _Clip):
        text, sep, files = result.partition("\n__FILES__")
        model = str(arguments.get("model") or "").strip()
        return (
            f"{text.replace('Generated a video', f'Generated a video with {model}', 1)} {note}".strip()
            + sep
            + files
        )
    if not result.images:
        return "Error: the image model returned no image." + (" " + note if note else "")
    image = result.images[0]
    saved = _save_to_workdir(image, workdir, account)
    shown = " ".join(prompt.split())[:_PROMPT_ECHO_CHARS]
    model = str(arguments.get("model") or "").strip()
    text = (
        f"Generated a {image.width}x{image.height} image with {model} (seed {image.seed}) and "
        f"saved it as {saved['name']}. Prompt used: {shown}"
    )
    if note:
        text += " " + note
    return (
        text + "\n__FILES__:" + json.dumps([saved]) + "\n__IMAGES__:" + json.dumps([saved["name"]])
    )


def run_use_library_model(
    arguments: Any,
    *,
    workdir: str,
    cancel_event = None,
    timeout: Optional[float] = None,
) -> str:
    try:
        return _run(
            arguments if isinstance(arguments, dict) else {}, workdir, cancel_event, timeout
        )
    except Exception as exc:  # noqa: BLE001 - a tool result, never a crashed turn
        logger.warning("use_library_model failed: %s", exc, exc_info = True)
        return f"Error: use_library_model failed: {exc}"


_LLM_TASKS = (None, "", "text-generation", "image-text-to-text")
_TTS_TASK = "text-to-speech"
_STT_TASK = "automatic-speech-recognition"


async def _catalog_row(name: str):
    """The downloaded model row Studio's picker shows for ``name``, or None."""
    from routes.inference import _cached_local_catalog

    wanted = name.strip().lower()
    for row in await _cached_local_catalog():
        ids = (getattr(row, "id", None), getattr(row, "model_id", None))
        if any(str(i or "").strip().lower() == wanted for i in ids):
            return row
    return None


async def _pinned_row(name: str):
    """(row, id) for a ``repo:QUANT`` name /v1/models lists, when that quant is downloaded."""
    from core.inference.local_model_resolver import local_gguf_pinned_variant

    quant = await asyncio.to_thread(local_gguf_pinned_variant, name)
    row = await _catalog_row(name.rpartition(":")[0]) if quant else None
    return row, f"{row.id}:{quant}" if row is not None else name


async def _downloaded_llms() -> tuple:
    """(kind, ids) groups the media index does not list."""
    from routes.inference import _cached_local_catalog

    rows = await _cached_local_catalog()
    groups = (
        ("chat", _LLM_TASKS),
        ("text-to-speech", (_TTS_TASK,)),
        ("speech-to-text", (_STT_TASK,)),
    )
    music = await asyncio.to_thread(_music_ids)
    decisions = await asyncio.to_thread(_decision_ids)
    tts, stt = await asyncio.to_thread(_speech_ids)
    extra = {"text-to-speech": tts, "speech-to-text": stt}
    out = []
    for kind, tasks in groups:
        ids = [row.id for row in rows if getattr(row, "task", None) in tasks]
        out.append((kind, ids + [i for i in extra.get(kind, ()) if i not in ids]))
    return tuple(out) + (("music", music), ("decision", decisions))


def _speech_ids() -> tuple[list[str], list[str]]:
    """(tts, stt) ids the catalog skips: audio.cpp voices and the STT sidecars' models."""
    from routes.inference import _stt_model_objects

    try:
        from core.inference.audio_cpp_models import downloaded_models

        # A clone-only voice needs a reference clip, which the tool has no argument for.
        tts = [model.id for model in downloaded_models("tts") if "speak" in model.workflows]
    except Exception:  # noqa: BLE001 - no audio.cpp here
        tts = []
    return tts, [obj["id"] for obj in _stt_model_objects(0)]


def _evict_chat_model() -> None:
    """As an image load does mid tool call: the chat switch would wait on this chat's own request."""
    from core.inference import gpu_arbiter

    gpu_arbiter._evict_chat()
    gpu_arbiter.release(gpu_arbiter.CHAT)


def _taken_over(name: str) -> bool:
    """A user picked this model while the call ran, so it is theirs now."""
    from core.inference import model_slots
    from core.scheduled_tasks.scheduler import _primary_serves
    from routes.inference import _peek_inference_backend, get_llama_cpp_backend

    def picked() -> bool:
        llama, other = get_llama_cpp_backend(), _peek_inference_backend()
        serving = llama if llama.is_loaded else other
        return bool(getattr(serving, "_loaded_by_user_action", False))

    slot = model_slots.serving_slot(name, model_slots.visible(), _primary_serves)
    return model_slots.in_slot(slot, picked)


async def _unload_llm(name: str, subject: str) -> None:
    from core.inference import llama_keepwarm, swap_hold
    from core.scheduled_tasks.scheduler import _model_is_loaded
    from models.inference import UnloadRequest
    from routes.inference import _unload_model_impl

    # Checked and unloaded with no load in between, after any load that is still running.
    async with swap_hold.hold((llama_keepwarm._load_lock,), threading.Event(), _RESTORE_WAIT_S):
        if not _model_is_loaded(name) or _taken_over(name):
            return
        try:
            await _own_task(_unload_model_impl(UnloadRequest(model_path = name), subject))
        except Exception as exc:  # noqa: BLE001 - in use by another request; the answer still counts
            logger.warning("use_library_model: %s was left loaded: %s", name, _detail(exc))


# Gets an entry when this call's own request starts a load, rather than using a model already there.
_LOADS: contextvars.ContextVar = contextvars.ContextVar("library_model_loads", default = None)

# Set while this call uses a model that was already loaded: its requests never load it back.
_BORROWED: contextvars.ContextVar = contextvars.ContextVar("library_model_borrowed", default = False)


def _switch_request(label: str):
    """An in-process request that may load its model, unless the call only borrows a loaded one."""
    from core.scheduled_tasks.scheduler import _producer_request
    from routes.inference import allow_model_switch_for_request, on_beside_load

    borrowed = _BORROWED.get()
    request = _producer_request(None, label, _abort_event(), "UTC", loaded_only = borrowed)
    if borrowed:
        return request
    allow_model_switch_for_request(request.scope)
    loads = _LOADS.get()
    if loads is not None:
        on_beside_load(request.scope, lambda: loads.append(label))
    return request


async def _complete_llm(name: str, prompt: str, subject: str) -> tuple[str, bool]:
    """(text, refused): one completion on ``name``, loaded by the chat switch as scheduled tasks do."""
    from fastapi import HTTPException

    from core.inference.gpu_arbiter import MULTI_MODEL_REFUSAL_MARKERS
    from core.inference.llama_keepwarm import end_in_process_request
    from models.inference import ChatCompletionRequest
    from routes.inference import produce_openai_chat_completions

    request = _switch_request("library-model-ask")
    payload = ChatCompletionRequest.model_validate(
        {
            "model": name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            # It only answers: the chat's user approved no tool for it. Both, as in the scheduler's _tool_fields.
            "tool_choice": "none",
            "enabled_tools": [],
        }
    )
    reply = None
    try:
        reply = await produce_openai_chat_completions(
            payload, request, subject, cancel_on_disconnect = False
        )
    except HTTPException as exc:
        text = _detail(exc)
        if any(marker in text for marker in MULTI_MODEL_REFUSAL_MARKERS):
            return text, True
        return "Error: " + text, False
    finally:
        end_in_process_request(
            request.scope,
            answered = reply is not None and int(getattr(reply, "status_code", 200)) < 400,
        )
    data = json.loads(bytes(getattr(reply, "body", b"") or b"{}"))
    if int(getattr(reply, "status_code", 200)) >= 400:
        text = str((data.get("error") or {}).get("message") or data.get("detail") or data)
        refused = any(marker in text for marker in MULTI_MODEL_REFUSAL_MARKERS)
        return (text if refused else "Error: " + text), refused
    message = ((data.get("choices") or [{}])[0].get("message")) or {}
    return str(message.get("content") or "").strip(), False


def _unloaded_note(swap: "_Swap", name: str) -> str:
    # A failed put back adds its own ERR_RESTORE line after this one.
    back = "" if swap.note else ", and loaded back"
    return f"The chat model was unloaded so {name} could run{back}."


def _with_note(text: str, note: str) -> str:
    """The note goes above a file envelope, which has to stay last."""
    body, sep, files = text.partition("\n__FILES__")
    return f"{body}\n\n{note}" + sep + files


async def _on_chat_seat(arguments: dict, name: str, swap: "_Swap", run) -> str:
    """A model that loads through the chat switch (an LLM, a TTS model): beside the chat model when it
    stays, else after unloading it. ``run()`` returns (text, refused)."""
    from core.scheduled_tasks.scheduler import _model_is_loaded
    from utils.account_context import current_account
    from utils.multi_model_settings import get_multi_model_mode, multi_model_mode_for_request

    subject = current_account().username
    valid, mode = _unload_mode(arguments)
    if not valid:
        return ERR_UNLOAD_ARG
    mode = mode or await asyncio.to_thread(get_multi_model_mode)
    if _model_is_loaded(name):
        token = _BORROWED.set(True)
        try:
            text = (await _own_task(run()))[0]
        finally:
            _BORROWED.reset(token)
        # Unloaded before the request reached it: this call loads it like any other.
        if not text.startswith("Error") or _model_is_loaded(name):
            return text
    if mode in ("always", "fit"):
        loads: list = []
        token = _LOADS.set(loads)
        try:
            with multi_model_mode_for_request("always"):
                text, refused = await _own_task(run())
        finally:
            _LOADS.reset(token)
            # Another request can have loaded it first; that one stays.
            if loads:
                await _unload_llm(name, subject)
        if not refused:
            if text.startswith("Error"):
                return text
            return _with_note(text, f"{name} ran beside the chat model, which stayed loaded.")
        if mode == "always":
            return ERR_KEEP_NO_FIT.format(model = name, kind = "model")
    try:
        async with _exclusive(swap, subject, evict = True):
            with multi_model_mode_for_request("off"):
                text, _ = await _own_task(run())
    except _Refused as exc:
        return str(exc)
    if text.startswith("Error") or not swap.chat_unloaded:
        return text
    return _with_note(text, _unloaded_note(swap, name))


async def _ask_llm(prompt: str, name: str, subject: str) -> tuple[str, bool]:
    text, refused = await _complete_llm(name, prompt, subject)
    return (text if refused or text.startswith("Error") else f"{name} answered:\n{text}"), refused


def _sings_lyrics(model: str, path: Optional[str]) -> bool:
    """MiniMax Music 3 in its native form, which the catalog lists as text-to-speech."""
    from core.inference.native_audio import _native_audio_type
    return "minimax_music3" in (_native_audio_type(model), path and _native_audio_type(path))


def _default_voice(model: str) -> Optional[str]:
    """A description for a voice that is refused without one, as Maya1 is, since the tool has no argument for it."""
    from core.inference.audio_cpp_models import DEFAULT_VOICE_DESCRIPTION, downloaded_models

    needs = any(m.id == model and "instruct" in m.required_inputs for m in downloaded_models("tts"))
    return DEFAULT_VOICE_DESCRIPTION if needs else None


async def _speak_tts(
    name: str,
    text: str,
    subject: str,
    workdir: str,
    song: Optional[dict] = None,
) -> tuple[str, bool]:
    """(result, refused): one clip from TTS model ``name``, saved into the chat's sandbox. ``song``:
    the call's arguments for a model that sings, whose ``text`` describes the music."""
    import hashlib
    import os

    from fastapi import HTTPException

    from core.inference.gpu_arbiter import MULTI_MODEL_REFUSAL_MARKERS
    from core.inference.llama_keepwarm import end_in_process_request
    from core.inference.orchestrator import AUDIO_GENERATION_MAX_TOKENS
    from models.inference import ChatCompletionRequest
    from routes.inference import _generate_tts_wav, _persist_tts_clip

    request = _switch_request("library-model-speak")
    budget, seconds, description = AUDIO_GENERATION_MAX_TOKENS, None, None
    if song is not None:
        text, description = str(song["lyrics"]), text
        seconds = song.get("seconds")
        if seconds is not None:
            # The model counts 25 frames a second.
            budget = max(1, int(float(seconds) * 25))
    else:
        description = await asyncio.to_thread(_default_voice, name)
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": text}],
        max_tokens = budget,
        audio_instructions = description,
    )
    wav = None
    try:
        wav, rate, served, audio_type = await _generate_tts_wav(
            text,
            payload,
            request,
            subject,
            speech_api_default_max_tokens = seconds is None,
            requested_model = name,
        )
    except HTTPException as exc:
        detail = _detail(exc)
        if any(marker in detail for marker in MULTI_MODEL_REFUSAL_MARKERS):
            return detail, True
        return "Error: " + detail, False
    finally:
        end_in_process_request(request.scope, answered = wav is not None)
    # The Audio page keeps it too, as for the speech route.
    await asyncio.to_thread(_persist_tts_clip, wav, rate, text, served, audio_type)
    root = os.path.realpath(workdir)
    os.makedirs(root, exist_ok = True)
    kind, did = ("music", "Made a track") if song is not None else ("speech", "Spoke the text")
    file = f"generated-{kind}-{hashlib.sha1(wav).hexdigest()[:8]}.wav"
    with open(os.path.join(root, file), "wb") as out:
        out.write(wav)
    saved = {"name": file, "size": len(wav)}
    return f"{did} with {name} and saved it as {file}." + "\n__FILES__:" + json.dumps(
        [saved]
    ), False


async def _transcribe(name: str, arguments: dict, workdir: str) -> str:
    """STT runs beside whatever is loaded (no GPU arbiter owner), so there is no chat swap."""
    import os

    from fastapi import HTTPException

    from core.inference import stt_registry
    from core.scheduled_tasks.scheduler import _producer_request
    from routes.inference import (
        _MAX_AUDIO_RAW_BYTES,
        _resolve_serving_stt_engine,
        _stt_engine_for_model,
        _transcribe_audio_result,
    )

    audio = str(arguments.get("audio") or "").strip()
    if not audio:
        return "Error: a speech-to-text model needs audio: the name of an audio file in this chat."
    root = os.path.realpath(workdir)
    path = os.path.realpath(os.path.join(root, audio))
    if not path.startswith(root + os.sep) or not os.path.isfile(path):
        return f"Error: no audio file named '{audio}' in this chat."

    def read() -> bytes:
        # One byte past the limit is enough for the route to refuse a larger file.
        with open(path, "rb") as file:
            return file.read(_MAX_AUDIO_RAW_BYTES + 1)

    raw = await asyncio.to_thread(read)
    engine = await asyncio.to_thread(_stt_engine_for_model, name)
    serving = _resolve_serving_stt_engine(engine)
    request = _producer_request(
        None, "library-model-transcribe", _abort_event(), "UTC", loaded_only = False
    )
    found: list = []
    token = stt_registry.resident_before_load.set(found)
    try:
        result = await _transcribe_audio_result(raw, name, None, False, engine, request = request)
    except HTTPException as exc:
        return "Error: " + _detail(exc)
    finally:
        stt_registry.resident_before_load.reset(token)
        # Empty when it was refused before a load, so whatever is resident is another request's.
        after = await asyncio.to_thread(_resident_stt, serving) if found else None
        # Only the model this call named: another transcription may have loaded a different one since.
        if after and after != found[0] and _same_stt(after, name):
            # No wait: that would end another request's transcription once the drain times out.
            await asyncio.to_thread(
                stt_registry.unload, [serving], wait = False, expected_model = after
            )
    return f"{name} transcribed {audio}:\n{str(result.get('text') or '').strip()}"


def _resident_stt(engine: str) -> Optional[str]:
    from core.inference import stt_registry
    return stt_registry.sidecar_for(engine).loaded_model


def _same_stt(resident: str, name: str) -> bool:
    """Whisper reports its short key ("tiny") and audio.cpp may a legacy one; the listing names neither."""
    from core.inference.stt_audiocpp_sidecar import acm_row_id
    from core.inference.stt_sidecar import STT_MODELS

    ids = {resident, STT_MODELS.get(resident, ""), acm_row_id(resident)}
    return name.strip().lower() in {i.lower() for i in ids if i}


async def _full_listing() -> str:
    return await asyncio.to_thread(_listing, await _downloaded_llms())


async def _decide_with(name: str, prompt: str, arguments: dict, swap: "_Swap") -> str:
    """Beside the chat model when it stays and the decision runtime can load there, as on the CPU, else after
    unloading it. The runtime refuses a load that needs the GPU the chat model holds."""
    from fastapi import HTTPException

    from core.systemone import catalog, laya_runtime
    from routes.inference import _chat_model_resident
    from routes.systemone import QuestionIn, _decide, _require_enabled
    from utils.account_context import current_account
    from utils.multi_model_settings import get_multi_model_mode

    questions = arguments.get("questions")
    if not isinstance(questions, dict) or not questions:
        return (
            "Error: a decision model needs questions, for example "
            '{"urgent": {"type": "noul", "instructions": "Does this need a reply today?"}}.'
        )
    valid, mode = _unload_mode(arguments)
    if not valid:
        return ERR_UNLOAD_ARG
    mode = mode or await asyncio.to_thread(get_multi_model_mode)
    try:
        await asyncio.to_thread(_require_enabled)
        parsed = {key: QuestionIn.model_validate(value) for key, value in questions.items()}
    except HTTPException as exc:
        return "Error: " + _detail(exc)
    except Exception as exc:  # noqa: BLE001 - a malformed question from the model
        return f"Error: invalid questions: {exc}"
    checkpoint = await asyncio.to_thread(catalog.resolve, name)

    async def decide() -> dict:
        started: list[int] = []
        token = laya_runtime.started_loads.set(started)
        try:
            while True:
                try:
                    return await _decide(checkpoint, prompt, parsed)
                except HTTPException as exc:
                    # A request waits 20 s for a load; this call's own may take longer.
                    if not started or _error_type(exc) != "model_loading":
                        raise
                if _abort_event().is_set():
                    raise _Refused(ERR_STOPPED)
                await asyncio.sleep(_POLL_S)
        finally:
            laya_runtime.started_loads.reset(token)
            # Not a model that was resident before, nor one the Decision API is loading.
            if started:
                await asyncio.to_thread(laya_runtime.unload, load_id = started[-1])

    try:
        result = None
        if mode != "off" or not _chat_model_resident():
            try:
                result = await decide()
            except HTTPException as exc:
                if _error_type(exc) != "gpu_busy" or not _chat_model_resident():
                    raise
                if mode == "always":
                    return ERR_KEEP_NO_FIT.format(model = name, kind = "model")
        if result is None:
            async with _exclusive(swap, current_account().username, evict = True):
                result = await decide()
    except _Refused as exc:
        return str(exc)
    except HTTPException as exc:
        return "Error: " + _detail(exc)
    result.pop("_backend", None)
    text = f"{name} decided:\n{json.dumps(result, ensure_ascii = False)}"
    if swap.chat_unloaded:
        return _with_note(text, _unloaded_note(swap, name))
    if _chat_model_resident():
        return _with_note(text, f"{name} ran beside the chat model, which stayed loaded.")
    return text


async def _compose_music(
    name: str, prompt: str, arguments: dict, subject: str, workdir: str
) -> tuple[str, bool]:
    """(result, refused): one track from music model ``name``, copied into the chat's sandbox."""
    import os
    import shutil

    from fastapi import HTTPException

    from core.inference import audio_gallery
    from core.inference.gpu_arbiter import MULTI_MODEL_REFUSAL_MARKERS
    from core.inference.llama_keepwarm import end_in_process_request
    from models.inference import AudioRunRequest
    from routes.inference import _run_music_workflow

    request = _switch_request("library-model-music")
    lyrics = str(arguments.get("lyrics") or "")
    mode = await asyncio.to_thread(_music_mode, name)
    fields = {"workflow": "music", "model": name, "text": prompt, "mode": mode}
    if arguments.get("seconds") is not None:
        fields["duration_s"] = float(arguments["seconds"])
    if mode == "song":
        # With no lyrics a song is instrumental.
        fields["instrumental"] = not lyrics
        if lyrics:
            fields["lyrics"] = lyrics
    response = None
    try:
        response = await _run_music_workflow(AudioRunRequest(**fields), request, subject)
    except HTTPException as exc:
        detail = _detail(exc)
        if any(marker in detail for marker in MULTI_MODEL_REFUSAL_MARKERS):
            return detail, True
        return "Error: " + detail, False
    finally:
        end_in_process_request(request.scope, answered = response is not None)
    clips = [getattr(clip, "id", None) for clip in (getattr(response, "clips", None) or [])]
    source = audio_gallery.audio_path(clips[0]) if clips and clips[0] else None
    if source is None or not os.path.isfile(str(source)):
        return "Error: the music model returned no track.", False
    root = os.path.realpath(workdir)
    os.makedirs(root, exist_ok = True)
    file = f"generated-music-{str(clips[0])[:8]}{os.path.splitext(str(source))[1] or '.wav'}"
    shutil.copyfile(str(source), os.path.join(root, file))
    saved = {"name": file, "size": os.path.getsize(os.path.join(root, file))}
    return f"Made a track with {name} and saved it as {file}." + "\n__FILES__:" + json.dumps(
        [saved]
    ), False


def _music_ids() -> list[str]:
    try:
        from core.inference.audio_cpp_models import downloaded_models

        # The id names the model; repo_id is audio.cpp's umbrella repo, the same for every model.
        return [model.id for model in downloaded_models("music")]
    except Exception:  # noqa: BLE001 - no audio.cpp here means no music models
        return []


def _music_model(name: str) -> Optional[str]:
    wanted = name.strip().lower()
    try:
        from core.inference.audio_cpp_models import downloaded_models
        for model in downloaded_models("music"):
            if wanted == str(model.id).lower():
                return model.id
    except Exception:  # noqa: BLE001
        return None
    return None


def _music_mode(name: str) -> str:
    """ "song", or "sfx" for a model that only makes sound effects."""
    from core.inference.audio_cpp_models import downloaded_models

    spec = next((m.music for m in downloaded_models("music") if m.id == name), None)
    return "sfx" if spec and not spec.mode("song") and spec.mode("sfx") else "song"


def _decision_ids() -> list[str]:
    try:
        from core.systemone import catalog, laya_runtime
        from utils import systemone_settings

        if not systemone_settings.get_enabled():
            return []
        # The default too: it can be a local folder the settings name. A connection runs elsewhere.
        found = [*catalog.CHECKPOINTS.values(), *catalog.fine_tunes(), catalog.default_checkpoint()]
        return list(
            dict.fromkeys(
                c.name
                for c in found
                if isinstance(c, catalog.Checkpoint) and laya_runtime.is_cached(c)
            )
        )
    except Exception:  # noqa: BLE001 - no decision runtime here
        return []


def _settings_decision_model() -> Optional[str]:
    try:
        from core.systemone import catalog
        return _decision_model(catalog.default_checkpoint().name)
    except Exception:  # noqa: BLE001 - no decision runtime here
        return None


def _decision_model(name: str) -> Optional[str]:
    return name if name in _decision_ids() else None
