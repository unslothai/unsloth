# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chat tool: run any downloaded model for one call, then put the chat model back, all inside that call."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import json
import threading
import time
import uuid
from typing import Any, Optional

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
    "Error: another chat is still using the {kind} model, so this call ran out of time waiting."
)
ERR_CLIP_LATE = (
    "Error: the clip did not finish within this call's time limit, and the video model is unloaded "
    "to bring the chat model back, which stops it."
)
ERR_NON_GGUF_CHAT = (
    "Error: this model cannot run beside the chat model, and only a GGUF chat model can be "
    "unloaded and put back mid-chat. Run it from its own page instead."
)
ERR_SEAT_TAKEN = "Error: another chat model was loaded meanwhile, so this one was not."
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


def _listing(groups: tuple = ()) -> str:
    """``groups`` adds (kind, ids) pairs the media index does not cover, such as chat models."""
    from core.inference.media_model_index import IMAGE_TASK, VIDEO_TASK, available_media_model_ids

    parts = []
    found = [
        (kind, available_media_model_ids(task))
        for kind, task in (("image", IMAGE_TASK), ("video", VIDEO_TASK))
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
    """What this call changed, so the end of the call can put it back."""

    def __init__(self) -> None:
        from core.inference.gpu_arbiter import DIFFUSION

        self.owner = DIFFUSION
        self.kind = "image"
        # This call's media load started; False when the switch refused before it.
        self.loaded_media = False
        # The put back has begun, so a switch still in its setup must not start the load.
        self.closed = False
        # Names this call's media load, so the put back never unloads another request's.
        self.load_token = f"library-model-{uuid.uuid4().hex}"
        self.chat_identity = None
        self.chat_launch = None
        # A model picked in the UI is exempt from the idle unload, also after the put back.
        self.chat_user_loaded = False
        self.chat_unloaded = False
        self.note = ""


# One media call per backend at a time, from load through put back: two would unload each other's
# model. Touched only on the server loop.
_CALL_LOCKS: dict = {}


def _call_lock(owner: str) -> asyncio.Lock:
    return _CALL_LOCKS.setdefault((owner, asyncio.get_running_loop()), asyncio.Lock())


def _switch_lock(owner: str):
    from core.inference.media_switch_locks import switch_lock
    return switch_lock(owner)


async def _media_in_use(owner: str) -> bool:
    """A render, accepted request or queued job on the backend. This call's own work has ended by the put back."""
    from core.inference.gpu_arbiter import VIDEO
    from core.inference.media_keepwarm import other_request_count
    from core.inference.media_switch_backends import backend_for

    if other_request_count(owner, count_pending = False):
        return True
    if owner == VIDEO:
        from routes.video import queued_video_count
        queued = queued_video_count()
    else:
        from routes.inference import queued_image_count
        queued = queued_image_count()
    progress = getattr(backend_for(owner), "generate_progress", None)
    return bool(queued or (progress and ((await asyncio.to_thread(progress)) or {}).get("active")))


async def _release_media(swap: "_Swap", subject: str) -> bool:
    """Unloads this call's media model once nothing uses it, with new requests held off meanwhile.
    False when another job outlasts the wait: unloading, or loading the chat model, would stop it."""
    from core.inference.media_keepwarm import admission_gate

    end = time.monotonic() + _RESTORE_WAIT_S
    while True:
        late = time.monotonic() >= end
        # A switch setup still in preflight holds its lock; the unload cancels one that never settles.
        if late or not _switch_lock(swap.owner).locked():
            async with admission_gate(swap.owner):
                if not await _media_in_use(swap.owner):
                    try:
                        await _unload_media(swap.owner, subject, swap.load_token)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "use_library_model: %s model unload failed: %s",
                            swap.kind,
                            exc,
                            exc_info = True,
                        )
                    return True
        if late:
            return False
        await asyncio.sleep(_LOAD_POLL_S)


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
    owner: str,
    name: str,
    pick,
    subject: str,
    deadline: float,
    abort,
    before_load = None,
    load_token = None,
) -> None:
    from fastapi import HTTPException

    from core.inference.media_auto_switch import maybe_auto_switch_media_model
    try:
        # openai_errors: only that shape carries the refusal code (model_loading, multi_model_always).
        await maybe_auto_switch_media_model(
            name,
            owner = owner,
            current_subject = subject,
            openai_errors = True,
            before_load = before_load,
            load_token = load_token,
        )
    except HTTPException as exc:
        # The switch answers within ~90 s and leaves a slow load running: wait the rest out here.
        if _http_code(exc) != "model_loading":
            raise
        await _await_loaded(owner, name, pick, deadline, abort)


async def _unload_media(owner: str, subject: str, load_token: str) -> None:
    """Unloads or cancels only that load; a no-op once another load replaced it."""
    from core.inference.gpu_arbiter import VIDEO
    from models.inference import MediaUnloadRequest

    if owner == VIDEO:
        from routes.video import unload_video_model as unload
    else:
        from routes.inference import unload_diffusion_model as unload
    request = MediaUnloadRequest(expected_load_id = load_token)
    await unload(request, current_subject = subject, via_api_key = False)


async def _restore_chat(swap: _Swap, subject: str) -> Optional[str]:
    """None on success, else why the evicted chat model is not back."""
    from fastapi import HTTPException

    from core.inference.chat_media_swap import ChatSnapshot, StudioChat
    from core.inference.gpu_residency import current_policy
    from core.inference.llama_keepwarm import loaded_identity

    if swap.chat_identity is None:
        return None
    snap = ChatSnapshot(
        identity = swap.chat_identity,
        launch = swap.chat_launch,
        extra = {"user_loaded": swap.chat_user_loaded},
    )
    may_evict = await asyncio.to_thread(current_policy) != "always"
    end = time.monotonic() + _RESTORE_WAIT_S
    while True:
        if _seat_taken():
            same = loaded_identity() == swap.chat_identity
            return None if same else "another model was loaded in its place"
        blocked = False

        def admit() -> None:
            # Under the gates, which hold other loads and new media requests off.
            nonlocal blocked
            if _seat_taken():
                raise RuntimeError("another model was loaded first")
            blocked = may_evict and _any_media_job()
            if blocked:
                raise RuntimeError("an image or video job is running")

        try:
            await _own_task(StudioChat(subject).reload(snap, None, admit))
            return None
        except Exception as exc:  # noqa: BLE001 - reported in the tool result
            if _seat_taken():
                continue
            if not blocked:
                logger.warning(
                    "use_library_model: chat model reload failed: %s", exc, exc_info = True
                )
                return _detail(exc) if isinstance(exc, HTTPException) else "it did not come back up"
        if time.monotonic() >= end:
            return "another image or video job is still running"
        await asyncio.sleep(_LOAD_POLL_S)


def _seat_taken() -> bool:
    """A model of any engine is loaded as the primary chat model."""
    from core.inference import model_slots
    from core.inference.llama_keepwarm import loaded_identity
    from routes.inference import _loaded_slot_ident

    return model_slots.in_slot(None, lambda: loaded_identity() or _loaded_slot_ident()) is not None


def _media_queued_for_eviction(owner: str, mode: Optional[str]) -> bool:
    """Queued jobs need the resident model this load replaces. The switch's drain sees only started ones."""
    from core.inference.gpu_arbiter import VIDEO
    from core.inference.media_switch_backends import load_takes_the_gpu
    from routes.inference import queued_image_count
    from routes.video import queued_video_count

    same, other = queued_image_count, queued_video_count
    if owner == VIDEO:
        same, other = other, same
    # Always refuses a load that needs the other backend's memory, and a CPU load takes none.
    return bool(same() or (mode != "always" and other() and load_takes_the_gpu()))


def _any_media_job() -> bool:
    """An image or video load, render or queued job, which loading the chat model would stop."""
    from core.inference.gpu_residency import MEDIA_OWNERS, _media_busy
    from routes.inference import queued_image_count
    from routes.video import queued_video_count

    return bool(
        queued_image_count()
        or queued_video_count()
        or any(any(_media_busy(owner)) for owner in MEDIA_OWNERS)
    )


def _remember_chat(swap: _Swap) -> None:
    from core.inference.llama_keepwarm import launch_to_replay, loaded_identity
    from routes.inference import get_llama_cpp_backend

    swap.chat_identity = loaded_identity()
    if swap.chat_identity is not None:
        swap.chat_launch = launch_to_replay()
        swap.chat_user_loaded = bool(
            getattr(get_llama_cpp_backend(), "_loaded_by_user_action", False)
        )


def _unload_refusal() -> Optional[str]:
    """Why the chat model must stay loaded, by the rules of chat_media_swap; None when it may go."""
    from core.inference import gpu_arbiter, model_slots
    from core.inference.chat_media_swap import ERR_BUSY as ERR_CHAT_BUSY
    from routes.inference import get_llama_cpp_backend
    from utils.account_context import current_account_id

    if _other_chats():
        return ERR_CHAT_BUSY
    if model_slots.slots:
        return ERR_KEPT_MODELS
    loaded_by = gpu_arbiter.owner_account(gpu_arbiter.CHAT)
    if loaded_by not in (None, current_account_id()) or getattr(
        get_llama_cpp_backend(), "_native_grant_backed", False
    ):
        return ERR_NOT_RESTORABLE
    return None


async def _take_chat_seat(swap: _Swap) -> Optional[str]:
    """Unloads the chat model, or says why not. Checked under the gates that keep a new chat from starting."""
    from core.inference.chat_media_swap import ERR_MEDIA_BUSY
    from core.inference.llama_keepwarm import inference_lifecycle_gate, model_load_gate

    abort = _abort_event()
    try:
        async with model_load_gate(abort), inference_lifecycle_gate(abort):
            _remember_chat(swap)
            refusal = _unload_refusal()
            if refusal is None and await asyncio.to_thread(_any_media_job):
                refusal = ERR_MEDIA_BUSY
            if refusal is None and swap.chat_identity is None:
                # A model in the chat seat also replaces an NPU chat; media and decision models do not.
                if _npu_chat() or await _non_gguf_chat():
                    refusal = ERR_NON_GGUF_CHAT
            if refusal is not None:
                swap.chat_identity = None
                return refusal
            await asyncio.to_thread(_evict_chat_model)
    except asyncio.CancelledError:
        # The gates raise this for a stop while they wait.
        if not abort.is_set():
            raise
        return ERR_STOPPED
    return None


async def _leave_chat_seat(name: str) -> None:
    """Unloads ``name`` from the chat seat once no other chat generates on it; a model another request
    switched in since stays, as do models loaded beside it. Not the chat unload, which would wait on
    this chat's own request."""
    from core.inference import model_slots
    from core.inference.llama_keepwarm import inference_lifecycle_gate, model_load_gate
    from core.scheduled_tasks.scheduler import _primary_serves

    end = time.monotonic() + _RESTORE_WAIT_S
    while time.monotonic() < end:
        async with model_load_gate(), inference_lifecycle_gate():
            if not model_slots.in_slot(None, lambda: _primary_serves(name)):
                return
            if not _other_chats(model_slots.all_generations()):
                await asyncio.to_thread(
                    _unload_primary_only if model_slots.slots else _evict_chat_model
                )
                return
        await asyncio.sleep(_POLL_S)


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


def _other_chats(beside = frozenset()) -> int:
    """Generations besides the calling chat's and ``beside``. A stopped chat is unregistered before
    this call's cleanup ends, so its own is excluded by name where it is known."""
    from state import active_generations

    own = _OWN_CHAT.get()
    if own is not None:
        return active_generations.count(None, {*beside, own})
    return max(0, active_generations.count(None, beside) - 1)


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
                "chat", "chat", deadline, abort, lambda: _on_chat_seat(arguments, model, swap, run)
            )

        music = await asyncio.to_thread(_music_model, name)
        if music is not None:
            return await on_seat(
                music, lambda: _compose_music(music, prompt, arguments, subject, workdir)
            )
        decision = await asyncio.to_thread(_decision_model, name)
        if decision is not None:
            return await _locked(
                "chat",
                "chat",
                deadline,
                abort,
                lambda: _decide_with(decision, prompt, arguments, swap),
            )
        row = await _catalog_row(name)
        task, model = (getattr(row, "task", None), row.id) if row is not None else ("missing", name)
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

    async def render():
        with multi_model_mode_for_request(mode):
            return await _swap_and_render_as(
                arguments, prompt, swap, ticket, abort, deadline, name, pick, mode, workdir
            )

    return await _locked(swap.owner, swap.kind, deadline, abort, render)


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

    from core.inference.chat_media_swap import ERR_MEDIA_BUSY
    from core.inference.ensure_model import media_load_keeps_chat
    from core.inference.llama_keepwarm import loaded_identity
    from core.inference.media_model_index import satisfied_by
    from core.inference.media_switch_backends import backend_for
    from utils.account_context import current_account

    subject = current_account().username
    before = await asyncio.to_thread(backend_for(swap.owner).status)
    resident = satisfied_by(before, name, pick)
    keeps_chat = True
    if not resident:
        _remember_chat(swap)
        keeps_chat = await asyncio.to_thread(media_load_keeps_chat, swap.owner)
        if swap.chat_identity is None and not keeps_chat and await _non_gguf_chat():
            return ERR_NON_GGUF_CHAT
        refusal = _unload_refusal() if not keeps_chat and mode != "always" else None
        if refusal is not None:
            return refusal

    async def load_refusal() -> Optional[str]:
        if await asyncio.to_thread(_media_queued_for_eviction, swap.owner, mode):
            return ERR_MEDIA_BUSY
        if mode == "always" or await asyncio.to_thread(media_load_keeps_chat, swap.owner):
            return None
        _remember_chat(swap)
        refusal = _unload_refusal()
        if refusal is None and swap.chat_identity is None and await _non_gguf_chat():
            refusal = ERR_NON_GGUF_CHAT
        return refusal

    async def before_load() -> None:
        """Again under the switch's gates: another chat, a queued job or a stop can have come while it waited."""
        refusal = await load_refusal()
        if abort.is_set() or swap.closed:
            refusal = ERR_STOPPED
        if refusal is not None:
            raise HTTPException(status_code = 409, detail = refusal.removeprefix("Error: "))
        swap.loaded_media = True

    try:
        if not resident:
            if mode == "always" and swap.chat_identity is not None and not keeps_chat:
                return ERR_KEEP_NO_FIT.format(model = pick.model_id, kind = swap.kind)
            try:
                await _load_media(
                    swap.owner, name, pick, subject, deadline, abort, before_load, swap.load_token
                )
            finally:
                swap.chat_unloaded = swap.chat_identity is not None and loaded_identity() is None
        if abort.is_set():
            return ERR_STOPPED
        if not resident:
            # The switch is a no-op once Switch model by request is off, leaving another model loaded.
            after = await asyncio.to_thread(backend_for(swap.owner).status)
            if not satisfied_by(after, name, pick):
                return ERR_NOT_SWITCHED.format(model = pick.model_id, kind = swap.kind)
        if swap.kind == "video":
            from core.inference.generate_video_tool import STILL_RENDERING_MSG, STOPPED_MSG

            clip = await _render_video(arguments, prompt, name, abort, deadline, workdir)
            late = clip == STOPPED_MSG and time.monotonic() >= deadline
            if swap.loaded_media and (late or clip == STILL_RENDERING_MSG):
                # Not on the Video page later: the put back unloads the model under it.
                return ERR_CLIP_LATE
            return _Clip(clip)
        return await _render_image(arguments, prompt, name, pick, ticket, abort)
    except asyncio.TimeoutError:
        return ERR_TIMEOUT
    except HTTPException as exc:
        # The Always refusal names the setting, which this call overrode.
        if mode == "always" and _http_code(exc) == "multi_model_always":
            return ERR_KEEP_NO_FIT.format(model = pick.model_id, kind = swap.kind)
        return "Error: " + _detail(exc)
    finally:
        swap.closed = True
        # Shielded: a stop must never leave the chat without its model.
        swap.note = await asyncio.shield(_put_back(swap, subject))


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


async def _put_back(swap: _Swap, subject: str) -> str:
    from core.inference.llama_keepwarm import loaded_identity
    from utils.multi_model_settings import saved_multi_model_mode

    if swap.loaded_media and not await _release_media(swap, subject):
        if swap.chat_identity in (None, loaded_identity()):
            return ""
        return ERR_RESTORE.format(detail = f"another {swap.kind} job is still running")
    # Under this call's "off" the reload would unload models kept beside chat since.
    with saved_multi_model_mode():
        failure = await _restore_chat(swap, subject)
    return ERR_RESTORE.format(detail = failure) if failure else ""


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
    elif swap.loaded_media and swap.chat_identity is not None:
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
        tts = [model.id for model in downloaded_models("tts")]
    except Exception:  # noqa: BLE001 - no audio.cpp here
        tts = []
    return tts, [obj["id"] for obj in _stt_model_objects(0)]


def _evict_chat_model() -> None:
    """As an image load does mid tool call: the chat switch would wait on this chat's own request."""
    from core.inference import gpu_arbiter

    gpu_arbiter._evict_chat()
    gpu_arbiter.release(gpu_arbiter.CHAT)


def _unload_primary_only() -> None:
    from core.inference import model_slots
    from routes.inference import _unload_primary, release_chat_gpu_claim

    model_slots.in_slot(None, _unload_primary)
    release_chat_gpu_claim()


async def _unload_llm(name: str, subject: str) -> None:
    from core.scheduled_tasks.scheduler import _model_is_loaded
    from models.inference import UnloadRequest
    from routes.inference import _unload_model_impl

    if not _model_is_loaded(name):
        return
    try:
        await _own_task(_unload_model_impl(UnloadRequest(model_path = name), subject))
    except Exception as exc:  # noqa: BLE001 - in use by another request; the answer still counts
        logger.warning("use_library_model: %s was left loaded: %s", name, _detail(exc))


# Gets an entry when this call's own request starts a load, rather than using a model already there.
_LOADS: contextvars.ContextVar = contextvars.ContextVar("library_model_loads", default = None)


def _switch_request(label: str):
    """An in-process request that may load its model. Unless the load evicts nothing, it is refused
    while an image or video job runs or once another request's model is in the chat seat."""
    from fastapi import HTTPException

    from core.inference.chat_media_swap import ERR_MEDIA_BUSY
    from core.scheduled_tasks.scheduler import _producer_request
    from routes.inference import allow_model_switch_for_request, require_for_model_switch
    from utils.multi_model_settings import get_multi_model_mode

    request = _producer_request(None, label, _abort_event(), "UTC", loaded_only = False)
    allow_model_switch_for_request(request.scope)
    loads = _LOADS.get()

    def admit() -> None:
        if get_multi_model_mode() != "always":
            refusal = (
                ERR_MEDIA_BUSY if _any_media_job() else ERR_SEAT_TAKEN if _seat_taken() else ""
            )
            if refusal:
                raise HTTPException(status_code = 409, detail = refusal.removeprefix("Error: "))
        if loads is not None:
            loads.append(label)

    require_for_model_switch(request.scope, admit)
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
        {"model": name, "messages": [{"role": "user", "content": prompt}], "stream": False}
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
        return (await _own_task(run()))[0]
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
        refusal = await _take_chat_seat(swap)
        if refusal is not None:
            return refusal
        try:
            with multi_model_mode_for_request("off"):
                text, _ = await _own_task(run())
        finally:
            await _leave_chat_seat(name)
    finally:
        swap.note = await asyncio.shield(_put_back(swap, subject))
    if text.startswith("Error"):
        return text
    return _with_note(text, _unloaded_note(swap, name))


async def _non_gguf_chat() -> bool:
    """A Transformers chat model holds the GPU but has no launch to restore it from."""
    from core.inference import get_inference_backend

    orchestrator = await asyncio.to_thread(get_inference_backend)
    return bool(getattr(orchestrator, "active_model_name", None))


def _npu_chat() -> bool:
    from core.inference import model_slots
    from routes.inference import _resident_npu_model
    return model_slots.in_slot(None, _resident_npu_model) is not None


async def _ask_llm(prompt: str, name: str, subject: str) -> tuple[str, bool]:
    text, refused = await _complete_llm(name, prompt, subject)
    return (text if refused or text.startswith("Error") else f"{name} answered:\n{text}"), refused


def _sings_lyrics(model: str, path: Optional[str]) -> bool:
    """MiniMax Music 3 in its native form, which the catalog lists as text-to-speech."""
    from core.inference.native_audio import _native_audio_type
    return "minimax_music3" in (_native_audio_type(model), path and _native_audio_type(path))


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
    raw = await asyncio.to_thread(lambda: open(path, "rb").read())
    engine = await asyncio.to_thread(_stt_engine_for_model, name)
    serving = _resolve_serving_stt_engine(engine)
    before = await asyncio.to_thread(_resident_stt, serving)
    request = _producer_request(
        None, "library-model-transcribe", _abort_event(), "UTC", loaded_only = False
    )
    try:
        result = await _transcribe_audio_result(raw, name, None, False, engine, request = request)
    except HTTPException as exc:
        return "Error: " + _detail(exc)
    finally:
        after = await asyncio.to_thread(_resident_stt, serving)
        # Only the model this call named: another transcription may have loaded a different one since.
        if after and after != before and _same_stt(after, name):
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
    """A decision model cannot load while the chat model holds the GPU, so only false keeps it loaded,
    and false is then refused."""
    from fastapi import HTTPException

    from core.inference.llama_keepwarm import loaded_identity
    from core.systemone import catalog, laya_runtime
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
    holds_gpu = loaded_identity() is not None
    non_gguf = not holds_gpu and await _non_gguf_chat()
    if (holds_gpu or non_gguf) and mode == "always":
        return ERR_KEEP_NO_FIT.format(model = name, kind = "model")
    if non_gguf:
        return ERR_NON_GGUF_CHAT
    subject = current_account().username
    try:
        if holds_gpu:
            refusal = await _take_chat_seat(swap)
            if refusal is not None:
                return refusal
        started: list[int] = []
        token = laya_runtime.started_loads.set(started)
        try:
            while True:
                try:
                    result = await _decide(checkpoint, prompt, parsed)
                    break
                except HTTPException as exc:
                    # A request waits 20 s for a load; this call's own may take longer.
                    if not started or _error_type(exc) != "model_loading":
                        raise
                if _abort_event().is_set():
                    return ERR_STOPPED
                await asyncio.sleep(_POLL_S)
        finally:
            laya_runtime.started_loads.reset(token)
            # Not a model that was resident before, nor one the Decision API is loading.
            if started:
                await asyncio.to_thread(laya_runtime.unload, load_id = started[-1])
        result.pop("_backend", None)
    except HTTPException as exc:
        return "Error: " + _detail(exc)
    finally:
        swap.note = await asyncio.shield(_put_back(swap, subject))
    text = f"{name} decided:\n{json.dumps(result, ensure_ascii = False)}"
    if holds_gpu:
        return _with_note(text, _unloaded_note(swap, name))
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
        return [
            name for name in catalog.CHECKPOINTS if laya_runtime.is_cached(catalog.resolve(name))
        ]
    except Exception:  # noqa: BLE001 - no decision runtime here
        return []


def _settings_decision_model() -> Optional[str]:
    try:
        from utils import systemone_settings
        return _decision_model(systemone_settings.get_model())
    except Exception:  # noqa: BLE001 - no decision runtime here
        return None


def _decision_model(name: str) -> Optional[str]:
    return name if name in _decision_ids() else None
