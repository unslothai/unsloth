# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
from contextvars import ContextVar
import os
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Optional

from core.inference.stream_errors import LlamaStreamError
from loggers import get_logger
from pydantic import SecretStr

logger = get_logger(__name__)

SWAP_SETTING_KEY = "chat_image_swap"
SWAP_MODEL_SETTING_KEY = "chat_image_swap_model"
SWAP_ENV = "UNSLOTH_CHAT_IMAGE_SWAP"
SWAP_MODEL_ENV = "UNSLOTH_CHAT_IMAGE_SWAP_MODEL"

ERR_STOPPED = "Error: image generation was stopped."
ERR_LOAD_POLICY = (
    "Error: this credential may not load or unload models, so chat cannot swap to the image model. "
    "Load the image model on the Images page, or use a key allowed to switch models."
)
ERR_NO_DEFAULT = (
    "Error: no image model is loaded and no default image model is set for chat. Pick one on the "
    "Images page once, or set one in Settings."
)

ERR_BUSY = "Error: another chat is generating on this model. Try again when it finishes."
ERR_MEDIA_BUSY = "Error: an image or video job is running. Try again when it finishes."

SWAP_BUDGET_S = 900.0
NEXT_PICTURE_WAIT_S = 20.0

# Per account: one account's last load must neither steer nor reveal another account's swap.
_last_image_model: dict[str, str] = {}


# The CLI can select a generator for this request without changing the owner's preferences.
request_image_model: ContextVar[Optional[str]] = ContextVar("chat_image_model", default = None)
request_image_build: ContextVar[Optional[str]] = ContextVar("chat_image_build", default = None)
attached_pictures: ContextVar[tuple[str, ...]] = ContextVar("chat_attached_pictures", default = ())
# The file name of the chat's newest picture, when Studio made it after the last one the user attached.
last_made_picture: ContextVar[Optional[str]] = ContextVar("chat_last_made_picture", default = None)
made_in_this_reply: ContextVar[Optional[list]] = ContextVar("chat_made_in_this_reply", default = None)
connected_orders: ContextVar[Optional[list]] = ContextVar("chat_connected_orders", default = None)
paid_question: ContextVar[Any] = ContextVar("chat_paid_question", default = None)


def ask_before_paid(tool_name: str) -> Any:
    from core.inference.media_chat_tools import PICTURE_CHAT_TOOLS
    question = paid_question.get() if tool_name in PICTURE_CHAT_TOOLS else None
    return question if question is not None and question.is_open() else None


class SwapUnavailable(RuntimeError):
    """The swap cannot start; nothing was changed. The message is the tool result."""


class SwapStopped(RuntimeError):
    pass


class ChatNotRestored(RuntimeError):
    pass


def _env_bool(name: str) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None:
        return None
    return raw.strip().lower() in ("1", "true", "yes", "on")


def swap_enabled(*, explicit_image: bool = False) -> bool:
    env = _env_bool(SWAP_ENV)
    if env is not None:
        return env
    if explicit_image or request_image_model.get():
        return True
    try:
        from utils.openai_auto_switch_settings import _cached_setting, _coerce_bool
        return bool(_coerce_bool(_cached_setting(SWAP_SETTING_KEY, None)))
    except Exception:  # noqa: BLE001 - an unreadable setting is the default, off
        return False


def _account_key() -> str:
    from utils.account_context import current_account_id
    return current_account_id()


def remember_image_model(model_id: Optional[str], *, account_id: Optional[str] = None) -> None:
    if isinstance(model_id, str) and model_id.strip():
        _last_image_model[account_id or _account_key()] = model_id.strip()


def named_image_model() -> Optional[str]:
    if name := request_image_model.get():
        return name
    env = os.environ.get(SWAP_MODEL_ENV)
    if env and env.strip():
        return env.strip()
    try:
        from utils.openai_auto_switch_settings import _cached_setting
        stored = _cached_setting(SWAP_MODEL_SETTING_KEY, None)
        if isinstance(stored, str) and stored.strip():
            return stored.strip()
    except Exception:  # noqa: BLE001
        pass
    last = _last_image_model.get(_account_key())
    return last or None


def default_image_model() -> Optional[str]:
    if name := named_image_model():
        return name
    try:
        from core.inference.media_locality import is_edit_only
        from core.inference.media_model_index import (
            IMAGE_TASK,
            available_media_model_ids,
            resolve_local_media_model,
        )
        ids = [
            name
            for name in available_media_model_ids(IMAGE_TASK)
            if (pick := resolve_local_media_model(name, task = IMAGE_TASK)) is not None
            and not is_edit_only(pick)
        ]
    except Exception:  # noqa: BLE001
        ids = []
    return ids[0] if len(ids) == 1 else None


@dataclass
class ChatSnapshot:
    identity: Any
    launch: Any
    model: Optional[str] = None
    context_length: Optional[int] = None
    extra: dict = field(default_factory = dict)
    credential: Optional[tuple[str, SecretStr]] = field(default = None, repr = False)


_transformers_load: Optional[ChatSnapshot] = None


def _transformers_resident():
    from routes.inference import _peek_inference_backend

    backend = _peek_inference_backend()
    name = getattr(backend, "active_model_name", None)
    if not name or not getattr(backend, "_proc", None):
        return None
    entry = backend.models.get(name)
    return (name, backend._proc, id(entry)), entry


def _transformers_identity():
    resident = _transformers_resident()
    return resident[0] if resident else None


def _transformers_snapshot_for_account() -> Optional[ChatSnapshot]:
    snap = _transformers_load
    if snap is None or snap.identity != _transformers_identity():
        return None
    if snap.credential is not None and snap.credential[0] != _account_key():
        return None
    return snap


def remember_transformers_load(request, response, user_initiated: bool) -> None:
    global _transformers_load
    previous = _transformers_load
    _transformers_load = None
    if (
        response.is_gguf
        or response.is_npu
        or response.is_audio
        or response.is_diffusion
        or response.engine != "auto"
        or request.native_path_lease
    ):
        return
    resident = _transformers_resident()
    if resident is None:
        return
    identity, entry = resident
    entry = entry or {}
    if response.status == "already_loaded":
        if previous is not None and previous.identity == identity:
            launch = previous.launch.model_copy(
                update = {"n_parallel": entry.get("parallel_slots", previous.launch.n_parallel)}
            )
            if request._advertised_id:
                launch._advertised_id = request._advertised_id
            credential = previous.credential
            if request.hf_token and credential is not None and credential[0] == _account_key():
                credential = (credential[0], SecretStr(request.hf_token))
            _transformers_load = replace(
                previous,
                launch = launch,
                credential = credential,
                extra = {**previous.extra, "user_loaded": user_initiated},
            )
        return

    _transformers_load = ChatSnapshot(
        identity = identity,
        model = response.model,
        credential = (_account_key(), SecretStr(request.hf_token)) if request.hf_token else None,
        launch = request.model_copy(
            update = {
                "load_in_4bit": entry.get("load_in_4bit_requested", request.load_in_4bit),
                "mlx_preserve_dtype": entry.get("mlx_preserve_dtype", request.mlx_preserve_dtype),
                "max_seq_length": entry.get("max_seq_length_requested", request.max_seq_length),
                "n_parallel": entry.get("parallel_slots", request.n_parallel),
                "hf_token": None,
                "force_cancel_active": False,
                "force_reload": False,
                "alongside": False,
                "load_request_id": None,
                # One-shot admission checks: a replay targets the slot the swap emptied.
                "expected_resident": None,
                "require_idle": False,
            }
        ),
        extra = {
            "transformers": True,
            "mlx": bool(response.is_mlx),
            "user_loaded": user_initiated,
        },
    )


@dataclass
class Picture:
    render: Any
    stop: Callable[[], None]
    loras: Optional[list[dict]]
    cancelled: Callable[[], bool]
    result: concurrent.futures.Future = field(default_factory = concurrent.futures.Future)


class PictureBatch:
    def __init__(self, pictures: int = 1) -> None:
        self._left = pictures
        self._trip: Optional[RoundTrip] = None
        self._future: Optional[concurrent.futures.Future] = None

    def chat_is_away(self) -> bool:
        return self._future is not None and not self._future.done()

    def started(self, trip: RoundTrip, future: concurrent.futures.Future) -> None:
        self._trip, self._future = trip, future
        self._release_after_last()

    def _release_after_last(self) -> None:
        if self._left <= 0:
            self._trip.no_more.set()

    def take(self, name: str, picture: Picture) -> bool:
        self._left -= 1
        if self._trip is None:
            return False
        if self._trip.image_model == name and self._trip.accept(picture):
            self._release_after_last()
            return True
        self.close(None)
        self.check_chat()
        return False

    def wait(self, picture: Picture, cancel_event, render_limit_s: float, budget_s: float) -> str:
        return _wait_in_tool(
            self._trip, self._future, picture, cancel_event, render_limit_s, budget_s
        )

    def close(self, timeout: Optional[float]) -> bool:
        if self._trip is not None:
            self._trip.no_more.set()
            concurrent.futures.wait([self._future], timeout)
        return not self.chat_is_away()

    def check_chat(self) -> None:
        if self._trip is not None and self._trip.chat_lost:
            raise LlamaStreamError(
                "The chat model could not be loaded back after the picture. Load it again, then "
                "send the message once more."
            )


picture_batch: ContextVar[Optional[PictureBatch]] = ContextVar("chat_picture_batch", default = None)


@dataclass
class RoundTrip:
    """``chat`` / ``media`` are async adapters (Studio's or test fakes)."""

    chat: Any
    media: Any
    image_model: str
    cancel: threading.Event = field(default_factory = threading.Event)
    events: list = field(default_factory = list)
    timings: dict = field(default_factory = dict)
    on_cancel: Optional[Callable[[], None]] = None
    render_started: Optional[float] = None
    # Keep new requests out through swap cleanup and Transformers restore.
    hold_requests: Optional[Callable[[], Any]] = None
    # True while this turn is the only generation; re-read under the gate, which does not drain earlier chats.
    still_alone: Optional[Callable[[], bool]] = None
    # True while an image or video load or render is running: the swap never evicts around one.
    media_busy: Optional[Callable[[], bool]] = None
    beside_first: bool = False
    picture: Optional[Picture] = None
    waiting: bool = False
    chat_lost: bool = False
    no_more: threading.Event = field(default_factory = threading.Event)
    _next_lock: threading.Lock = field(default_factory = threading.Lock, repr = False)

    def stop(self) -> None:
        self.cancel.set()
        if self.on_cancel is not None:
            try:
                self.on_cancel()
            except Exception:  # noqa: BLE001
                pass

    def _note(
        self,
        event: str,
        started: Optional[float] = None,
        **info,
    ) -> None:
        if started is not None:
            self.timings[event] = round(time.monotonic() - started, 3)
        self.events.append(event)
        logger.info(
            "chat image swap: %s%s%s",
            event,
            f" in {self.timings[event]:.2f}s" if started is not None else "",
            "".join(f" {k}={v}" for k, v in info.items()),
        )

    def _stopped(self) -> bool:
        # The tool thread passes a stop on up to 0.25 s late, or later on a busy computer.
        return self.cancel.is_set() or (self.picture is not None and self.picture.cancelled())

    def _check(self) -> None:
        if self._stopped():
            raise SwapStopped()

    def accept(self, picture: Picture) -> bool:
        with self._next_lock:
            # The load may have baked its adapters in.
            if not self.waiting or picture.loras != self.picture.loras:
                return False
            self.waiting = False
            self.media.set_render(picture.render)
            self.on_cancel = picture.stop
            self.picture = picture
            return True

    async def _next_picture(self, result: str) -> bool:
        drawn = self.picture
        if drawn is None or result.startswith("Error"):
            return False
        self.render_started = None
        deadline = time.monotonic() + NEXT_PICTURE_WAIT_S
        self.waiting = True
        drawn.result.set_result(result)
        try:
            while True:
                with self._next_lock:
                    if self.picture is not drawn:
                        return True
                    if self.no_more.is_set() or drawn.cancelled() or time.monotonic() >= deadline:
                        self.waiting = False
                        return False
                await asyncio.sleep(0.02)
        finally:
            self.waiting = False

    async def _step(self, name: str, coro: Awaitable, **info):
        started = time.monotonic()
        result = await coro
        self._note(name, started, **info)
        return result

    async def run(self) -> str:
        total = time.monotonic()
        snap = await self.chat.snapshot()
        if snap is None:
            raise SwapUnavailable(
                "Error: the chat model cannot be swapped out for the image model "
                "(load a single GGUF, MLX or Transformers chat model)."
            )
        if self._stopped():
            return ERR_STOPPED
        prepare = getattr(self.media, "prepare", None)
        if prepare is not None:
            # A pick that cannot load is refused while chat is still up, not after evicting it.
            try:
                await prepare(self.image_model)
            except SwapUnavailable:
                raise
            except Exception as exc:  # noqa: BLE001
                raise SwapUnavailable(f"Error: image generation failed: {exc}") from exc
        gate = contextlib.AsyncExitStack()
        if self.hold_requests is not None:
            try:
                await gate.enter_async_context(self.hold_requests())
            except asyncio.CancelledError:
                if self.cancel.is_set():
                    return ERR_STOPPED
                raise
        try:
            if self.still_alone is not None and not self.still_alone():
                raise SwapUnavailable(ERR_BUSY)
            if self.media_busy is not None and await asyncio.to_thread(self.media_busy):
                raise SwapUnavailable(ERR_MEDIA_BUSY)
            if not await self.chat.is_resident(snap):
                raise SwapUnavailable("Error: the chat model changed before the image swap.")
            if self._stopped():
                return ERR_STOPPED
            return await self._run_held(snap, gate, total)
        finally:
            await gate.aclose()

    async def _run_held(self, snap: ChatSnapshot, gate, total: float) -> str:
        try:
            kv = await self._step("chat_kv_saved", self.chat.save_kv(snap, self.cancel.is_set))
        except Exception as exc:  # noqa: BLE001 - without it the follow-up reprocesses the prompt
            logger.info("chat image swap: KV save failed: %s", exc)
            kv = None
        if self._stopped():
            await self.chat.discard_kv(kv)
            return ERR_STOPPED
        unloaded = False
        media_touched = False
        result: Optional[str] = None
        error: Optional[BaseException] = None
        beside = False
        try:
            if not self.beside_first:
                try:
                    await self._step("chat_unloaded", self.chat.unload(snap), model = snap.model)
                finally:
                    # A failed eviction may still have taken chat down.
                    unloaded = not await self.chat.is_resident(snap)
                self._check()
            media_touched = True
            try:
                await self._step(
                    "image_loaded",
                    self.media.load(self.image_model, self.cancel.is_set),
                    model = self.image_model,
                )
            finally:
                if self.beside_first:
                    unloaded = not await self.chat.is_resident(snap)
                    beside = not unloaded
                    if unloaded:
                        self._note("chat_unloaded", model = snap.model, by = "arbiter")
            while True:
                self._check()
                self.render_started = time.monotonic()
                result = await self._step(
                    "image_generated", self.media.generate(self.cancel.is_set)
                )
                if not unloaded or not await self._next_picture(result):
                    break
        except SwapStopped:
            result = ERR_STOPPED
        except BaseException as exc:  # noqa: BLE001 - every failure still restores chat
            error = exc
        finally:
            # A stopped beside load may still be loading in the background: only a finished render keeps it.
            # A load with adapters is not kept: later images without them would still get them.
            adapters = getattr(self.media, "loras", None)
            if beside and error is None and result != ERR_STOPPED and not adapters:
                media_touched = False
                self._note("image_kept_beside_chat")
            if media_touched:
                try:
                    await self._step("image_unloaded", self.media.unload())
                except Exception as exc:  # noqa: BLE001 - chat reload evicts it anyway
                    logger.warning("chat image swap: image unload failed: %s", exc)
            if not unloaded or not snap.extra.get("transformers"):
                # The GGUF auto-switch path acquires its own lifecycle gates.
                await gate.aclose()
            if unloaded:
                await self._restore(snap, kv)
            else:
                await self.chat.discard_kv(kv)
        self.timings["total"] = round(time.monotonic() - total, 3)
        if error is not None:
            if isinstance(error, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
                raise error
            return f"Error: image generation failed: {error}"
        self._note("tool_result_returned")
        return result if result is not None else "Error: the image model returned no image."

    async def _restore(self, snap: ChatSnapshot, kv) -> None:
        last: Optional[BaseException] = None
        for attempt in range(2):
            started = time.monotonic()
            try:
                await self.chat.reload(snap, kv if attempt == 0 else None)
                self._note("chat_reloaded", started, model = snap.model, kv = bool(kv and attempt == 0))
                return
            except Exception as exc:  # noqa: BLE001
                last = exc
                logger.warning(
                    "chat image swap: chat reload attempt %d failed: %s", attempt + 1, exc
                )
        self.chat_lost = True
        raise ChatNotRestored(f"the chat model could not be loaded back: {last}")


class StudioChat:
    """Never the route unload: it refuses (or cancels) this very turn's generation."""

    def __init__(self, subject: str):
        self.subject = subject

    @staticmethod
    def _llama():
        from routes.inference import get_llama_cpp_backend
        return get_llama_cpp_backend()

    async def snapshot(self) -> Optional[ChatSnapshot]:
        from core.inference import model_slots
        from core.inference.llama_keepwarm import launch_to_replay, loaded_identity

        llama = self._llama()
        if llama.is_loaded and (
            getattr(llama, "_native_grant_backed", False) or getattr(llama, "holds_no_vram", False)
        ):
            return None
        if list(model_slots.slots):
            raise SwapUnavailable(
                "Error: other chat models are kept loaded beside this one; unload them to let chat "
                "swap to the image model."
            )
        from core.inference import gpu_arbiter
        from utils.account_context import current_account_id

        owner = gpu_arbiter.owner_account(gpu_arbiter.CHAT)
        if owner is not None and owner != current_account_id():
            raise SwapUnavailable(
                "Error: the chat model was loaded by another account, so this chat cannot unload it "
                "for the image model."
            )
        if not llama.is_loaded:
            return _transformers_snapshot_for_account()
        identity = loaded_identity()
        launch = launch_to_replay(llama)
        if identity is None or launch is None:
            return None
        return ChatSnapshot(
            identity = identity,
            launch = launch,
            model = getattr(llama, "model_identifier", None),
            context_length = getattr(llama, "_effective_context_length", None),
            # The reload path marks it an API load; a UI-picked chat keeps its idle-unload exemption.
            extra = {
                "user_loaded": bool(getattr(llama, "_loaded_by_user_action", False)),
                "process": getattr(llama, "_process", None),
            },
        )

    async def save_kv(self, snap: ChatSnapshot, should_abort) -> Optional[dict]:
        if snap.extra.get("mlx"):
            from routes.inference import _peek_inference_backend
            save = _peek_inference_backend().save_prompt_cache_for_resume
        elif snap.extra.get("transformers"):
            return None
        else:
            save = self._llama().save_slots_for_resume
        try:
            return await asyncio.to_thread(save, should_abort)
        except Exception as exc:  # noqa: BLE001 - a cold prompt reprocess still works
            logger.info("chat image swap: KV save skipped: %s", exc)
            return None

    async def unload(self, snap: ChatSnapshot) -> None:
        from core.inference import gpu_arbiter
        from utils.account_context import current_account_id

        # Evicts chat under "off" regardless of the user's policy; raises if another account is generating.
        await asyncio.to_thread(
            gpu_arbiter.acquire_for,
            gpu_arbiter.DIFFUSION,
            None,
            policy = "off",
            account_id = current_account_id(),
        )
        if self._llama().is_active or (snap.extra.get("transformers") and _transformers_identity()):
            raise RuntimeError("the chat model did not unload")

    async def is_resident(self, snap: ChatSnapshot) -> bool:
        from core.inference.llama_keepwarm import loaded_identity

        if snap.extra.get("transformers"):
            return _transformers_identity() == snap.identity
        llama = self._llama()
        return (
            llama.is_loaded
            and loaded_identity() == snap.identity
            and getattr(llama, "_process", None) is snap.extra["process"]
        )

    async def reload(self, snap: ChatSnapshot, kv: Optional[dict]) -> None:
        from core.inference.llama_keepwarm import (
            end_in_process_request,
            loaded_identity,
            stash_for_reload,
            stash_unload_kv,
        )
        from routes.inference import (
            _RELOAD_ONLY_MODEL,
            _maybe_auto_switch_model,
            allow_model_switch_for_request,
        )

        if snap.extra.get("transformers"):
            from routes import inference

            if kv:
                from core.inference.llama_keepwarm import _set_kv_resume

                # Only the model's name: the whole identity would hold a Process.
                _set_kv_resume({**kv, "origin": "swap", "identity": snap.identity[:1]})
            launch = snap.launch
            if snap.credential is not None:
                account_id, token = snap.credential
                if account_id != _account_key():
                    raise SwapUnavailable("Only the account that loaded chat can restore it.")
                launch = launch.model_copy(update = {"hf_token": token.get_secret_value()})
            request = _in_process_request()

            def require_empty_chat_slot():
                from core.inference import model_slots
                if inference._loaded_slot_ident() or model_slots.busy():
                    raise SwapUnavailable(
                        "Another model took the slot before chat could be restored."
                    )

            inference.require_for_model_switch(request.scope, require_empty_chat_slot)
            await inference.load_model_gated(
                launch,
                request,
                self.subject,
                user_initiated = snap.extra["user_loaded"],
                current_request_counted = True,
                impl_kwargs = {"restoring_chat_swap": True},
                swap_gates_held = True,
            )
            return

        stash_for_reload(snap.identity, snap.launch)
        if kv:
            stash_unload_kv(kv)
        request = _in_process_request()
        allow_model_switch_for_request(request.scope)
        answered = False
        try:
            await _maybe_auto_switch_model(_RELOAD_ONLY_MODEL, request, self.subject)
            answered = True
        finally:
            end_in_process_request(request.scope, answered = answered)
        if loaded_identity() != snap.identity:
            raise RuntimeError(f"reloaded {loaded_identity()!r}, expected {snap.identity!r}")
        self._llama()._loaded_by_user_action = bool(snap.extra.get("user_loaded", False))

    async def discard_kv(self, kv: Optional[dict]) -> None:
        if kv:
            from core.inference.llama_keepwarm import _delete_resume_files
            _delete_resume_files(kv)


def _in_process_request():
    import sys

    from starlette.requests import Request

    from routes.inference import disable_auto_download_for_request

    app = getattr(sys.modules.get("main"), "app", None)
    path = "/api/inference/chat-image-swap"
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 0),
        "server": ("127.0.0.1", 0),
        "app": app,
        "state": {"generation_cancel_event": threading.Event(), "api_monitor_via_api_key": False},
    }
    disable_auto_download_for_request(scope)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(scope, receive)


def resolve_swap_pick(name: str):
    from core.inference.chat_image_models import resolve_chat_image_model
    from core.inference.gpu_arbiter import DIFFUSION
    from core.inference.media_auto_switch import _resolve_pick, _retired_copy_as_base
    from core.inference.media_model_index import IMAGE_TASK, MediaModelPick
    from utils.paths.path_utils import is_network_or_device_path

    pick = _resolve_pick(DIFFUSION, name, IMAGE_TASK) or resolve_chat_image_model(name)
    # A UNC / device path is never probed: on Windows the probe alone authenticates over SMB.
    if (
        pick is None
        and not is_network_or_device_path(name)
        and os.path.isfile(os.path.join(name, "model_index.json"))
    ):
        pick = MediaModelPick(name, name, None, "pipeline")
    return None if pick is None else _retired_copy_as_base(pick)


_FULL_BUILD = {"transformer_quant": "none", "text_encoder_quant": "none"}


def build_on_disk(pick, loras: Optional[list[dict]] = None) -> tuple[Optional[int], dict]:
    """(missing bytes, load settings) of the build that a swap loads, with the LoRAs the load attaches."""
    from core.inference.gpu_arbiter import DIFFUSION
    from core.inference.media_locality import (
        cached_build,
        missing_download_bytes,
        snapshot_load_repo,
    )

    build = request_image_build.get()
    if pick.gguf_filename:
        return 0, {"engine": build} if build in ("diffusers", "sd_cpp") else {}
    if os.path.isdir(pick.model_path) and snapshot_load_repo(DIFFUSION, pick) is None:
        return 0, dict(_FULL_BUILD) if build == "full" else {}
    adapters = {"loras": loras} if loras else {}
    if build == "full" and not missing_download_bytes(DIFFUSION, pick, **_FULL_BUILD, **adapters):
        return 0, dict(_FULL_BUILD)
    return cached_build(DIFFUSION, pick, **adapters)


def lora_needs_download(
    model: str,
    missing: Optional[int],
    part: str = "transformer",
) -> str:
    size = f" ({missing / 1e9:.1f} GB)" if missing and missing > 0 else ""
    return (
        f"with this LoRA, '{model}' needs its full-size {part} here, which is not downloaded{size}. "
        "Load the model with the LoRA once on the Images page, which downloads it, or omit loras."
    )


def _downloaded_build(pick, loras: Optional[list[dict]] = None) -> dict:
    """Load settings of a build that is on disk; a load by repo id would otherwise download the rest unasked."""
    from core.inference.media_switch_errors import UNSIZED_MISSING

    missing, overrides = build_on_disk(pick, loras)
    # None is no answer, as offline: that load cannot download either.
    if missing:
        if loras and not build_on_disk(pick)[0]:
            raise SwapUnavailable(f"Error: {lora_needs_download(pick.model_id, missing)}")
        size = "" if missing == UNSIZED_MISSING else f" About {missing / 1e9:.1f} GB is missing."
        raise SwapUnavailable(
            f"Error: '{pick.model_id}' is not fully downloaded.{size} Load it once on the Images page."
        )
    return overrides


class StudioImage:
    def __init__(
        self,
        subject: str,
        render: Callable[[Callable[[], bool]], Awaitable[str]],
        loras: Optional[list[dict]] = None,
    ):
        self.subject = subject
        self.loras = loras
        self._render = render
        self.load_timeout_s = 600.0
        # Only this swap's admitted load is ever unloaded.
        self._admitted: Optional[tuple[str, Any]] = None
        self._prepared: Optional[tuple[str, Any, dict]] = None

    async def prepare(self, name: str) -> None:
        from core.inference.media_locality import is_edit_only

        pick = await asyncio.to_thread(resolve_swap_pick, name)
        if pick is None:
            raise SwapUnavailable(f"Error: no downloaded image model matches '{name}'.")
        if await asyncio.to_thread(is_edit_only, pick):
            raise SwapUnavailable(f"Error: '{pick.model_id}' only edits images.")
        self._prepared = (name, pick, await asyncio.to_thread(_downloaded_build, pick, self.loras))

    async def load(self, name: str, should_abort) -> None:
        from core.inference.gpu_arbiter import DIFFUSION
        from core.inference.media_auto_switch import _start_load
        from core.inference.media_model_index import resident_is_pick
        from core.inference.media_switch_backends import backend_for

        if self._prepared is None or self._prepared[0] != name:
            await self.prepare(name)
        _, pick, build = self._prepared
        await _start_load(
            DIFFUSION, pick, self.subject, **build, **({"loras": self.loras} if self.loras else {})
        )
        self._admitted = (name, pick)
        backend = backend_for(DIFFUSION)
        deadline = time.monotonic() + self.load_timeout_s
        while True:
            if should_abort():
                raise SwapStopped()
            progress = await asyncio.to_thread(backend.load_progress) or {}
            phase = progress.get("phase")
            if phase == "error":
                raise RuntimeError(progress.get("error") or "the image model failed to load")
            if phase in (None, "ready"):
                status = await asyncio.to_thread(backend.status)
                if resident_is_pick(status, name, pick):
                    if not request_image_model.get():
                        remember_image_model(name)
                    return
                raise RuntimeError(f"'{pick.model_id}' was replaced by another load")
            if time.monotonic() >= deadline:
                raise RuntimeError("the image model took too long to load")
            await asyncio.sleep(0.25)

    def set_render(self, render: Callable[[Callable[[], bool]], Awaitable[str]]) -> None:
        self._render = render

    async def generate(self, should_abort) -> str:
        return await self._render(should_abort)

    async def unload(self) -> None:
        from core.inference import flux3_prompt_upsampler as pup
        from core.inference.diffusion_engine_router import get_active_diffusion_engine
        from core.inference.gpu_arbiter import DIFFUSION, release_if

        from core.inference.media_model_index import resident_is_pick
        from core.inference.media_switch_backends import backend_for

        if self._admitted is None:
            return
        name, pick = self._admitted
        engine = get_active_diffusion_engine()
        status = await asyncio.to_thread(backend_for(DIFFUSION).status) or {}
        if status.get("loaded") and not resident_is_pick(status, name, pick):
            logger.info(
                "chat image swap: '%s' is resident, not this swap's load; left loaded",
                status.get("repo_id"),
            )
            return
        ours = {
            pick.model_id.strip().lower(),
            pick.model_path.strip().lower(),
            name.strip().lower(),
        }
        loading = {str(r).strip().lower() for r in (engine.loading_repo_ids() or ()) if r}
        if loading and not (loading & ours):
            logger.info("chat image swap: another load is in flight; left alone")
            return
        await asyncio.to_thread(engine.unload)
        await asyncio.to_thread(pup.stop_for_handover)
        await asyncio.to_thread(
            release_if, DIFFUSION, lambda: not engine.loading_repo_ids() and not engine.is_loaded
        )


def chat_can_swap(*, explicit_image: bool = False) -> bool:
    """Runs on the event loop: no model index scan here."""
    if not swap_enabled(explicit_image = explicit_image):
        return False
    try:
        from core.inference import model_slots
        from routes.inference import get_llama_cpp_backend

        if model_slots.slots:
            return False
        llama = get_llama_cpp_backend()
        if llama.is_loaded:
            return not (
                getattr(llama, "_native_grant_backed", False)
                or getattr(llama, "holds_no_vram", False)
            )
        return _transformers_snapshot_for_account() is not None
    except Exception:  # noqa: BLE001
        return False


@contextlib.asynccontextmanager
async def _hold_swap_requests():
    from core.inference.gpu_arbiter import DIFFUSION, VIDEO
    from core.inference.gpu_residency import image_swap_owns_chat_load_gate
    from core.inference.llama_keepwarm import inference_lifecycle_gate, model_load_gate
    from core.inference.media_keepwarm import admission_gate

    async with (
        model_load_gate(),
        inference_lifecycle_gate(),
        admission_gate(DIFFUSION),
        admission_gate(VIDEO),
    ):
        # This swap reserves the gate for restoration without starting a chat load.
        token = image_swap_owns_chat_load_gate.set(True)
        try:
            yield
        finally:
            image_swap_owns_chat_load_gate.reset(token)


def _media_busy() -> bool:
    """A load or render on the image or the video backend (video jobs never enter ``active_generations``)."""
    from core.inference.gpu_arbiter import DIFFUSION, VIDEO
    from core.inference.media_keepwarm import other_request_count
    from core.inference.media_switch_backends import backend_busy, backend_for, other_backend_busy

    if any(other_request_count(owner, count_pending = False) for owner in (DIFFUSION, VIDEO)):
        return True
    try:
        if backend_busy(backend_for(DIFFUSION)):
            return True
    except Exception:  # noqa: BLE001 -- an unavailable backend has nothing running
        pass
    return other_backend_busy(DIFFUSION)


def run_in_tool(
    *,
    loop: asyncio.AbstractEventLoop,
    account,
    render: Callable[[Callable[[], bool]], Awaitable[str]],
    cancel_event,
    render_limit_s: float,
    stop_render: Callable[[], None],
    swap_budget_s: float = SWAP_BUDGET_S,
    loras: Optional[list[dict]] = None,
) -> str:
    """``render_limit_s`` counts from the render's start; the loads get ``swap_budget_s`` on top."""
    from state import active_generations
    from utils.account_context import arun_as

    name = default_image_model()
    if name is None:
        return ERR_NO_DEFAULT
    picture = None
    if (batch := picture_batch.get()) is not None:
        picture = Picture(
            render,
            stop_render,
            loras,
            cancelled = lambda: cancel_event is not None and cancel_event.is_set(),
        )
        if batch.take(name, picture):
            return batch.wait(picture, cancel_event, render_limit_s, swap_budget_s)
    if active_generations.count() > 1:
        return ERR_BUSY
    subject = getattr(account, "username", None) or "unsloth"
    from core.inference.load_policy import LoadPolicy

    try:
        load_policy = LoadPolicy(getattr(account, "load_policy", LoadPolicy.NEVER))
    except ValueError:
        load_policy = LoadPolicy.NEVER
    # Needs any-load rights: a torch "cpu" device does not prove the load stays off the GPU (MLX, sd.cpp).
    if load_policy is not LoadPolicy.ANY:
        return ERR_LOAD_POLICY
    # Keyless API access (no key row) may be barred from loading models; it never swaps.
    if getattr(account, "via_api_key", False) and getattr(account, "key_id", None) is None:
        return ERR_LOAD_POLICY
    from core.inference.media_switch_backends import load_takes_the_gpu

    on_gpu = load_takes_the_gpu()
    from core.inference.gpu_residency import current_policy

    policy = current_policy()
    trip = RoundTrip(
        chat = StudioChat(subject),
        media = StudioImage(subject, render, **({"loras": loras} if loras else {})),
        image_model = name,
        on_cancel = stop_render,
        hold_requests = _hold_swap_requests,
        still_alone = lambda: active_generations.count() <= 1,
        media_busy = _media_busy,
        beside_first = policy in ("fit", "always") or not on_gpu,
        picture = picture,
    )

    if cancel_event is not None and cancel_event.is_set():
        return ERR_STOPPED

    async def _go():
        try:
            return await trip.run()
        except SwapUnavailable as exc:
            return str(exc)
        except ChatNotRestored as exc:
            return f"Error: {exc}"

    future = asyncio.run_coroutine_threadsafe(arun_as(account, _go()), loop)
    if batch is not None:
        batch.started(trip, future)
    return _wait_in_tool(trip, future, picture, cancel_event, render_limit_s, swap_budget_s)


def _wait_in_tool(
    trip: RoundTrip,
    future: concurrent.futures.Future,
    picture: Optional[Picture],
    cancel_event,
    render_limit_s: float,
    swap_budget_s: float,
) -> str:
    waits = [future] if picture is None else [future, picture.result]
    started = time.monotonic()
    timed_out = False

    def _late() -> bool:
        now = time.monotonic()
        if trip.render_started is not None and now - trip.render_started >= render_limit_s:
            return True
        return now - started >= render_limit_s + swap_budget_s

    while not any(done.done() for done in waits):
        if not trip.cancel.is_set():
            if cancel_event is not None and cancel_event.is_set():
                trip.stop()
            elif _late():
                timed_out = True
                # Never cancel the future: the restore must run to the end.
                trip.stop()
        concurrent.futures.wait(waits, timeout = 0.25, return_when = concurrent.futures.FIRST_COMPLETED)
    if picture is not None and picture.result.done():
        return picture.result.result()
    result = future.result()
    if timed_out and result == ERR_STOPPED:
        result = "Error: image generation took too long and was stopped."
    logger.info("chat image swap: timings %s", trip.timings)
    return result
