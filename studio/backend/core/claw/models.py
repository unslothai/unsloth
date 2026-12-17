# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The model claw turns use: what Studio serves now, waiting for it, and bringing it back after
Studio unloads it."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING, Any, Optional

from loggers import get_logger

from core.claw.engine import TurnFailed

if TYPE_CHECKING:
    from core.claw.service import ClawService

logger = get_logger(__name__)

MODEL_WAIT_S = 30 * 60


class ModelKeeper:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw
        self.notice_sent = False
        # What the window's model notice says now: "none" or "loading".
        self.notice_state: Optional[str] = None
        self.loading_task: Optional[asyncio.Task] = None
        # A start-time load of the configured model failed and the window was told so.
        self.start_failure_shown = False
        # (identity, launch) of the last llama.cpp model the claw answered with, as Studio
        # launched it.
        self.launch: Optional[tuple] = None

    def internal_request(self, path: str) -> Any:
        """A request object for calling Studio's own route functions in-process, shaped like a
        signed-in UI request. Nothing leaves the process, so no credential travels anywhere."""
        from starlette.requests import Request

        from utils.current_date_prompt_settings import CURRENT_DATE_TIMEZONE_HEADER
        from utils.keyless_api_access import KEYLESS_ADMISSION_STATE_KEY

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii", "ignore"),
            "query_string": b"",
            "headers": [
                (
                    CURRENT_DATE_TIMEZONE_HEADER.lower().encode("latin-1"),
                    self.claw.timezone.encode("latin-1", "ignore"),
                )
            ],
            "client": ("127.0.0.1", 0),
            "server": ("127.0.0.1", 0),
            "app": self.claw.app,
            "state": {"api_monitor_via_api_key": False, KEYLESS_ADMISSION_STATE_KEY: False},
        }

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        return Request(scope, receive)

    async def model_state(self) -> dict:
        """The model turns name, as the Studio slot serving it reports: ready, loading, model,
        context, vision."""
        from routes.inference import inference_status

        configured = self.claw.config.get("model")
        if configured and is_connection(configured):
            return {
                "ready": True,
                "loading": False,
                "model": configured,
                "context": None,
                "vision": False,
            }
        try:
            # Its own task: the slot routing this sets stays out of the caller's context.
            status = await asyncio.create_task(
                inference_status(
                    current_subject = self.claw.owner_subject,
                    via_api_key = False,
                    model = self.turn_model(),
                )
            )
            data = status.model_dump() if hasattr(status, "model_dump") else dict(status)
        except Exception as exc:
            return {
                "ready": False,
                "loading": False,
                "model": None,
                "context": None,
                "vision": False,
                "error": str(exc),
            }
        loading = bool(data.get("loading")) or bool(data.get("load_in_flight"))
        active = data.get("active_model")
        return {
            "ready": bool(active) and not loading,
            "loading": loading,
            "model": active,
            "variant": data.get("gguf_variant"),
            "context": data.get("context_length"),
            "vision": bool(data.get("is_vision")),
        }

    def turn_model(self, job_model: Optional[str] = None) -> Optional[str]:
        """A connection, or the configured local model while Studio holds it (primary or alongside,
        as scheduled tasks route); None leaves the answer to what is loaded."""
        if is_connection(job_model):
            return job_model
        configured = self.claw.config.get("model")
        if not configured or is_connection(configured):
            return configured or None
        from core.scheduled_tasks.scheduler import _model_is_loaded

        try:
            return configured if _model_is_loaded(configured) else None
        except Exception:
            return None

    async def ensure_model(
        self,
        cancel: threading.Event,
        *,
        notify: bool = True,
        wait_s: float = MODEL_WAIT_S,
        origins: tuple[str, ...] = (),
    ) -> dict:
        """Wait until a model can answer, bringing back the configured one, or the one Studio
        unloaded for being idle, if nothing is loaded; tells the owner (at `origins`) once per
        outage unless `notify` is off. Raises TurnFailed."""
        from core.inference.llama_keepwarm import get_last_unloaded_model

        claw = self.claw
        deadline = time.monotonic() + wait_s
        while True:
            state = await self.model_state()
            if state["ready"]:
                if self.notice_sent or self.start_failure_shown:
                    self.notice_sent = False
                    self.notice_state = None
                    self.start_failure_shown = False
                    await claw.studio.clear("model")
                    claw.emit("model", model_state = "ready")
                self.keep_launch()
                return state
            if cancel.is_set() or not claw.running:
                raise TurnFailed("cancelled")
            configured = claw.config.get("model")
            wanted = configured or get_last_unloaded_model()
            if (
                not state["loading"]
                and wanted
                and (self.loading_task is None or self.loading_task.done())
            ):
                self.loading_task = asyncio.create_task(self.reload_model(configured))
            waiting = "loading" if state["loading"] or wanted else "none"
            model = configured or state.get("model") or "the model"
            if notify and not self.notice_sent:
                self.notice_sent = True
                self.notice_state = waiting
                if waiting == "loading":
                    text = f"[claw] {model} is loading. I will reply when it is ready."
                else:
                    text = (
                        "[claw] No model is loaded in Unsloth Studio. Load one, or send /model ID."
                    )
                await claw.delivery.notify(
                    text,
                    origins = origins,
                    kind = "model",
                    window_text = _window_model_notice(waiting, model, wait_s),
                )
                claw.emit("notice", "Waiting for the model.", model_state = waiting)
            elif notify and self.notice_state != waiting:
                # The window's notice follows the model (Telegram was told once, as before): a
                # model loaded in Studio meanwhile is no longer "no model".
                self.notice_state = waiting
                await claw.studio.clear("model")
                await claw.studio.notice(
                    _window_model_notice(waiting, model, wait_s), kind = "model"
                )
                claw.emit("notice", "Waiting for the model.", model_state = waiting)
            if time.monotonic() > deadline:
                raise TurnFailed(
                    "no_model", f"No model became available within {int(wait_s // 60)} minutes."
                )
            await asyncio.sleep(5)

    async def preload(self) -> None:
        """At start: begin loading the configured model when nothing is served, so it is ready
        before the first message instead of loading then. A model Studio already serves (one the
        owner loaded, or this one) or is loading is left alone, as turns leave it alone: the
        configured model is brought in only when nothing answers. Runs in the background."""
        configured = self.claw.config.get("model")
        if not configured or is_connection(configured):
            return
        if self.loading_task is not None and not self.loading_task.done():
            return
        state = await self.model_state()
        if state["ready"] or state["loading"] or not self.claw.running:
            return
        self.loading_task = asyncio.create_task(self._preload(configured), name = "claw-preload")

    async def _preload(self, configured: str) -> None:
        claw = self.claw
        claw.emit("model", model_state = "loading")
        try:
            ok, detail = await self.reload_model(configured)
        except Exception as exc:  # the claw runs on; a message tries again
            ok, detail = False, str(exc)[:400]
        if not claw.running:
            return
        if ok:
            claw.emit("model", model_state = "ready")
            return
        # Said once, in the window: the owner may not be at Telegram, and the next message (which
        # loads it again) tells Telegram through the usual notice if it is still missing.
        logger.warning("claw: %s did not load at start: %s", configured, detail)
        from core.claw import workspace

        name = workspace.identity_name() or "Claw"
        reason = (detail or "no reason given").strip().rstrip(".")
        self.start_failure_shown = True
        await claw.studio.notice(
            f"Couldn't load {model_label(configured)}: {reason}. {name} tries again when a "
            "message arrives, or choose another model in Settings › Model.",
            kind = "model",
        )
        claw.emit("model", model_state = "none")
        claw.emit("error", f"The model {configured} did not load at start: {detail}")

    def preloading(self) -> bool:
        return self.loading_task is not None and not self.loading_task.done()

    def pending_model(self) -> Optional[str]:
        """The model the claw brings in when none is served: the configured one, else the one
        Studio unloaded for being idle."""
        configured = self.claw.config.get("model")
        if configured:
            return configured
        from core.inference.llama_keepwarm import get_last_unloaded_model

        try:
            unloaded = get_last_unloaded_model()
        except Exception:
            return None
        return str(unloaded[0]) if unloaded else None

    def state_label(self, state: dict) -> str:
        """The window's word for the model: "ready", "loading" (Studio loads one, or the claw is
        bringing its model in), "idle" (none served, but the claw loads one by itself when a
        message arrives: the configured model, or the one Studio unloaded for being idle), or
        "none" (nothing served and nothing to load: the owner has to choose)."""
        if state.get("ready"):
            return "ready"
        if state.get("loading") or self.preloading():
            return "loading"
        return "idle" if self.pending_model() else "none"

    def keep_launch(self) -> None:
        from core.inference.llama_keepwarm import launch_to_replay, loaded_identity
        try:
            identity, launch = loaded_identity(), launch_to_replay()
        except Exception:
            logger.debug("claw: could not read the model's launch", exc_info = True)
            return
        if identity and launch:
            self.launch = (identity, launch)

    async def reload_model(self, model: Optional[str]) -> tuple[bool, str]:
        """Bring a model back as Studio launched it, with its context, KV cache and other load
        settings: from Studio's own record after an idle unload, else from the launch the claw
        last answered with. The configured model, when never seen loaded, is loaded by name;
        with none configured, only Studio's record applies."""
        from core.inference.llama_keepwarm import (
            end_in_process_request,
            get_last_unloaded_model,
            stash_for_reload,
        )
        from core.inference.model_identity import split_variant
        from routes.inference import (
            _RELOAD_ONLY_MODEL,
            _maybe_auto_switch_model,
            _same_launch_target,
            allow_model_switch_for_request,
        )

        repo, variant = split_variant(model)

        def configured(identity) -> bool:
            return bool(identity) and (
                not model or _same_launch_target(identity[0], identity[1], repo, variant or None)
            )

        stashed = get_last_unloaded_model()
        if not configured(stashed):
            if not model:
                return False, ""
            if not self.launch or not configured(self.launch[0]):
                return await self.load_model(model)
            # As scheduled tasks put back a model they swapped out.
            stash_for_reload(*self.launch)
        self.claw.emit("status", f"Loading {model or 'the model'} as it was launched.")
        request = self.internal_request("/v1/chat/completions")
        allow_model_switch_for_request(request.scope)
        restored = False
        try:
            await _maybe_auto_switch_model(_RELOAD_ONLY_MODEL, request, self.claw.owner_subject)
            restored = True
        except Exception as exc:
            return False, str(getattr(exc, "detail", None) or exc)[:400]
        finally:
            # No middleware ends this in-process request; its admission would block previews.
            end_in_process_request(request.scope, answered = restored)
        return True, ""

    async def load_model(self, model: str) -> tuple[bool, str]:
        from fastapi import HTTPException

        from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError
        from core.inference.model_identity import split_variant
        from hub.services.models.account_access import gpu_busy_error
        from models.inference import LoadRequest
        from routes.inference import load_model_gated

        repo, variant = split_variant(model)
        body: dict = {"model_path": repo}
        if variant:
            body["gguf_variant"] = variant
        self.claw.emit("status", f"Loading {model}.")
        # What POST /load runs, without its padding for proxies: a slow load answers through a
        # streaming body there, so only this await returns when the model is resident or failed.
        # Studio picks the context as it does for any load.
        try:
            await load_model_gated(
                LoadRequest.model_validate(body),
                self.internal_request("/api/inference/load"),
                self.claw.owner_subject,
                user_initiated = True,
            )
        except GpuBusyForAnotherAccountError:
            return False, _detail_text(gpu_busy_error().detail)
        except HTTPException as exc:
            return False, _detail_text(exc.detail)
        except Exception as exc:
            return False, str(exc)[:400]
        return True, ""

    async def switch(self, arg: str, reply) -> None:
        """/model [ID]: show the model, or load another and keep it as the claw's model. `reply`
        sends a line to whoever asked."""
        state = await self.model_state()
        if not arg:
            await reply(
                f"Model: {state.get('model') or 'none loaded'}"
                + (" (loading)" if state.get("loading") else "")
            )
            return
        if is_connection(arg):
            await reply("Connection models are chosen in the Claw window's settings.")
            return
        previous = state.get("model")
        await reply(f"Loading {arg}. This can take a few minutes.")
        ok, detail = await self.load_model(arg)
        if ok:
            self.claw.config["model"] = arg
            await asyncio.to_thread(self.claw.persist_config)
            await reply(f"Loaded {arg}.")
            self.claw.emit("status", f"Model switched to {arg}.")
        else:
            await reply(f"Could not load {arg}: {detail}\nStill using {previous or 'no model'}.")
            self.claw.emit("error", f"Model switch to {arg} failed: {detail}")


def _window_model_notice(waiting: str, model: str, wait_s: float) -> str:
    """The window's model notice: the remedies the window has (Studio, Settings), not a command."""
    from core.claw import workspace

    name = workspace.identity_name() or "Claw"
    if waiting == "loading":
        return f"{model_label(model)} is loading. {name} replies when it's ready."
    return (
        f"No model is loaded, so {name} can't reply yet. Load one in Studio, or choose one in "
        f"Settings › Model. Your message waits up to {int(wait_s // 60)} minutes."
    )


def model_label(model: str) -> str:
    """A repo id's last part without the GGUF suffix, as the window's status strip shows it."""
    name = (model.rstrip("/").split("/")[-1] or model).split(":")[0]
    return name[:-5] if name.lower().endswith("-gguf") else name


def is_connection(model: Optional[str]) -> bool:
    if not model:
        return False
    try:
        from routes.inference import _connection_model_ref
        return _connection_model_ref(model) is not None
    except Exception:
        return False


def _detail_text(detail: Any) -> str:
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("detail") or detail
    return str(detail)[:400]
