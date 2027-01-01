# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

from loggers import get_logger

from core.claw.engine import TurnFailed

if TYPE_CHECKING:
    from core.claw.service import ClawService

logger = get_logger(__name__)

MODEL_WAIT_S = 30 * 60
WAITING = "model_waiting"
MAX_LOAD_FAILURES = 2
_WORTH_WAITING = re.compile(
    r"busy|training|in use|another account|active generation|in progress|already loading",
    re.IGNORECASE,
)
PICK_POLL_S = 1.0


class ModelKeeper:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw
        self.notice_sent = False
        self.notice_state: Optional[str] = None
        self.loading_task: Optional[asyncio.Task] = None
        self.start_failure_shown = False
        self.launch: Optional[tuple] = None
        self.picked: Optional[str] = None
        # For the /model that made the last choice: True, why it failed, or None after another choice.
        self.pick_answer: Optional[asyncio.Future] = None
        # Choices count in the order they were asked for: a /model may take a while to find its model.
        self.turns = 0
        self.picked_turn = 0
        self.pick_wanted = False
        self.pick_blocked = False
        self.pick_task: Optional[asyncio.Task] = None
        self.pick_load: Optional[tuple[str, threading.Event]] = None
        self.fallback: Optional[str] = None
        self.load_failures = 0

    def internal_request(self, path: str) -> Any:
        from core.scheduled_tasks.scheduler import in_process_request
        return in_process_request(self.claw.app, path, self.claw.timezone)

    async def model_state(self, model: Optional[str] = None) -> dict:
        from routes.inference import inference_status

        configured = model or self.claw.config.get("model")
        if configured and is_connection(configured):
            problem = await asyncio.to_thread(connection_problem, configured)
            return {
                "ready": not problem,
                "problem": problem,
                "loading": False,
                "model": configured,
                "context": None,
                "vision": await asyncio.to_thread(connection_vision, configured),
            }
        try:
            status = await asyncio.create_task(
                inference_status(
                    current_subject = self.claw.owner_subject,
                    via_api_key = False,
                    model = model or self.turn_model(),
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

    def turn_model(self) -> Optional[str]:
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
        wait_s: Optional[float] = None,
        origins: tuple[str, ...] = (),
    ) -> dict:
        from core.inference.llama_keepwarm import get_last_unloaded_model

        claw = self.claw
        wait_s = MODEL_WAIT_S if wait_s is None else wait_s
        deadline = time.monotonic() + wait_s
        told_blocked = False
        while True:
            if self.picked and not (self.pick_blocked and time.monotonic() > deadline):
                if cancel.is_set() or not claw.running:
                    raise TurnFailed("cancelled")
                if self.pick_blocked and notify and not told_blocked:
                    told_blocked = True
                    await claw.delivery.notify(
                        f"[Agent] {_blocked_notice(self.picked)} I will reply then, or with the "
                        f"current model after {int(wait_s // 60)} minutes.",
                        origins = origins,
                        kind = "model",
                        window_text = "",
                    )
                self.pick_wanted = True
                self._load_pick()
                await asyncio.sleep(0.5)
                continue
            state = await self.model_state()
            if state["ready"]:
                if self.notice_sent or self.start_failure_shown:
                    self.notice_sent = False
                    self.notice_state = None
                    self.start_failure_shown = False
                    await claw.studio.clear("model")
                    claw.emit("model", model_state = "ready")
                self.keep_launch()
                self.load_failures = 0
                return state
            if cancel.is_set() or not claw.running:
                raise TurnFailed("cancelled")
            if state.get("problem"):
                raise TurnFailed("connection_unavailable", state["problem"])
            configured = claw.config.get("model")
            await self._check_load(configured, notify)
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
                    text = f"[Agent] {model} is loading. I will reply when it is ready."
                else:
                    text = "[Agent] No model is loaded in Unsloth. Load one, or send /model ID."
                await claw.delivery.notify(
                    text,
                    origins = origins,
                    kind = "model",
                    window_text = _window_model_notice(waiting, model, wait_s),
                )
                claw.emit("notice", "Waiting for the model.", model_state = waiting)
            elif notify and self.notice_state != waiting:
                self.notice_state = waiting
                await claw.studio.clear("model")
                await claw.studio.notice(_window_model_notice(waiting, model, wait_s), kind = "model")
                claw.emit("notice", "Waiting for the model.", model_state = waiting)
            if time.monotonic() > deadline:
                failure = TurnFailed(
                    "no_model",
                    f"No model became available within {int(wait_s // 60)} minutes. Load one in Unsloth",
                )
                # The chat lane tells the owner now: another try would wait as long again.
                failure.waited = True
                raise failure
            check_at = time.monotonic() + 5
            while time.monotonic() < check_at and not cancel.is_set():
                await asyncio.sleep(0.25)

    async def _check_load(self, configured: Optional[str], notify: bool) -> None:
        task = self.loading_task
        if not configured or task is None or not task.done() or task.cancelled():
            return
        self.loading_task = None
        if task.exception() is not None:
            ok, detail = False, str(task.exception())
        else:
            ok, detail = task.result()
        if ok or not detail:
            return
        reason = _reason(detail)
        if _WORTH_WAITING.search(detail):
            if notify and self.notice_state != "waiting":
                self.notice_state = "waiting"
                await self.claw.studio.notice(
                    f"{model_label(configured)} can't load yet: {reason}. Your message waits for it.",
                    kind = "model",
                )
            return
        self.load_failures += 1
        if self.load_failures >= MAX_LOAD_FAILURES:
            self.load_failures = 0
            raise TurnFailed(
                "model_failed",
                f"{model_label(configured)} could not load: {reason}. Choose another model",
            )

    async def pick(
        self,
        previous: Optional[str] = None,
        answer: Optional[asyncio.Future] = None,
        turn: Optional[int] = None,
    ) -> None:
        """Serve the model just saved as the choice. Every choice comes here: the last one counts."""
        self.load_failures = 0
        self.picked_turn = turn or self.next_turn()
        if self.picked is None:
            self.fallback = previous
        self._answer(None)
        self.pick_answer = answer
        await self._serve_choice()

    def next_turn(self) -> int:
        self.turns += 1
        return self.turns

    def _answer(self, outcome: Any) -> bool:
        answer, self.pick_answer = self.pick_answer, None
        if answer is None or answer.done():
            return False
        answer.set_result(outcome)
        return True

    async def _serve_choice(self) -> None:
        configured = self.claw.config.get("model")
        if not configured or is_connection(configured):
            self.picked = None
            self._answer(True)
            return
        served = await asyncio.to_thread(self.turn_model) is not None
        if self.claw.config.get("model") != configured:
            return
        # In one step with the new pick, or the loop would start the cancelled load again.
        if self.pick_load and self.pick_load[0] != configured:
            self.pick_load[1].set()
        self.picked = None if served else configured
        if served:
            self._answer(True)
            return
        self.claw.emit("model", model_state = "loading")
        self._load_pick()

    def _load_pick(self) -> None:
        if self.pick_task is None or self.pick_task.done():
            self.pick_task = asyncio.create_task(self._loading_pick(), name = "claw-pick")

    async def _loading_pick(self) -> None:
        claw = self.claw
        while self.picked and claw.running and claw.lane.turn_active and not self.pick_wanted:
            await asyncio.sleep(0.5)
        kept: Optional[tuple] = None
        while claw.running and (model := self.picked):
            cancel = threading.Event()
            self.pick_load = (model, cancel)
            replaced = await asyncio.to_thread(_resident)
            kept = await asyncio.to_thread(_loaded_now) or kept
            try:
                ok, detail = await self.load_model(model, cancel)
            except Exception as exc:
                ok, detail = False, str(exc)[:400]
            finally:
                self.pick_load = None
            if self.picked != model or cancel.is_set():
                if not self.picked:
                    await self._serve_choice()
                if not self.picked:
                    claw.emit("model", model_state = "ready")
                continue
            if ok is None:
                await self._wait_for_generations(model)
                continue
            if not ok:
                await self._load_back(kept)
                await self._pick_failed(model, detail)
            else:
                kept = None
                await claw.studio.clear("model")
                await self._tell_replaced(model, replaced)
            if self.picked == model:
                self.picked = None
                # A later choice may still be checking what is loaded: this load is not its answer.
                if ok and claw.config.get("model") == model:
                    self._answer(True)
            claw.emit("model", model_state = "ready" if ok else "none")
        if claw.running:
            # The choice moved on to a connection while a load went on, and that load did not end well.
            await self._load_back(kept)
        self.pick_wanted = False

    async def _load_back(self, kept: Optional[tuple]) -> None:
        """A load that did not end well can have unloaded the model it was to replace, which Chat uses too."""
        if kept is None:
            return
        state = await self.model_state(kept[0])
        if state.get("loading") or await asyncio.to_thread(_loaded_now):
            return
        from core.inference.llama_keepwarm import stash_for_reload

        name, identity, launch = kept
        if identity:
            stash_for_reload(identity, launch)
            ok, detail = await self.reload_model(None)
        else:
            ok, detail = await self.load_model(name)
        if not ok:
            logger.warning("claw: could not load %s back: %s", name, detail)

    async def _tell_replaced(self, model: str, replaced: Optional[str]) -> None:
        if not replaced or same_model(replaced, model) or same_model(replaced, self.fallback):
            return
        from core.scheduled_tasks.scheduler import _model_is_loaded

        if await asyncio.to_thread(_model_is_loaded, replaced):
            return
        await self.claw.studio.notice(
            f"{model_label(model)} is loaded. It replaced {model_label(replaced)}, which Chat was using.",
            kind = "model",
        )

    async def _wait_for_generations(self, model: str) -> None:
        claw = self.claw
        self.pick_blocked = True
        try:
            await claw.studio.notice(
                f"{_blocked_notice(model)} New messages wait for it up to "
                f"{MODEL_WAIT_S // 60} minutes. To keep the current model, choose it again.",
                kind = "model",
            )
            while True:
                await asyncio.sleep(PICK_POLL_S)
                if self.picked != model or not claw.running or not _generations_running():
                    break
        finally:
            self.pick_blocked = False
        await claw.studio.clear("model")

    async def _pick_failed(self, model: str, detail: str) -> None:
        claw = self.claw
        logger.warning("claw: %s did not load: %s", model, detail)
        state = await self.model_state()
        async with claw.config_lock:
            if claw.config.get("model") != model:
                return
            if re.search(r"RepositoryNotFound|Repository Not Found", detail or ""):
                text = f"{model_label(model)} isn't on Hugging Face, or it is private."
            else:
                text = f"Couldn't load {model_label(model)}: {_reason(detail)}."
            back = self.fallback
            if not (back and is_connection(back)) and state.get("model"):
                variant = state.get("variant")
                back = state["model"] + (f":{variant}" if variant else "")
            claw.config["model"] = back
            if back and back != model:
                text += f" Still using {model_label(back)}."
            answered = self._answer(text)
            await asyncio.to_thread(claw.save_model)
        claw.emit("settings")
        if not answered:
            await claw.studio.notice(text, kind = "model")

    async def preload(self) -> None:
        self.picked = None
        configured = self.claw.config.get("model")
        if not configured or is_connection(configured):
            return
        if self.loading_task is not None and not self.loading_task.done():
            return
        state = await self.model_state()
        if state["ready"] or state["loading"] or not self.claw.running:
            return
        self.loading_task = asyncio.create_task(self._preload(configured), name = "claw-preload")

    async def _preload(self, configured: str) -> tuple[bool, str]:
        claw = self.claw
        claw.emit("model", model_state = "loading")
        try:
            ok, detail = await self.reload_model(configured)
        except Exception as exc:
            ok, detail = False, str(exc)[:400]
        if not claw.running:
            return ok, detail
        if ok:
            claw.emit("model", model_state = "ready")
            return ok, detail
        logger.warning("claw: %s did not load at start: %s", configured, detail)
        from core.claw import workspace

        name = workspace.identity_name() or "Slothy"
        reason = _reason(detail)
        self.start_failure_shown = True
        await claw.studio.notice(
            f"Couldn't load {model_label(configured)}: {reason}. {name} tries again when a "
            "message arrives, or choose another model in the message box.",
            kind = "model",
        )
        claw.emit("model", model_state = "none")
        claw.emit("error", f"The model {configured} did not load at start: {detail}")
        return ok, detail

    def preloading(self) -> bool:
        return self.loading_task is not None and not self.loading_task.done()

    def pending_model(self) -> Optional[str]:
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
        if self.picked:
            return "loading"
        if state.get("problem"):
            return "unavailable"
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
            end_in_process_request(request.scope, answered = restored)
        return True, ""

    async def load_model(
        self,
        model: str,
        cancel: Optional[threading.Event] = None,
        attended: bool = True,
        may_replace: Optional[Callable[[], None]] = None,
    ) -> tuple[Optional[bool], str]:
        from fastapi import HTTPException

        from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError
        from core.inference.model_identity import split_variant
        from core.scheduled_tasks.scheduler import _error_text
        from hub.services.models.account_access import gpu_busy_error
        from models.inference import LoadRequest
        from routes.inference import (
            _with_saved_settings,
            load_model_gated,
            require_for_model_switch,
        )

        from core.scheduled_tasks.scheduler import _PATH_WITH_QUANT

        repo, variant = split_variant(model)
        local = None if variant else _PATH_WITH_QUANT.match(model)
        if local:
            repo, variant = local.groups()
        body: dict = {"model_path": repo}
        if variant:
            body["gguf_variant"] = variant
        self.claw.emit("status", f"Loading {model}.")
        request = self.internal_request("/api/inference/load")
        if may_replace is not None:
            require_for_model_switch(request.scope, may_replace)
        try:
            await load_model_gated(
                await _with_saved_settings(LoadRequest.model_validate(body)),
                request,
                self.claw.owner_subject,
                user_initiated = attended,
                impl_kwargs = {"load_cancel_event": cancel} if cancel else None,
            )
        except GpuBusyForAnotherAccountError:
            return None, _error_text(gpu_busy_error().detail)
        except HTTPException as exc:
            error = exc.detail.get("error") if isinstance(exc.detail, dict) else None
            busy = error in ("active_generations", "gpu_busy")
            return None if busy else False, _error_text(exc.detail)
        except Exception as exc:
            return False, str(exc)[:400]
        return True, ""

    async def borrow(
        self,
        job: dict,
        model: str,
        unattended: bool,
        cancel: Optional[threading.Event] = None,
    ) -> Any:
        from core.inference.llama_keepwarm import unattended_activity
        from core.scheduled_tasks.scheduler import (
            RunFailed,
            _plan_swap,
            _require_still_away,
            _restore_after_swap,
        )

        task = {
            "ownerSubject": self.claw.owner_subject,
            "timezone": job["timezone"],
            "id": f"claw:{job['id']}",
        }
        in_use = f"{model_label(model)} loads when nobody is using the current model."
        try:
            swap = await _plan_swap(task, model, unattended, None)
        except RunFailed:
            raise TurnFailed(WAITING, in_use) from None
        refused = []

        def still_away() -> None:
            # Under the load's own gate: the owner can have come back while this load waited for it.
            try:
                _require_still_away(swap, run_counted = False)
            except RunFailed:
                refused.append(True)
                raise

        try:
            with unattended_activity():
                ok, detail = await self.load_model(
                    model,
                    cancel,
                    attended = False,
                    may_replace = still_away if unattended else None,
                )
            if ok:
                return swap
            if refused:
                raise TurnFailed(WAITING, in_use)
            if not self.claw.running:
                raise asyncio.CancelledError
            # A failed load can have unloaded the model it was replacing: put that back, as scheduled tasks do.
            await _restore_after_swap(swap, self.claw.app)
        except asyncio.CancelledError:
            # The agent stops: ClawService.stop gives models back, and Studio's own end loads none.
            if cancel is not None:
                cancel.set()
            self.claw.runner.cut_short.append(swap)
            raise
        if cancel is not None and cancel.is_set():
            raise TurnFailed("cancelled")
        if ok is None:
            raise TurnFailed(WAITING if unattended else "busy", _reason(detail))
        raise TurnFailed(
            "model_failed",
            f"{model_label(model)} could not load: {_reason(detail)}. Choose another model",
        )

    async def give_back(
        self,
        swap: Any,
        loaded: bool = True,
    ) -> bool:
        from core.inference.llama_keepwarm import attended_stamp, idle_for
        from core.scheduled_tasks.scheduler import _model_is_loaded, _restore_after_swap

        if attended_stamp() != swap.attended:
            return True
        if not idle_for(0):
            return False
        if not loaded or await asyncio.to_thread(_model_is_loaded, swap.model):
            await _restore_after_swap(swap, self.claw.app)
        return True

    async def switch(self, arg: str, reply) -> None:
        if not arg:
            state = await self.model_state()
            await reply(
                state.get("problem")
                or f"Model: {model_name(state['model']) if state.get('model') else 'none loaded'}"
                + (" (loading)" if state.get("loading") else "")
            )
            return
        turn = self.next_turn()
        connected = arg if is_connection(arg) else await asyncio.to_thread(find_connection, arg)
        if connected:
            problem = await asyncio.to_thread(connection_problem, connected)
            if problem:
                await reply(problem)
                return
        elif "/" not in arg and not await asyncio.to_thread(find_model, arg):
            close = await asyncio.to_thread(_close_names, arg)
            hint = f" Did you mean {' or '.join(close)}?" if close else " Use its full name."
            await reply(f"No model named '{arg}' is downloaded or connected.{hint}")
            return
        model = connected or arg
        answer = asyncio.get_running_loop().create_future()
        async with self.claw.config_lock:
            overtaken = turn < self.picked_turn
            if not overtaken:
                config = self.claw.config
                previous, config["model"] = config.get("model"), model
                await asyncio.to_thread(self.claw.save_model)
                await self.pick(previous, answer, turn)
        if overtaken:
            await reply(self._overtaken(model))
            return
        self.claw.emit("settings")
        if not answer.done():
            waits = self.claw.lane.turn_active or _generations_running()
            await reply(
                _blocked_notice(model)
                if waits
                else f"Loading {model}. This can take a few minutes."
            )
        outcome = await answer
        if outcome is True:
            await reply(f"Using {model_name(model)} now.")
            self.claw.emit("status", f"Model switched to {model_label(model)}.")
        elif outcome:
            await reply(outcome)
            self.claw.emit("error", f"Model switch to {model} failed: {outcome}")
        elif self.claw.config.get("model") != model:
            await reply(self._overtaken(model))

    def _overtaken(self, model: str) -> str:
        later = self.claw.config.get("model")
        since = f"you picked {model_name(later)}" if later else "you changed it"
        return f"Not switching to {model_name(model)}: {since} since."


def _window_model_notice(waiting: str, model: str, wait_s: float) -> str:
    from core.claw import workspace

    if waiting == "loading":
        return ""
    name = workspace.identity_name() or "Slothy"
    return (
        f"No model is loaded, so {name} can't reply yet. Load one in Unsloth, or choose one in "
        f"the message box. Your message waits up to {int(wait_s // 60)} minutes."
    )


def _blocked_notice(model: str) -> str:
    return f"{model_label(model)} loads when the running chats and jobs finish."


def _generations_running() -> bool:
    from fastapi import HTTPException

    from routes.inference import _raise_or_cancel_active_generations

    try:
        _raise_or_cancel_active_generations(force = False, action = "Loading a model")
    except HTTPException:
        return True
    return False


def _reason(detail: Optional[str]) -> str:
    text = re.sub(
        r"\s*\((?:[^()]*Error[^()]*|[^()]*Request ID[^()]*)(?:\([^()]*\)[^()]*)*\)",
        "",
        detail or "",
    )
    text = re.split(r"(?<=[a-z0-9'\")])\.\s+(?=[A-Z])", " ".join(text.split()), maxsplit = 1)[0]
    return text.strip().rstrip(".")[:300] or "no reason given"


def _loaded_now() -> Optional[tuple]:
    """The local model that is there and what loads it again as it was: (name, identity, launch)."""
    from core.inference.llama_keepwarm import launch_to_replay, loaded_identity
    from routes.inference import _peek_inference_backend

    try:
        if name := _resident():
            return name, loaded_identity(), launch_to_replay()
        # No GGUF: loaded back by its name.
        name = getattr(_peek_inference_backend(), "active_model_name", None)
        return (name, None, None) if name else None
    except Exception:
        logger.debug("claw: could not read what is loaded", exc_info = True)
        return None


def _resident() -> Optional[str]:
    from core.inference.llama_keepwarm import loaded_identity

    try:
        identity = loaded_identity()
    except Exception:
        return None
    if not identity or not identity[0]:
        return None
    return f"{identity[0]}:{identity[1]}" if identity[1] else str(identity[0])


def same_model(one: Optional[str], other: Optional[str]) -> bool:
    from core.inference.model_identity import split_variant
    from routes.inference import _same_launch_target

    if not one or not other or is_connection(one) or is_connection(other):
        return one == other
    (repo, variant), (wanted, quant) = split_variant(one), split_variant(other)
    try:
        return bool(_same_launch_target(repo, variant or None, wanted, quant or None))
    except Exception:
        return one == other


def _connection(model: Optional[str]) -> tuple[Optional[dict], str]:
    from routes.inference import _connection_model_ref
    from storage import providers_db

    provider_id, name = _connection_model_ref(model) or (None, "")
    return (providers_db.get_provider(provider_id) if provider_id else None), name


def connection_problem(model: str) -> Optional[str]:
    config, name = _connection(model)
    if config is None:
        return f"{name or 'This model'} is not available: its connection was removed. Choose another model"
    if not config.get("is_enabled"):
        return (
            f"{name} is not available: the connection {config.get('display_name') or ''} is turned "
            "off. Turn it on in Settings, or choose another model"
        )
    return None


def find_connection(name: str) -> Optional[str]:
    from urllib.parse import quote

    from storage import providers_db

    wanted, unreserved = name.strip().lower(), "!'()*"
    found = [
        f"external::{row['id']}::{quote(model, safe = unreserved)}"
        for row in providers_db.list_providers()
        if row.get("is_enabled")
        for model in row.get("models") or []
        if model.lower() == wanted
    ]
    return found[0] if len(found) == 1 else None


def find_model(name: str) -> Optional[str]:
    from core.inference.local_model_resolver import resolve_local_gguf
    from core.scheduled_tasks.scheduler import _model_is_loaded

    if is_connection(name):
        return None if connection_problem(name) else name
    connected = find_connection(name)
    if connected:
        return connected
    return name if _model_is_loaded(name) or resolve_local_gguf(name) else None


def model_problem(model: Optional[str]) -> Optional[str]:
    import os

    from core.inference import local_model_resolver as local
    from core.scheduled_tasks.scheduler import _PATH_WITH_QUANT, _model_is_loaded

    if not model:
        return None
    if is_connection(model):
        return connection_problem(model)
    path = _PATH_WITH_QUANT.match(model)
    if os.path.isabs(model):
        found = os.path.exists(model) or bool(path and os.path.exists(path.group(1)))
    elif "/" not in model:
        return None
    else:
        found = _model_is_loaded(model) or bool(local.resolve_local_gguf_for_switch(model))
        # Nothing scanned yet proves nothing.
        found = found or local._snapshot()[0] <= 0
    return None if found else f"{model_label(model)} is not on this computer any more"


def _close_names(name: str) -> list[str]:
    from core.inference.local_model_resolver import _snapshot
    from storage import providers_db

    wanted = name.strip().lower()
    connected = [
        model
        for row in providers_db.list_providers()
        if row.get("is_enabled")
        for model in row.get("models") or []
    ]
    names = [*connected, *(key for key in _snapshot()[1] if key.count("/") == 1)]
    return sorted({item for item in names if wanted in item.lower()}, key = len)[:3]


def model_name(model: str) -> str:
    if not is_connection(model):
        return model
    config, name = _connection(model)
    shown = (config or {}).get("display_name")
    return f"{name} ({shown})" if shown else name


def model_label(model: str) -> str:
    if is_connection(model):
        return _connection(model)[1]
    name = (model.rstrip("/").split("/")[-1] or model).split(":")[0]
    return name[:-5] if name.lower().endswith("-gguf") else name


def connection_vision(model: str) -> Optional[bool]:
    from core.inference.openai_codex_client import offered_subscription_model
    from core.inference.providers import get_provider_info
    from routes.inference import (
        _CATALOG_VISION_NAMESPACES,
        _TEXT_ONLY_PROVIDER_TYPES,
        _connection_model_ref,
    )
    from routes.providers import cached_catalog_model_inputs
    from storage import providers_db

    provider_id, name = _connection_model_ref(model) or (None, None)
    config = providers_db.get_provider(provider_id) if provider_id else None
    kind = (config or {}).get("provider_type")
    info = get_provider_info(kind) or {}
    if not info.get("supports_vision") or kind in _TEXT_ONLY_PROVIDER_TYPES:
        return False
    known = ((info.get("model_capabilities") or {}).get(name) or {}).get("vision")
    if known is None and kind == "openai_codex":
        known = (offered_subscription_model(provider_id, name) or {}).get("vision")
    if known is not None:
        return bool(known)
    namespace = "openai" if kind == "openai_codex" else _CATALOG_VISION_NAMESPACES.get(kind, kind)
    inputs = cached_catalog_model_inputs(namespace, name)
    return None if inputs is None else "image" in inputs


def is_connection(model: Optional[str]) -> bool:
    if not model:
        return False
    try:
        from routes.inference import _connection_model_ref
        return _connection_model_ref(model) is not None
    except Exception:
        return False
