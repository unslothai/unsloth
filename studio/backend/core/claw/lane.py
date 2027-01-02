# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import re
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Optional

from loggers import get_logger

from core.claw import carry, engine, fit, memory_view, prompt, store, voice, workspace
from core.claw.channels.base import Outgoing
from core.claw.conversation import USAGE_PREFIX, add_note
from core.claw import history as history_search
from core.claw.engine import TurnFailed, _task_cancelling, answer_parts, chat_sampling
from core.claw.live import RunMirror
from core.claw.models import is_connection

if TYPE_CHECKING:
    from core.claw.service import ClawService
    from core.claw.tools import ClawContext

logger = get_logger(__name__)

RETRY_DELAYS_S = (5, 10, 20, 40, 80, 160, 300)
ACK_AFTER_S = 20.0
UNSEEN_PICTURES = (
    "[The model answering now cannot see pictures, so you do not know what the ones sent here show. "
    "Tell the owner that and suggest a model that can see them, unless reading the file with code "
    "is enough for what they ask.]"
)
_REFUSES_PICTURES = re.compile(r"image|vision|multi-?modal", re.IGNORECASE)


class ChatLane:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw
        self.wake: Optional[asyncio.Event] = None
        self.cancel: Optional[threading.Event] = None
        self.turn_active = False
        self.turn_started = 0.0
        self.origins: list[str] = []
        self.reach: list[str] = []
        self.thread_id: Optional[str] = None
        self.mirror: Optional[RunMirror] = None
        self.stop_requested = False
        self.hearing: Optional[asyncio.Task] = None
        self.acked: set[str] = set()
        self.live_count = 0
        self.live_sent = False
        self.live_queue: Optional[asyncio.Future] = None
        self.context: Optional["ClawContext"] = None
        self.before: list[dict] = []
        self.done: list[dict] = []
        # Files of an earlier attempt at this reply.
        self.queued: list[dict] = []
        self.cut: list[str] = []
        self.told_window: Optional[int] = None

    def reset(self) -> None:
        self.wake = asyncio.Event()

    def elapsed(self) -> float:
        return time.monotonic() - self.turn_started if self.turn_active else 0.0

    def request_stop(self) -> bool:
        if self.hearing is not None:
            self.hearing.cancel()
            return True
        if not self.turn_active:
            return False
        self.stop_requested = True
        if self.cancel is not None:
            self.cancel.set()
        broker = getattr(self.claw, "broker", None)
        if broker is not None:
            broker.expire_turn(self.thread_id)
        return True

    async def loop(self) -> None:
        claw = self.claw
        while claw.running:
            self.wake.clear()
            await claw.conversation.drain_deliveries()
            queued = await asyncio.to_thread(store.queued_inbound, claw.telegram_binding())
            if claw.ending or not queued:
                await self.wake.wait()
            elif spoken := next((item for item in queued if voice.waits(item)), None):
                await self.hear(spoken)
            else:
                await self.chat_turn(queued)

    async def hear(self, item: dict) -> None:
        """Writes a voice message out before the turn that answers it."""
        claw, problem = self.claw, None
        origin = [channel for channel in claw.channels if channel.name == item["channel"]]
        self.hearing = asyncio.create_task(voice.write_out(claw, item))
        try:
            for channel in origin:
                await channel.typing(True)
            await asyncio.wait({self.hearing})
            if self.hearing.cancelled():
                problem = "Stopped."
            elif error := self.hearing.exception():
                problem = "A voice message could not be read. Please send it again."
                if isinstance(error, voice.VoiceUnavailable):
                    problem = str(error)
                else:
                    logger.error("claw: voice message not written out: %r", error)
        finally:
            self.hearing.cancel()
            self.hearing = None
            for channel in origin:
                await channel.typing(False)
        if problem is not None:
            await asyncio.to_thread(store.remove_queued, item["id"])
            await claw.delivery.notify(
                f"[Agent] {problem}", origins = (item["channel"],), durable = True
            )
        claw.emit_queue()

    async def chat_turn(self, queued: list[dict]) -> None:
        claw = self.claw
        sent_in = queued[0].get("threadId")
        batch = []
        for item in queued:
            if item.get("threadId") != sent_in:
                break
            batch.append(item)
        claimed = await asyncio.to_thread(store.claim_inbound, [item["id"] for item in batch])
        batch = [item for item in batch if item["id"] in claimed]
        if not batch:
            return
        ids = [item["id"] for item in batch]
        origins = sorted({item.get("channel") or "telegram" for item in batch})
        self.stop_requested = False
        self.turn_active = True
        self.turn_started = time.monotonic()
        self.origins = origins
        self.acked = set()
        self.live_sent = False
        self.live_queue = None
        self.mirror = None
        self.context = None
        self.before, self.done, self.cut, self.queued = [], [], [], []
        pushed = claw.delivery.targets(None)
        reach = self.reach = [channel.name for channel in pushed]
        for channel in pushed:
            await channel.typing(True)
        await claw.studio.clear("turn")
        claw.emit_queue()
        try:
            thread_id = await asyncio.to_thread(claw.conversation.turn_thread, sent_in)
            self.thread_id = thread_id
            context = self.context = claw.context("chat")
            context.thread_id = thread_id
            self.before, self.cut = await asyncio.to_thread(carry.unfinished, thread_id, ids)
            self.queued = await asyncio.to_thread(carry.queued, thread_id, self.cut)
            context.files += self.queued
            for item in batch:
                if await asyncio.to_thread(claw.conversation.save_user_message, item, thread_id):
                    await self.show_elsewhere(item, context.workspace)
            claw.emit("inbound_saved", thread_id = thread_id, inbound_ids = ids)
            claw.emit(
                "turn_started",
                run_id = None,
                thread_id = thread_id,
                origins = origins,
                kind = "chat",
            )
            result = await self.answer(thread_id, context, batch)
            if self.live_queue is not None:
                await self.live_queue
            for channel in pushed:
                await channel.typing(False)
            files = [_file_view(item) for item in context.files]
            parts, metadata = answer_parts(
                result, {"turnId": str(uuid.uuid4()), "origins": origins, "files": files}
            )
            parts = _without_echoed_time([*self.done, *parts])
            await self.mirror.settle(
                "completed", parts, metadata, result.finish_reason, before = self.before
            )
            await asyncio.to_thread(carry.forget, thread_id, self.cut)
            reply = reply_text(result, self.live_count)
            empty = not reply.strip() and not context.files and not self.live_sent
            if empty:
                reply = "(The model returned an empty reply.)"
                await claw.studio.notice(
                    "The model sent an empty reply. Try again or rephrase.", kind = "turn"
                )
            if (result.finish_reason or "") == "length":
                reply += (
                    "\n\n[Agent] The reply hit the length limit and was cut off. "
                    'Send "continue" for the rest.'
                )
            # From here the answer is durable: a restart sends it instead of answering again.
            entries = claw.delivery.entries(
                Outgoing("reply", reply, tuple(context.files), "reply"), reach
            )
            await asyncio.to_thread(store.record_answer, ids, entries)
            for entry in entries:
                claw.delivery.wake(entry["channel"])
            usage = result.usage or {}
            if usage.get("prompt_tokens"):
                await asyncio.to_thread(
                    store.set_state,
                    USAGE_PREFIX + thread_id,
                    {
                        "tokens": int(usage.get("prompt_tokens") or 0)
                        + int(usage.get("completion_tokens") or 0),
                        "at": store.now_ms(),
                    },
                )
            claw.emit(
                "reply",
                reply,
                files = [item["name"] for item in files],
                tools = result.tool_names,
                prompt_tokens = usage.get("prompt_tokens"),
            )
            claw.emit("turn_finished", thread_id = thread_id, status = "completed")
        except TurnFailed as failure:
            if failure.code == "cancelled" and not claw.running:
                self._keep_steps(carry.finished(failure.partial))
                raise asyncio.CancelledError from None
            if failure.code == "cancelled":
                if self.mirror is not None:
                    await self.mirror.settle(
                        "cancelled",
                        [*self.done, *failure.partial],
                        {"claw": {"origins": origins}},
                        finish_reason = "cancelled",
                        before = self.before,
                    )
                    await asyncio.to_thread(carry.forget, self.thread_id, self.cut)
                await asyncio.to_thread(store.mark_inbound, ids, "done")
                await claw.studio.clear("model")
                claw.models.notice_state = None
                await claw.delivery.notify(
                    "[Agent] Stopped.",
                    origins = reach,
                    kind = "turn",
                    window_text = "" if self.mirror is not None else "Reply stopped.",
                )
                claw.emit("notice", "Turn cancelled.")
                claw.emit("turn_finished", thread_id = self.thread_id, status = "cancelled")
            else:
                steps = await self._settle_failed(failure.message, origins)
                await asyncio.to_thread(store.mark_inbound, ids, "failed")
                await claw.delivery.notify(
                    f"[Agent] Could not answer ({failure.code}): {failure.message[:300]}. "
                    + (
                        "What it did so far is kept. Send /retry to go on from there."
                        if steps
                        else "Send /retry to try again."
                    ),
                    origins = reach,
                    durable = True,
                    kind = "turn",
                    action = "retry",
                    window_text = f"Couldn't {'finish the reply' if steps else 'reply'}: "
                    f"{failure.message[:300].rstrip('.')}."
                    + (" The steps above are done; Retry goes on from there." if steps else ""),
                )
                claw.emit("error", f"Turn failed: {failure.code}: {failure.message}")
                claw.emit("turn_finished", thread_id = self.thread_id, status = "failed")
        except asyncio.CancelledError:
            if not claw.running or _task_cancelling():
                self._keep_steps(carry.live_parts(self.context.live if self.context else None))
                raise
            logger.exception("claw: chat turn was cancelled from below")
            self.done += carry.live_parts(self.context.live if self.context else None)
            await self._settle_failed("interrupted", origins)
            await asyncio.to_thread(store.mark_inbound, ids, "failed")
            await claw.delivery.notify(
                "[Agent] The reply was interrupted. Send /retry to try again.",
                origins = reach,
                durable = True,
                kind = "turn",
                action = "retry",
                window_text = "The reply was interrupted.",
            )
            claw.emit("turn_finished", thread_id = self.thread_id, status = "failed")
        except Exception as exc:
            logger.exception("claw: chat turn crashed")
            await self._settle_failed(str(exc)[:200], origins)
            await asyncio.to_thread(store.mark_inbound, ids, "failed")
            await claw.delivery.notify(
                f"[Agent] Internal error: {str(exc)[:200]}. Send /retry to try again.",
                origins = reach,
                durable = True,
                kind = "turn",
                action = "retry",
                window_text = f"Something went wrong: {str(exc)[:200].rstrip('.')}.",
            )
            claw.emit("error", f"Turn crashed: {exc}")
            claw.emit("turn_finished", thread_id = self.thread_id, status = "failed")
        finally:
            for channel in pushed:
                try:
                    await channel.typing(False)
                except Exception:
                    pass
            claw.broker.expire_turn(self.thread_id)
            self.turn_active = False
            self.cancel = None
            self.mirror = None
            self.origins = []
            self.reach = []
            claw.emit_queue()
            await claw.studio.clear("retry")

    def _keep_steps(self, done: list[dict]) -> None:
        if self.mirror is not None:
            kept = [*self.before, *self.done, *done]
            files = self.context.files if self.context else ()
            self.mirror.keep_now(kept, "The agent stopped.", files)
            if kept and self.thread_id:
                carry.forget(self.thread_id, self.cut)

    async def _settle_failed(self, error: str, origins: list[str]) -> bool:
        if self.mirror is None or not (self.done or self.before):
            await self._discard(error)
            return bool(self.cut)
        files = list(self.context.files) if self.context else []
        try:
            await self.mirror.settle(
                "failed",
                self.done,
                {"claw": {"origins": origins, carry.UNFINISHED: True, carry.QUEUED: files}},
                "error",
                error,
                before = self.before,
            )
            await asyncio.to_thread(carry.forget, self.thread_id, self.cut)
        except Exception:
            logger.exception("claw: could not keep a cut reply")
        return True

    async def _discard(self, error: str) -> None:
        if self.mirror is not None:
            try:
                await self.mirror.discard(error)
            except Exception:
                logger.exception("claw: could not discard a live run")
            self.mirror = None

    async def answer(self, thread_id: str, context: "ClawContext", batch: list[dict]):
        claw = self.claw
        attempt = 0
        with_tools = True
        pictures = True
        went_on = False
        attached = any(f.get("kind") == "image" for item in batch for f in item["files"])
        while True:
            cancel = claw.cancel_event("chat")
            self.cancel = cancel
            if self.stop_requested:
                raise TurnFailed("cancelled")
            try:
                state = await claw.models.ensure_model(cancel, origins = tuple(self.reach))
                if not pictures:
                    state = {**state, "vision": False}
                return await self.run_chat(thread_id, context, state, cancel, batch, with_tools)
            except TurnFailed as failure:
                if failure.code == "cancelled" or not claw.running:
                    raise
                done = carry.finished(failure.partial)
                context.live = None
                self.done += done
                if not self.done:
                    await self._discard(failure.message)
                    context.files[:] = self.queued
                if failure.code == "mcp_unavailable" and context.mcp:
                    unreachable = claw.mcp_names(context.mcp)
                    servers = ", ".join(unreachable) or "MCP"
                    context.mcp = ()
                    await claw.delivery.notify(
                        f"[Agent] MCP servers unreachable ({servers}): answered without them.",
                        origins = self.reach,
                        kind = "turn",
                        window_text = (
                            f"Couldn't reach the MCP server {servers}, so this reply doesn't use it."
                            if len(unreachable) == 1
                            else f"Couldn't reach the MCP servers {servers}, so this reply "
                            "doesn't use them."
                        ),
                    )
                    continue
                if (
                    failure.code == "failed"
                    and pictures
                    and is_connection(claw.models.turn_model())
                    and (_REFUSES_PICTURES.search(failure.message) or (attached and not with_tools))
                ):
                    pictures = False
                    claw.emit("notice", "The model refused the picture; answering without it.")
                    continue
                if self.done or self.before:
                    if failure.code == "failed" and not went_on:
                        went_on = True
                        claw.emit("notice", "Turn failed; going on from its last step.")
                        continue
                elif failure.code == "failed" and with_tools:
                    with_tools = False
                    claw.emit("notice", "Turn failed; retrying with text-only history.")
                    continue
                if failure.transient and attempt < len(RETRY_DELAYS_S):
                    delay = RETRY_DELAYS_S[attempt]
                    attempt += 1
                    claw.emit("notice", f"Turn failed ({failure.code}); retrying in {delay}s.")
                    if attempt == 1 and failure.code == "connection":
                        # The tries take minutes: say now what the reply waits for.
                        await claw.studio.notice(
                            f"{failure.message}. Trying again for up to "
                            f"{round(sum(RETRY_DELAYS_S) / 60)} minutes.",
                            kind = "retry",
                        )
                    until = time.monotonic() + delay
                    while time.monotonic() < until and not self.stop_requested:
                        await asyncio.sleep(min(1.0, until - time.monotonic()))
                    continue
                raise

    async def run_chat(
        self,
        thread_id: str,
        context: "ClawContext",
        state: dict,
        cancel: threading.Event,
        queued: list[dict],
        with_tools: bool = True,
    ):
        from core.claw.files import with_images
        from state.tool_policy import TOOL_CALLS_PAUSED_MESSAGE, tool_calls_paused

        claw = self.claw
        context.said = "\n".join(item["text"] or "" for item in queued)
        files, note = None, ""
        # A smaller window is compacted so often that the memory might as well be read anew.
        if (state.get("context") or fit.FIXED_MEMORY_FROM) >= fit.FIXED_MEMORY_FROM:
            files, note = await asyncio.to_thread(
                memory_view.update, thread_id, state.get("context"), queued[-1]["id"]
            )
        if note:
            await asyncio.to_thread(add_note, thread_id, queued[-1]["id"], "memory", note)
        system = await asyncio.to_thread(
            claw.system_prompt, "chat", context, None, state.get("context"), files
        )
        await self.tell_small_window(context, state.get("context"))

        def read_history() -> list[dict]:
            return prompt.history_messages(
                thread_id, with_tools = with_tools, window = state.get("context")
            )

        history = await asyncio.to_thread(read_history)
        seen = "\n".join(str(m["content"]) for m in history if m["role"] == "user")
        earlier = await asyncio.to_thread(self.earlier, context.said, thread_id, seen)
        if earlier:
            await asyncio.to_thread(add_note, thread_id, queued[-1]["id"], "earlier", earlier)
            history = await asyncio.to_thread(read_history)
        while history and history[-1]["role"] != "user":
            history.pop()
        if not history:
            raise TurnFailed("empty", "Nothing to answer.")
        if state.get("context"):
            used = context.tool_tokens + fit.tokens(system)
            prompt.quote_long_reply(history, fit.last_reply_tokens(state["context"], used))
        images = [f for item in queued for f in item["files"] if f.get("kind") == "image"]
        if images:
            text = history[-1]["content"]
            # Said for this turn only: a later one may be answered by a model that sees pictures.
            content = (
                with_images(text, images, context.workspace)
                if state.get("vision", False) is not False
                else f"{UNSEEN_PICTURES}\n\n{text}"
            )
            history[-1] = {"role": "user", "content": content}
        if tool_calls_paused():
            await claw.studio.notice(TOOL_CALLS_PAUSED_MESSAGE, kind = "turn")
        steps = carry.as_messages([*self.before, *self.done])
        messages = [{"role": "system", "content": system}, *history, *steps]
        for message in messages:
            context.saw(message.get("content"))
            context.brought_in(message.get("name"), message.get("content"))
        model = claw.models.turn_model()
        self.live_count = 0
        if self.mirror is None:
            self.mirror = await RunMirror.open(
                thread_id = thread_id,
                user_message_id = queued[-1]["id"],
                owner_subject = claw.owner_subject,
                kind = "chat",
                origins = self.origins,
                model = model or state.get("model"),
                session_id = workspace.session_id(),
                on_cancel = self.request_stop,
            )
        claw.emit(
            "turn_started",
            run_id = self.mirror.run_id,
            thread_id = thread_id,
            origins = self.origins,
            kind = "chat",
        )
        return await engine.run_turn(
            claw.app,
            run_id = str(uuid.uuid4()),
            owner_subject = claw.owner_subject,
            messages = messages,
            tool_fields = claw.tool_fields("chat", bool(state.get("vision")), context = context),
            model = model,
            timezone = claw.timezone,
            cancel_event = cancel,
            timeout_s = None,
            sampling = await asyncio.to_thread(chat_sampling, thread_id, model),
            extra_fields = {
                "thread_id": thread_id,
                "user_message_id": queued[-1]["id"],
                "max_tool_calls_per_message": self.chat_tool_calls(),
                "session_id": workspace.session_id(),
                "context_overflow": "truncate_oldest",
                **({"studio_tool_history": True} if prompt.has_tool_history(messages) else {}),
            },
            claw_context = context,
            effort = claw.config.get("reasoning_effort"),
            on_text = self.live_text,
            on_event = claw.turn_events(
                self.mirror, "chat", thread_id, self.origins, queued, context
            ),
            confirmation_rule = claw.confirmation_rule(context),
            private_attrs = claw.mcp_attrs(context),
        )

    def earlier(self, text: str, thread_id: str, seen: str) -> str:
        try:
            gone = memory_view.gone()
            return history_search.related(
                text,
                thread_id,
                self.claw.timezone,
                seen,
                lambda said: not gone.isdisjoint(memory_view.names(said)),
            )
        except Exception:
            logger.exception("claw: could not search the earlier conversations")
            return ""

    async def tell_small_window(self, context: "ClawContext", window: Optional[int]) -> None:
        if "job" not in context.left_out or window == self.told_window:
            return
        self.told_window = window
        await self.claw.studio.clear("window")
        await self.claw.delivery.notify(
            f"[Agent] The model's context length is only {window:,} tokens, so I work without "
            f"{', '.join(context.missing)}. I see less of my memory and of earlier messages, and "
            "little of what a command, a file or a web page returns. A longer context length in "
            "the model's settings brings all of it back.",
            origins = self.reach,
            kind = "window",
        )

    def chat_tool_calls(self) -> int:
        value = (self.claw.config.get("chat") or {}).get("max_tool_calls")
        try:
            return max(1, min(9999, int(value)))
        except (TypeError, ValueError):
            return 9999

    def live_text(self, text: str) -> None:
        self.live_count += 1
        text = final_text(text).strip()
        if not text:
            return
        entries = self.claw.delivery.entries(Outgoing("reply", text), self.reach)
        if not entries:
            return
        self.live_sent = True
        previous = self.live_queue

        async def queue() -> None:
            if previous is not None:
                await previous
            for entry in entries:
                await asyncio.to_thread(store.queue_outbox, entry)
                self.claw.delivery.wake(entry["channel"])

        self.live_queue = asyncio.ensure_future(queue())
        self.claw.emit("reply", text)

    async def show_elsewhere(self, item: dict, workspace: Optional[str]) -> None:
        written_on = item.get("channel") or "telegram"
        others = [name for name in self.reach if name != written_on]
        if not others:
            return
        from core.claw.tools import stage_received

        files = []
        for info in item.get("files") or []:
            staged = await asyncio.to_thread(stage_received, workspace, info.get("path") or "")
            if staged is None:
                logger.warning("claw: %s is gone, not shown on %s", info.get("name"), others)
                continue
            files.append({"path": str(staged), "caption": ""})
        out = Outgoing("owner", item.get("text") or "", tuple(files), "message", written_on)
        for entry in self.claw.delivery.entries(out, others):
            await asyncio.to_thread(store.queue_outbox, entry)
            self.claw.delivery.wake(entry["channel"])

    def note_arrival(self, channel: Any) -> None:
        if (
            channel.pushes
            and self.turn_active
            and channel.name not in self.acked
            and self.elapsed() > ACK_AFTER_S
        ):
            self.acked.add(channel.name)
            minutes = max(1, int(self.elapsed() // 60))
            broker = getattr(self.claw, "broker", None)
            pending = bool(broker and broker.pending_for(self.thread_id))
            self.claw.spawn(channel.queued_while_busy(minutes, pending), "claw-ack")


def _without_echoed_time(parts: list[dict]) -> list[dict]:
    return [
        {**part, "text": prompt._ECHOED_TIME.sub("", part["text"], count = 1)}
        if part.get("type") == "text"
        else part
        for part in parts
    ]


def _kept_code(found: re.Match) -> str:
    return found[0] if found[1] else ""


def final_text(text: str) -> str:
    # A tag inside code is one the reply talks about.
    text = re.sub(r"(`+).*?\1|<think>.*?</think>", _kept_code, text or "", flags = re.DOTALL)
    return prompt.strip_tool_notes(text)


def reply_text(result, sent: int = 0) -> str:
    texts = [part.get("text") for part in result.steps if part.get("type") == "text"][sent:]
    segments = (final_text(text).strip() for text in [*texts, result.content])
    return "\n\n".join(segment for segment in segments if segment)


def _file_view(item: dict) -> dict:
    return {key: item.get(key) for key in ("id", "name", "mime", "size", "caption") if key in item}
