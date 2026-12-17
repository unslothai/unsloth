# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The chat lane: one turn at a time over the one inbound queue every channel feeds. A turn
answers the oldest queued message's conversation together with the messages after it there, from
any channel. The window always shows the turn through its live run. Every bound push channel
follows it too, whichever channel the owner wrote on: the owner's messages from the others, quoted,
then the reply and the turn's notices, so each channel reads as the same conversation."""

from __future__ import annotations

import asyncio
import re
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Optional

from loggers import get_logger

from core.claw import engine, prompt, store, workspace
from core.claw.channels.base import Outgoing
from core.claw.conversation import PENDING_KEY, USAGE_PREFIX
from core.claw.engine import TurnFailed, _task_cancelling, answer_parts, chat_sampling
from core.claw.live import RunMirror
from core.inference.tool_budget import DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE

if TYPE_CHECKING:
    from core.claw.service import ClawService
    from core.claw.tools import ClawContext

logger = get_logger(__name__)

RETRY_DELAYS_S = (5, 10, 20, 40, 80, 160, 300)
ACK_AFTER_S = 20.0


class ChatLane:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw
        self.wake: Optional[asyncio.Event] = None
        self.cancel: Optional[threading.Event] = None
        self.turn_active = False
        self.turn_started = 0.0
        self.origins: list[str] = []
        # The push channels following this turn: every bound one at its start.
        self.reach: list[str] = []
        self.thread_id: Optional[str] = None
        self.mirror: Optional[RunMirror] = None
        self.stop_requested = False
        # Channels told this turn that their new message waits (see receive).
        self.acked: set[str] = set()
        # Texts of this turn sent before its end (see live_text).
        self.live_count = 0
        self.live_sent = False
        self.live_queue: Optional[asyncio.Future] = None

    def reset(self) -> None:
        self.wake = asyncio.Event()

    def elapsed(self) -> float:
        return time.monotonic() - self.turn_started if self.turn_active else 0.0

    def request_stop(self) -> bool:
        """/stop from any channel, Stop in the window, or a cancel of the live run."""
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
            # Cleared before looking, so a message that lands during a turn wakes the next pass.
            self.wake.clear()
            await claw.conversation.drain_deliveries()
            queued = await asyncio.to_thread(store.queued_inbound, claw.telegram_binding())
            if queued:
                await self.chat_turn(queued)
            else:
                await self.wake.wait()

    async def chat_turn(self, queued: list[dict]) -> None:
        claw = self.claw
        # One turn answers one conversation: the oldest queued message's, with the messages that
        # follow it there. Messages sent after a /new get the next turn.
        sent_in = queued[0].get("threadId")
        batch = []
        for item in queued:
            if item.get("threadId") != sent_in:
                break
            batch.append(item)
        ids = [item["id"] for item in batch]
        origins = sorted({item.get("channel") or "telegram" for item in batch})
        await asyncio.to_thread(store.mark_inbound, ids, "running")
        self.stop_requested = False
        self.turn_active = True
        self.turn_started = time.monotonic()
        self.origins = origins
        self.acked = set()
        self.live_sent = False
        self.live_queue = None
        self.mirror = None
        pushed = claw.delivery.targets(None)
        reach = self.reach = [channel.name for channel in pushed]
        for channel in pushed:
            await channel.typing(True)
        # What the last turn reported (stopped, failed) is over now.
        await claw.studio.clear("turn")
        claw.emit_queue()
        try:
            thread_id = await asyncio.to_thread(claw.conversation.turn_thread, sent_in)
            self.thread_id = thread_id
            context = claw.context("chat")
            # Saved now, not on arrival: a message that lands mid-turn follows that turn's reply.
            for item in batch:
                if await asyncio.to_thread(claw.conversation.save_user_message, item, thread_id):
                    await self.show_elsewhere(item, context.workspace)
            claw.emit("inbound_saved", thread_id = thread_id, inbound_ids = ids)
            # The window shows the turn as under way now; its run (run_id) may start only after
            # the model is ready, which can take a while.
            claw.emit(
                "turn_started",
                run_id = None,
                thread_id = thread_id,
                origins = origins,
                kind = "chat",
            )
            result = await self.answer(thread_id, context, batch)
            if self.live_queue is not None:
                await self.live_queue  # what went out mid-turn is queued ahead of the rest
            for channel in pushed:
                await channel.typing(False)
            files = [_file_view(item) for item in context.files]
            parts, metadata = answer_parts(
                result, {"turnId": str(uuid.uuid4()), "origins": origins, "files": files}
            )
            await self.mirror.settle("completed", parts, metadata, result.finish_reason)
            reply = reply_text(result, self.live_count)
            empty = not reply.strip() and not context.files and not self.live_sent
            if empty:
                reply = "(The model returned an empty reply.)"
                await claw.studio.notice(
                    "The model sent an empty reply. Try again or rephrase.", kind = "turn"
                )
            if (result.finish_reason or "") == "length":
                reply += "\n\n[claw] The reply hit the length limit and was cut off."
            # From here the answer is durable: a restart sends it instead of answering again.
            entries = claw.delivery.entries(
                Outgoing("reply", reply, tuple(context.files), "reply"), reach
            )
            await asyncio.to_thread(store.record_answer, ids, entries)
            for entry in entries:
                claw.delivery.wake(entry["channel"])
            usage = result.usage or {}
            if usage.get("prompt_tokens"):
                # What the conversation occupied after this reply: /context falls back to it.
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
            if await asyncio.to_thread(store.get_state, PENDING_KEY):
                # A conversation left with /new while the model could not write its note.
                claw.spawn(claw.conversation.fold_pending(), "claw-consolidate")
        except TurnFailed as failure:
            if failure.code == "cancelled" and not claw.running:
                # Shutdown, not /stop: the next start answers.
                if self.mirror is not None:
                    self.mirror.discard_now("The claw stopped.")
                raise asyncio.CancelledError from None
            if failure.code == "cancelled":
                if self.mirror is not None:
                    # What was streamed stays, marked stopped, as Chat keeps a stopped reply.
                    await self.mirror.settle(
                        "cancelled",
                        failure.partial,
                        {"claw": {"origins": origins}},
                        finish_reason = "cancelled",
                    )
                await asyncio.to_thread(store.mark_inbound, ids, "done")
                # Nothing waits for a model any more: its window notice goes, and comes back if
                # the next message waits again.
                await claw.studio.clear("model")
                claw.models.notice_state = None
                await claw.delivery.notify(
                    "[claw] Stopped.",
                    origins = reach,
                    kind = "turn",
                    # The window marks a kept reply stopped in the thread, as Chat does; a card
                    # would repeat it. Stopped before a reply opened, the card is all it shows.
                    window_text = "" if self.mirror is not None else "Reply stopped.",
                )
                claw.emit("notice", "Turn cancelled.")
                claw.emit("turn_finished", thread_id = self.thread_id, status = "cancelled")
            else:
                await self._discard(failure.message)
                await asyncio.to_thread(store.mark_inbound, ids, "failed")
                await claw.delivery.notify(
                    f"[claw] Could not answer ({failure.code}): {failure.message[:300]}. "
                    "Send /retry to try again.",
                    origins = reach,
                    durable = True,
                    kind = "turn",
                    action = "retry",
                    # The window offers Retry, and keeps the error code out of the sentence.
                    window_text = f"Couldn't reply: {failure.message[:300].rstrip('.')}.",
                )
                claw.emit("error", f"Turn failed: {failure.code}: {failure.message}")
                claw.emit("turn_finished", thread_id = self.thread_id, status = "failed")
        except asyncio.CancelledError:
            if not claw.running or _task_cancelling():
                # Shutting down: the next start answers what was not answered yet.
                if self.mirror is not None:
                    self.mirror.discard_now("The claw stopped.")
                raise
            logger.exception("claw: chat turn was cancelled from below")
            await self._discard("interrupted")
            await asyncio.to_thread(store.mark_inbound, ids, "failed")
            await claw.delivery.notify(
                "[claw] The reply was interrupted. Send /retry to try again.",
                origins = reach,
                durable = True,
                kind = "turn",
                action = "retry",
                window_text = "The reply was interrupted.",
            )
            claw.emit("turn_finished", thread_id = self.thread_id, status = "failed")
        except Exception as exc:
            logger.exception("claw: chat turn crashed")
            await self._discard(str(exc)[:200])
            await asyncio.to_thread(store.mark_inbound, ids, "failed")
            await claw.delivery.notify(
                f"[claw] Internal error: {str(exc)[:200]}. Send /retry to try again.",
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
            self.turn_active = False
            self.cancel = None
            self.mirror = None
            self.origins = []
            self.reach = []
            claw.emit_queue()

    async def _discard(self, error: str) -> None:
        if self.mirror is not None:
            try:
                await self.mirror.discard(error)
            except Exception:
                logger.exception("claw: could not discard a live run")
            self.mirror = None

    async def answer(self, thread_id: str, context: "ClawContext", batch: list[dict]):
        """Run the turn until it answers, waiting for the model and retrying transient failures.
        Returns the result, with self.mirror holding its live run; raises TurnFailed."""
        claw = self.claw
        attempt = 0
        with_tools = True
        while True:
            # A fresh event per attempt: Studio's gate refuses to start under a set one.
            cancel = claw.cancel_event("chat")
            self.cancel = cancel
            if self.stop_requested:
                raise TurnFailed("cancelled")
            try:
                state = await claw.models.ensure_model(cancel, origins = tuple(self.reach))
                return await self.run_chat(thread_id, context, state, cancel, batch, with_tools)
            except TurnFailed as failure:
                if failure.code == "cancelled" or not claw.running:
                    raise
                await self._discard(failure.message)
                context.files.clear()
                if failure.code == "mcp_unavailable" and context.mcp:
                    # Answer without them rather than not at all.
                    unreachable = claw.mcp_names(context.mcp)
                    servers = ", ".join(unreachable) or "MCP"
                    context.mcp = ()
                    await claw.delivery.notify(
                        f"[claw] MCP servers unreachable ({servers}): answered without them.",
                        origins = self.reach,
                        window_text = (
                            f"Couldn't reach the MCP server {servers}, so this reply doesn't use it."
                            if len(unreachable) == 1
                            else f"Couldn't reach the MCP servers {servers}, so this reply "
                            "doesn't use them."
                        ),
                    )
                    continue
                if failure.code == "failed" and with_tools:
                    # A replayed tool call the chat template rejects must not break the chat for
                    # good.
                    with_tools = False
                    claw.emit("notice", "Turn failed; retrying with text-only history.")
                    continue
                if failure.transient and attempt < len(RETRY_DELAYS_S):
                    delay = RETRY_DELAYS_S[attempt]
                    attempt += 1
                    claw.emit("notice", f"Turn failed ({failure.code}); retrying in {delay}s.")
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

        claw = self.claw
        system = await asyncio.to_thread(claw.system_prompt, "chat", context.workspace)
        history = await asyncio.to_thread(
            lambda: prompt.history_messages(thread_id, with_tools = with_tools)
        )
        # Answer the conversation up to its last message from the owner. A reply after it was
        # saved but never sent (a restart, or /retry after Telegram refused it) is answered
        # again, and the new reply becomes its sibling, as Regenerate does in the Chat UI.
        while history and history[-1]["role"] != "user":
            history.pop()
        if not history:
            raise TurnFailed("empty", "Nothing to answer.")
        if state.get("vision"):
            images = [f for item in queued for f in item["files"] if f.get("kind") == "image"]
            if images:
                history[-1] = {
                    "role": "user",
                    "content": with_images(history[-1]["content"], images, context.workspace),
                }
        messages = [{"role": "system", "content": system}, *history]
        model = claw.models.turn_model()
        self.live_count = 0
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
            tool_fields = claw.tool_fields("chat", state.get("vision", False), context = context),
            model = model,
            timezone = claw.timezone,
            cancel_event = cancel,
            # No wall-clock limit: the owner is there to /stop, and a stalled stream fails anyway.
            timeout_s = None,
            sampling = await asyncio.to_thread(chat_sampling, thread_id, model),
            extra_fields = {
                "thread_id": thread_id,
                # With thread_id it keys Studio's file history, so Rewind restores what tools
                # changed.
                "user_message_id": queued[-1]["id"],
                "max_tool_calls_per_message": self.chat_tool_calls(),
                "session_id": workspace.session_id(),
                # Compacted as Chat does with auto-compaction on: the server's policy, at the limit.
                "context_overflow": "truncate_oldest",
                # The replayed calls came from Studio's own tool loop, not a client contract.
                **({"studio_tool_history": True} if prompt.has_tool_history(history) else {}),
            },
            claw_context = context,
            on_text = self.live_text,
            on_event = claw.turn_events(self.mirror, "chat", thread_id, self.origins, queued),
            confirmation_rule = claw.confirmation_rule("chat"),
            private_attrs = claw.mcp_attrs(context),
        )

    def chat_tool_calls(self) -> int:
        """chat.max_tool_calls, 1 to 9999 (Studio's "Max"); 0 would turn the claw's tools off."""
        value = (self.claw.config.get("chat") or {}).get("max_tool_calls")
        try:
            return max(1, min(9999, int(value)))
        except (TypeError, ValueError):
            return DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE

    def live_text(self, text: str) -> None:
        """A text the model wrote before a tool call goes out now, to the push channels following
        the turn, as its own message (as Hermes agent sends interim messages), and leaves
        the final reply. Queued in order through the outbox, so a restart cannot lose it. The
        window sees it in the live run."""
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
        """An owner message, once it is in the conversation, goes to the push channels following
        the turn that it was not written on, with its files, ahead of the reply in their outbox. A
        bot cannot post as the owner, so the channel shows it quoted under a label."""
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
        """A message reached the claw: a push channel waiting behind a long turn hears so once."""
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


def final_text(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags = re.DOTALL)
    return prompt.strip_tool_notes(text)


def reply_text(result, sent: int = 0) -> str:
    """Every text of the turn in order, as Chat shows it, past the first `sent` that already went
    out mid-turn: an answer written before a last tool call belongs to the reply too."""
    texts = [part.get("text") for part in result.steps if part.get("type") == "text"][sent:]
    segments = (final_text(text).strip() for text in [*texts, result.content])
    return "\n\n".join(segment for segment in segments if segment)


def _file_view(item: dict) -> dict:
    """A sent file as the window lists it (no host path)."""
    return {key: item.get(key) for key in ("id", "name", "mime", "size", "caption") if key in item}
