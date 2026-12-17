# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Slash commands, the same from every channel. They are answered without the model, at the
channel that sent them, and never enter the conversation."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import TYPE_CHECKING, Awaitable, Callable

from core.claw import jobs, store, workspace

if TYPE_CHECKING:
    from core.claw.service import ClawService

# reply(text, markdown=False): one line back to whoever sent the command.
Reply = Callable[..., Awaitable[None]]

HELP = (
    ("/help", "this list"),
    ("/status", "model, jobs, heartbeat, and what is running"),
    ("/context", "tokens the conversation uses now, out of the model's window"),
    ("/jobs", "list scheduled jobs"),
    ("/run NAME, /pause NAME, /resume NAME, /delete NAME", "manage a job"),
    ("/heartbeat on|off", "periodic checks of HEARTBEAT.md"),
    ("/model [ID]", "show or switch the model"),
    ("/stop", "cancel the current reply"),
    ("/retry", "retry the last message that failed"),
    ("/new", "start a fresh conversation (the old one stays in the Claw window)"),
)

HELP_TEXT = (
    "Commands:\n"
    + "\n".join(f"{command}: {text}" for command, text in HELP)
    + "\nAnything else is a message to the assistant."
)


class CommandRouter:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw

    def status_text(self) -> str:
        """Settings, jobs, then the workspace, in Markdown; /status puts the model above them."""
        claw = self.claw
        heartbeat = claw.config.get("heartbeat") or {}
        beat = (
            f"every {int(heartbeat.get('every_minutes') or 30)} min"
            if heartbeat.get("enabled")
            else "off"
        )
        folder = workspace.workspace_dir() if store.get_state(workspace.PROJECT_STATE_KEY) else None
        folder = str(folder or "none")
        if folder.startswith(str(Path.home()) + os.sep):
            folder = "~" + folder[len(str(Path.home())) :]
        tools = "full access, no sandbox" if claw.full_access else "sandboxed"
        return (
            f"**Tools** {tools}\n**Heartbeat** {beat}\n**Time zone** {claw.timezone}\n\n"
            f"{jobs.list_text()}\n\n**Workspace** `{folder}`"
        )

    async def handle(self, origin: str, text: str, reply: Reply) -> None:
        claw = self.claw
        head, _, rest = text.partition(" ")
        command = head.split("@", 1)[0].lower()
        arg = rest.strip()
        claw.emit("inbound", text, command = True, channel = origin)
        tz = claw.timezone
        if command in ("/start", "/help"):
            await reply(HELP_TEXT)
        elif command == "/status":
            state = await claw.models.model_state()
            head = (
                "Loading" if state.get("loading") else "Ready" if state.get("ready") else "No model"
            )
            facts = [state.get("variant")]
            if state.get("context"):
                facts.append(f"{round(state['context'] / 1000)}k context")
            lines = [" · ".join([f"**{head}**", *(fact for fact in facts if fact)])]
            if state.get("model"):
                lines.append(str(state["model"]))
            if claw.lane.turn_active:
                minutes = int(claw.lane.elapsed() // 60)
                took = f"{minutes} min" if minutes else "under a minute"
                lines.append(f"Working on a reply for {took} (/stop cancels it)")
            settings = await asyncio.to_thread(self.status_text)
            await reply("\n".join(lines) + "\n\n" + settings, markdown = True)
        elif command == "/context":
            await reply(await claw.conversation.context_report())
        elif command == "/jobs":
            await reply(await asyncio.to_thread(jobs.list_text), markdown = True)
        elif command in ("/run", "/pause", "/resume", "/delete"):
            if not arg:
                await reply(f"Usage: {command} NAME")
                return
            result = await asyncio.to_thread(jobs.manage, {"action": command[1:], "name": arg}, tz)
            if command in ("/run", "/resume"):
                claw.runner.wake.set()
            claw.emit("jobs_changed")
            await reply(result)
        elif command == "/stop":
            if not claw.lane.request_stop():
                await reply("Nothing is running.")
        elif command == "/retry":
            await reply(await claw.retry())
        elif command == "/new":
            await claw.new_conversation(origin)
            # The window shows the empty conversation, as Chat's New chat does: nothing to say.
            if origin != "studio":
                await reply("Started a fresh conversation. The old one stays in the Claw window.")
        elif command == "/heartbeat":
            settings = claw.config.setdefault("heartbeat", {})
            if arg.lower() in ("on", "off"):
                settings["enabled"] = arg.lower() == "on"
                await asyncio.to_thread(claw.persist_config)
                await asyncio.to_thread(claw.runner.sync_heartbeat)
                claw.runner.wake.set()
                claw.emit("jobs_changed")
            tasks = await asyncio.to_thread(workspace.heartbeat_tasks)
            state = "on" if settings.get("enabled") else "off"
            listing = "\n".join(f"- {t}" for t in tasks) or "(no active tasks)"
            await reply(
                f"Heartbeat is {state}, every {settings.get('every_minutes', 30)} min.\n{listing}"
            )
        elif command == "/model":
            # A load takes minutes: polling (new messages, /stop) must not wait for it.
            claw.spawn(claw.models.switch(arg, reply), "claw-model")
        elif command == "/pair":
            await reply("Already paired.")
        else:
            await reply(f"Unknown command {command}.\n\n{HELP_TEXT}")


def help_items() -> list[dict]:
    return [{"command": command, "text": text} for command, text in HELP]
