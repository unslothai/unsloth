# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Awaitable, Callable

from core.claw import jobs, research, store, studio_tools, workspace
from core.claw.models import model_name

if TYPE_CHECKING:
    from core.claw.service import ClawService

Reply = Callable[..., Awaitable[None]]
_COMMAND = re.compile(r"/[A-Za-z_]*(?:@\w+)?(?:\s|$)")


def is_command(text: str) -> bool:
    """A leading /word, or a lone / (answered with the list); /home/me/a.txt is a message."""
    return bool(_COMMAND.match(text))


HELP = (
    ("/help", "this list"),
    ("/status", "model, jobs, heartbeat, and what is running"),
    ("/context", "tokens the conversation uses now, out of the model's window"),
    ("/jobs", "list scheduled jobs"),
    ("/run NAME, /pause NAME, /resume NAME, /delete NAME", "manage a job"),
    ("/heartbeat on|off", "periodic checks of HEARTBEAT.md"),
    ("/model [ID]", "show or switch the model"),
    ("/training", "the training run going now and how earlier ones ended"),
    ("/research QUESTION", "start Deep Research and get its report here"),
    ("/skills", "list the skills to use with @NAME in a message"),
    ("/stop [NAME]", "cancel the current reply, or a job's current run"),
    ("/retry", "retry the last message that failed"),
    ("/new", "start a fresh conversation (the old one stays in the Agent window)"),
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
        claw = self.claw
        heartbeat = claw.config.get("heartbeat") or {}
        beat = (
            f"every {int(heartbeat.get('every_minutes') or 30)} min"
            if heartbeat.get("enabled")
            else "off"
        )
        if heartbeat.get("enabled") and heartbeat.get("quiet_start") and heartbeat.get("quiet_end"):
            beat += f", quiet {heartbeat['quiet_start']} to {heartbeat['quiet_end']}"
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
                lines.append(await asyncio.to_thread(model_name, str(state["model"])))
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
            if command != "/pause":
                claw.runner.wake.set()
            claw.emit("jobs_changed")
            await reply(result)
        elif command == "/stop":
            if arg:
                await reply(await claw.runner.stop(arg))
            elif not claw.lane.request_stop():
                names = list(claw.runner.slugs.values())
                await reply(
                    f"No reply to stop. Running now: {', '.join(names)}. "
                    f"Send /stop {names[0]} to stop it."
                    if names
                    else "Nothing is running."
                )
        elif command == "/retry":
            await reply(await claw.retry())
        elif command == "/new":
            await claw.new_conversation(origin)
            if origin != "studio":
                await reply("Started a fresh conversation. The old one stays in the Agent window.")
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
            claw.spawn(claw.models.switch(arg, reply), "claw-model")
        elif command == "/training":
            await reply(await asyncio.to_thread(studio_tools.training_text, tz))
        elif command == "/research":
            if not arg:
                await reply("Usage: /research QUESTION")
                return
            state = await claw.models.model_state()
            result = await asyncio.to_thread(research.start, claw, arg, state.get("model"))
            await reply(
                "Deep Research started. The report comes here when it is ready."
                if result == research.STARTED
                else result.removeprefix("Error: ")
            )
        elif command == "/skills":
            await reply(await asyncio.to_thread(skills_text, claw.skills_offered()))
        elif command == "/pair":
            await reply("Already paired.")
        else:
            await reply(f"Unknown command {command}.\n\n{HELP_TEXT}")


def skills_text(offered: bool) -> str:
    from core.inference.skills import enabled_skills

    if not offered:
        return "Skills are off in the Agent settings."
    skills = [skill for skill in enabled_skills() if skill.get("user_invocable") is not False]
    if not skills:
        return "No skill is on. Turn skills on in Unsloth, under Skills."
    lines = []
    for skill in skills:
        about = " ".join(str(skill.get("description") or "").split())
        lines.append(f"@{skill['name']}: {about if len(about) <= 120 else about[:117] + '...'}")
    return "Skills:\n" + "\n".join(lines) + "\nWrite @NAME in a message to use one."


def help_items() -> list[dict]:
    return [{"command": command, "text": text} for command, text in HELP]
