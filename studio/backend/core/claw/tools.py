# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw tools (send_file, remember, job, job_done, heartbeat, claw_status), offered only to the
claw's own requests.

Offered from `routes.inference._select_request_tools` and executed from
`core.inference.tools.execute_tool`, both through a context variable the claw sets around its own
completion: no request field (a thread id, say) can make another request get these tools.
"""

from __future__ import annotations

import contextvars
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from loggers import get_logger

logger = get_logger(__name__)

PHOTO_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_SEND_BYTES = 50 * 1024 * 1024


@dataclass
class ClawContext:
    kind: str  # chat | job | heartbeat
    workspace: Optional[str]
    full_access: bool
    timezone: str
    files: list[dict] = field(default_factory = list)
    job_slug: Optional[str] = None
    job_done: Optional[dict] = None
    refused_images: set = field(default_factory = set)
    default_timeout_s: int = 900
    wake: Optional[Callable[[], None]] = None
    status: Optional[Callable[[], str]] = None
    heartbeat_on: Optional[Callable[[], str]] = None


# Set by the claw around its own completion request only. Tasks and tool threads copy the context
# they start in, so the request's tool selection and its tool calls see it; no request field can.
_current: contextvars.ContextVar[Optional[ClawContext]] = contextvars.ContextVar(
    "unsloth_claw_context", default = None
)


def activate(context: Optional[ClawContext]) -> contextvars.Token:
    return _current.set(context)


def deactivate(token: contextvars.Token) -> None:
    _current.reset(token)


def current() -> Optional[ClawContext]:
    return _current.get()


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


SEND_FILE = _fn(
    "send_file",
    "Send a file from the workspace to the owner's phone with your reply. Images arrive as photos, "
    "GIFs as animations, MP4s as videos, other files as documents. Save the file first.",
    {
        "path": {
            "type": "string",
            "description": "Path relative to the workspace, e.g. out/plot.png",
        },
        "caption": {"type": "string", "description": "Optional short caption"},
    },
    ["path"],
)
REMEMBER = _fn(
    "remember",
    "Save one durable fact or standing preference about the owner or their projects to long-term "
    "memory (MEMORY.md, shown in every chat), as one short sentence. Use it when the owner asks you "
    "to remember something or states a lasting preference. To correct or drop an outdated line, "
    "pass `replaces` with text from that line; an empty `fact` removes it.",
    {
        "fact": {"type": "string"},
        "replaces": {"type": "string", "description": "Text from the one line this fact replaces"},
    },
    ["fact"],
)
JOB = _fn(
    "job",
    "Manage the owner's scheduled jobs: tasks that run on their own and report to the owner. Use "
    "this for reminders and anything recurring. Never use cron or sleep.",
    {
        "action": {
            "type": "string",
            "enum": ["list", "add", "update", "pause", "resume", "delete", "run"],
        },
        "name": {
            "type": "string",
            "description": "Short job name, e.g. morning-news. Not needed for list.",
        },
        "schedule": {
            "type": "string",
            "description": "For add/update, e.g. 'daily 09:00', 'every 30m', 'every 2h', "
            "'weekdays 08:30', 'mon,thu 18:00', 'monthly 1 09:00', 'once 2026-12-24 18:00', "
            "'in 20m'. Times are the owner's local time.",
        },
        "goal": {
            "type": "string",
            "description": "For add: what every run must do, including when to notify the owner.",
        },
        "focus": {"type": "string", "description": "For update: the job's new current focus."},
        "deliver": {
            "type": "string",
            "enum": ["on_finding", "always", "never"],
            "description": "When a run's message reaches the owner. Default on_finding.",
        },
    },
    ["action"],
)
JOB_DONE = _fn(
    "job_done",
    "Call exactly once at the end of this run.",
    {
        "notify": {
            "type": "boolean",
            "description": "true only if the owner should get the message now",
        },
        "message": {"type": "string", "description": "What the owner receives when notify is true"},
        "state": {
            "type": "string",
            "description": "Full new contents of the job's state file: what changed, what is "
            "running and how to check it, what to do next",
        },
    },
    ["notify", "message"],
)
HEARTBEAT = _fn(
    "heartbeat",
    "Manage periodic heartbeat checks: add a task to check every heartbeat, mark one done, or list them.",
    {
        "action": {"type": "string", "enum": ["add", "done", "list"]},
        "task": {"type": "string", "description": "The task text, or a few words of it for done"},
    },
    ["action"],
)
CLAW_STATUS = _fn(
    "claw_status",
    "Show the assistant's own status: model, jobs, heartbeat, workspace and access mode.",
    {},
    [],
)

TOOL_NAMES = frozenset({"send_file", "remember", "job", "job_done", "heartbeat", "claw_status"})


def offered() -> Optional[list[dict]]:
    """Tools for the claw request being served, or None for any other request."""
    context = current()
    if context is None:
        return None
    if context.kind == "chat":
        return [SEND_FILE, REMEMBER, JOB, HEARTBEAT, CLAW_STATUS]
    if context.kind == "heartbeat":
        return [SEND_FILE, JOB_DONE, HEARTBEAT]
    return [SEND_FILE, JOB_DONE]


def execute(name: str, arguments: dict) -> Optional[str]:
    """Run a claw tool; None when `name` is not a claw tool or this is not a claw request."""
    if name not in TOOL_NAMES:
        return None
    context = current()
    if context is None:
        return None
    allowed = {tool["function"]["name"] for tool in offered() or []}
    if name not in allowed:
        return f"Error: {name} is not available here."
    args = arguments if isinstance(arguments, dict) else {}
    try:
        if name == "send_file":
            return _send_file(context, args)
        if name == "remember":
            return _remember(args)
        if name == "job":
            from core.claw import jobs
            return jobs.manage(
                args,
                context.timezone,
                default_timeout_s = context.default_timeout_s,
                wake = context.wake,
            )
        if name == "job_done":
            return _job_done(context, args)
        if name == "heartbeat":
            return _heartbeat(context, args)
        if name == "claw_status":
            return context.status() if context.status else "Status is unavailable."
    except Exception as exc:
        logger.exception("claw tool %s failed", name)
        return f"Error: {name} failed: {exc}"
    return None


# --- send_file ---------------------------------------------------------------------------------


def _first(args: dict, *names: str) -> Any:
    for key in names:
        value = args.get(key)
        if value not in (None, "", []):
            return value
    return None


def _resolve(context: ClawContext, raw: str) -> tuple[Optional[Path], str]:
    workspace = Path(context.workspace).resolve() if context.workspace else None
    raw = raw.strip().strip("'\"")
    if raw.startswith("sandbox:/"):
        raw = raw[len("sandbox:/") :]
    path = Path(os.path.expanduser(raw))
    if not path.is_absolute():
        if workspace is None:
            return None, "Error: no workspace is available."
        path = workspace / path
    try:
        real = path.resolve(strict = True)
    except (OSError, RuntimeError):
        hint = f" Files in the workspace: {', '.join(_listing(workspace))}." if workspace else ""
        return None, f"Error: {raw} does not exist.{hint}"
    inside = workspace is not None and (real == workspace or workspace in real.parents)
    if not inside and not context.full_access:
        return None, (
            f"Error: {raw} is outside the workspace. Copy it into the workspace first "
            f"(for example: cp '{raw}' out/) and call send_file with the new path."
        )
    if not real.is_file():
        return None, f"Error: {raw} is not a file."
    return path, ""


def _stage(context: ClawContext, path: Path) -> Path:
    """A private copy of exactly the file that passed the checks, made from one open handle that
    refuses a symlink and is checked against the workspace (Studio's open-in-app staging). The
    upload reads this copy, so swapping the workspace file afterwards changes nothing."""
    from utils.paths.path_utils import _stage_for_open

    root = None if context.full_access or not context.workspace else Path(context.workspace)
    return _stage_for_open(path, root)


def _listing(workspace: Optional[Path], limit: int = 12) -> list[str]:
    if workspace is None or not workspace.is_dir():
        return []
    found = []
    for base, dirs, files in os.walk(workspace):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if name.startswith("."):
                continue
            found.append(os.path.relpath(os.path.join(base, name), workspace))
            if len(found) >= limit:
                return found
    return found


def _flat_colour(path: Path) -> Optional[str]:
    """'#rrggbb' when an image is a single colour, else None."""
    try:
        from PIL import Image
        with Image.open(path) as image:
            image.thumbnail((256, 256))
            rgb = image.convert("RGB")
            extrema = rgb.getextrema()
            if all(high - low < 3 for low, high in extrema):
                r, g, b = (low for low, _ in extrema)
                return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:
        return None
    return None


def _size_error(raw: Any, size: int) -> Optional[str]:
    if size == 0:
        return f"Error: {raw} is empty."
    if size > MAX_SEND_BYTES:
        return f"Error: {raw} is {size // (1024 * 1024)} MB; Telegram accepts at most 50 MB. Compress or split it."
    return None


def _send_file(context: ClawContext, args: dict) -> str:
    raw = _first(args, "path", "file", "filename", "file_path", "media", "image")
    if isinstance(raw, list):
        results = [
            _send_file(context, {**args, "path": item, "file": None, "media": None}) for item in raw
        ]
        return "\n".join(results)
    if not raw:
        return "Error: path is required, e.g. out/plot.png."
    caption = str(_first(args, "caption", "message", "text") or "").strip()
    path, error = _resolve(context, str(raw))
    if path is None:
        return error
    size_error = _size_error(raw, path.stat().st_size)
    if size_error:
        return size_error  # before copying anything
    try:
        path = _stage(context, path)
    except (FileNotFoundError, OSError):
        return f"Error: {raw} could not be read as a regular file inside the workspace."
    size = path.stat().st_size
    size_error = _size_error(raw, size)
    if size_error:
        path.unlink(missing_ok = True)  # it changed after the first check
        return size_error
    if path.suffix.lower() in PHOTO_EXTS and str(raw) not in context.refused_images:
        colour = _flat_colour(path)
        if colour:
            context.refused_images.add(str(raw))
            return (
                f"Not sent: {raw} is a single flat colour ({colour}), which usually means the "
                "render failed. Check it (view_image if available) and fix it. Call send_file again "
                "with the same path to send it anyway."
            )
    if any(item.get("source") == str(raw) for item in context.files):
        return f"Already queued: {raw}."
    if len(context.files) >= 10:
        return "Error: at most 10 files per reply."
    context.files.append({"path": str(path), "caption": caption, "source": str(raw)})
    kind = (
        "photo"
        if path.suffix.lower() in PHOTO_EXTS
        else "animation"
        if path.suffix.lower() == ".gif"
        else "video"
        if path.suffix.lower() in (".mp4", ".mov", ".webm")
        else "document"
    )
    when = (
        "with your reply"
        if context.kind == "chat"
        else "with this run's message if it is delivered"
    )
    return f"Queued {raw} ({kind}, {max(1, size // 1024)} KB); it will be sent {when}."


# --- memory, job_done, heartbeat ---------------------------------------------------------------


def _remember(args: dict) -> str:
    from core.claw import workspace

    fact = str(_first(args, "fact", "text", "memory", "content", "note") or "").strip()
    replaces = str(args.get("replaces") or "").strip()
    if not fact and not replaces:
        return "Error: fact is required."
    if len(fact) > 500:
        return "Error: keep a memory under 500 characters; save one fact per call."
    return {
        "added": "Saved to memory.",
        "known": "Already in memory.",
        "replaced": "Replaced in memory.",
        "removed": "Removed from memory.",
        "missing": "Error: not exactly one line of MEMORY.md contains `replaces`; quote more of it.",
        "full": f"Not saved: MEMORY.md is full ({workspace.MEMORY_CAP // 1024} KB). Replace or "
        "remove an outdated line with `replaces`, or ask the owner what can go.",
    }[workspace.remember(fact, replaces)]


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "yes", "1", "y", "on")


def _job_done(context: ClawContext, args: dict) -> str:
    notify = _bool(args.get("notify", False))
    message = str(_first(args, "message", "report", "text", "summary") or "").strip()
    state = _first(args, "state", "notes", "progress")
    if notify and not message:
        return "Error: message is required when notify is true."
    if context.job_done is not None:
        return "job_done was already called for this run. Stop now."
    context.job_done = {"notify": notify, "message": message, "state": state}
    if state is not None and context.job_slug:
        from core.claw import workspace
        workspace.write_job_state(context.job_slug, str(state))
    return "Recorded. The run is complete; do not call more tools."


def _heartbeat(context: ClawContext, args: dict) -> str:
    from core.claw import workspace

    action = str(args.get("action") or "list").strip().lower()
    task = str(_first(args, "task", "text", "item", "name") or "")
    if action in ("add", "create", "new"):
        if context.kind != "chat":
            return "Error: tasks can only be added from the chat."
        result = workspace.heartbeat_add(task)
        if context.heartbeat_on and not result.startswith("Error"):
            result += " " + context.heartbeat_on()
        return result
    if action in ("done", "complete", "finish", "remove"):
        return workspace.heartbeat_done(task)
    tasks = workspace.heartbeat_tasks()
    if not tasks:
        return "No active heartbeat tasks."
    return "\n".join(f"{i + 1}. {t}" for i, t in enumerate(tasks))
