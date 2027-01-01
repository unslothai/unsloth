# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextvars
import json
import mimetypes
import os
import re
import shutil
import stat
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from loggers import get_logger

logger = get_logger(__name__)

PHOTO_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_SEND_BYTES = 50 * 1024 * 1024
SENT_DIR = "sent"
MAX_SEEN = 400
MAX_SEEN_CHARS = 200_000
MAX_OUTSIDE = 60
MAX_OUTSIDE_CHARS = 50_000
OUTSIDE_TOOLS = ("web_search", "browser_", "mcp__")
# Letters and digits in a row that a note shares with a page: longer than a name, an address or a time.
COPIED_CHARS = 32
OLD_VALUE_ADVICE = (
    "This edit was held back once to check. If the owner only asked something, leave the file as it is "
    "and answer from it. If they asked to change it back, or you just found out that it is so again, "
    "call edit_file again with the same edit: it will go through."
)


@dataclass
class ClawContext:
    kind: str
    workspace: Optional[str]
    full_access: bool
    timezone: str
    files: list[dict] = field(default_factory = list)
    job_slug: Optional[str] = None
    job_id: Optional[str] = None
    job_done: Optional[dict] = None
    refused_images: set = field(default_factory = set)
    default_timeout_s: int = 0
    wake: Optional[Callable[[], None]] = None
    stop_job: Optional[Callable[[str], str]] = None
    status: Optional[Callable[[], str]] = None
    heartbeat_on: Optional[Callable[[], str]] = None
    mcp: tuple[str, ...] = ()
    thread_id: Optional[str] = None
    knowledge: Optional[str] = None
    run_async: Optional[Callable[[Any, float], Any]] = None
    # Whether a change of a rule file needs a yes, and the question about one that is done already.
    rules_ask: Callable[[], bool] = lambda: False
    ask_rules: Optional[Callable[[str, str, str], bool]] = None
    web: bool = True
    research: Optional[Callable[[str], str]] = None
    loaded_model: Optional[Callable[[], Optional[str]]] = None
    left_out: frozenset = frozenset()
    missing: tuple[str, ...] = ()
    tool_tokens: int = 0
    said: str = ""
    turn: str = field(default_factory = lambda: uuid.uuid4().hex)
    # Edits that put an old value back, refused once in this turn: the same edit again is meant.
    old_values: set[str] = field(default_factory = set)
    # What the owner set the job to do, as it was when the run began.
    orders: str = ""
    # Calls the owner said no to since their last message, or in this run of a job.
    declined: set[str] = field(default_factory = set)
    # The texts of the files that the agent may change without a yes: as shown in the prompt, and as they are.
    notes: tuple[str, ...] = ()
    memory_before: str = ""
    memory_shown: str = ""
    live: Any = None
    find_model: Optional[Callable[[str], Optional[str]]] = None
    seen: list[str] = field(default_factory = list)
    outside: list[str] = field(default_factory = list)
    # Full access was taken back after this turn started with it.
    lowered: Callable[[], bool] = lambda: False

    def saw(self, text: Any) -> None:
        if isinstance(text, str) and "://" in text:
            self.seen.append(text[:MAX_SEEN_CHARS])
            del self.seen[:-MAX_SEEN]

    def brought_in(self, tool: Any, text: Any) -> None:
        if str(tool).startswith(OUTSIDE_TOOLS) and isinstance(text, str):
            self.outside.append(_letters(text[:MAX_OUTSIDE_CHARS]))
            del self.outside[:-MAX_OUTSIDE]

    def copies_outside(self, text: str) -> bool:
        """Whether the text repeats a passage of a page or a mail: not one the owner wrote or a file holds."""
        if not self.outside:
            return False
        from core.claw import workspace

        known = _letters("\n".join([self.said, *workspace.shown_files().values()]))
        half = COPIED_CHARS // 2
        for line in map(_letters, text.splitlines()):
            # A copied passage holds at least one whole block of half its least length.
            blocks = [line[at : at + half] for at in range(0, len(line) - half + 1, half)]
            if not any(block in page for block in blocks for page in self.outside):
                continue
            for at in range(len(line) - COPIED_CHARS + 1):
                piece = line[at : at + COPIED_CHARS]
                if piece not in known and any(piece in page for page in self.outside):
                    return True
        return False

    def knows_url(self, url: str) -> bool:
        wanted = re.compile(re.escape(url.rstrip("/")) + r"/?(?![\w%&=?#/.-]*[\w%&=?#/-])")
        return any(wanted.search(text) for text in self.seen)


def _letters(text: str) -> str:
    return "".join(re.findall(r"[^\W_]+", text.lower()))


# Set around the claw's own completion only; tasks and tool threads inherit it, no request field can.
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
    "GIFs as animations, MP4s as videos, MP3 and M4A files as audio, OGG and Opus files as "
    "voice notes, other files as documents. Save the file first.",
    {
        "path": {
            "type": "string",
            "description": "Path relative to the workspace, e.g. out/plot.png",
        },
        "caption": {"type": "string", "description": "Optional short caption"},
    },
    ["path"],
)
JOB = _fn(
    "job",
    "Manage the owner's scheduled jobs: tasks that run on their own and report to the owner. Use "
    "this for reminders and anything recurring. Never use cron or sleep.",
    {
        "action": {
            "type": "string",
            "enum": ["list", "add", "update", "pause", "resume", "delete", "run", "stop"],
            "description": "stop ends only the run going now; pause ends future runs.",
        },
        "name": {
            "type": "string",
            "description": "Short job name, e.g. morning-news. Not needed for list.",
        },
        "schedule": {
            "type": "string",
            "description": "For add/update, e.g. 'daily 09:00', 'every 30m', 'every 2h', "
            "'weekdays 08:30', 'mon,thu 18:00', 'monthly 1 09:00', 'once 2026-12-24 18:00', "
            "'in 20m', 'every 2h between 09:00 and 17:00 on weekdays', 'every 2 weeks on mon 09:00', "
            "'daily 09:00 until 2026-12-31'. Times are the owner's local time.",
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
        "max_minutes": {
            "type": "integer",
            "description": "For add/update: how long one run may take before it is stopped, "
            "1 to 120 minutes, or 0 for no limit. Leave it out to use the owner's default; "
            "set it only when the owner asks.",
        },
        "model": {
            "type": "string",
            "description": "Only if the owner names one: the model for this job, or 'same'.",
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

SEARCH_PAST_CONVERSATIONS = _fn(
    "search_past_conversations",
    "Search and read all your earlier conversations with the owner (from the Agent window and "
    "Telegram, with the job reports delivered in them); they are not in your context. Use it "
    "when the owner refers to something from before this conversation: a decision, a name, a "
    'number, a file, "where did we leave X".\n'
    '- query: a few keywords, e.g. "invoice script error". Returns the best matching '
    "conversations with their id, date and matching messages.\n"
    "- id: a conversation id from a result, to read that conversation (with query: only its "
    "matching parts).\n"
    "- No arguments: lists the most recent conversations.",
    {
        "query": {"type": "string", "description": "Keywords to search for"},
        "id": {"type": "string", "description": "A conversation id from a result, to read it"},
    },
    [],
)

STUDIO = _fn(
    "studio",
    "Unsloth on this computer: the owner's model training, models, hardware and creations.\n"
    "- training: progress, loss and time left of the run going now, and how earlier runs ended.\n"
    "- stop_training: stop the run going now and save it, only when the owner asked for it.\n"
    "- models: the chat model loaded now and the models downloaded here.\n"
    "- system: GPU, memory and disk use now.\n"
    "- library: pictures, videos, audio and fine-tuned models made in Unsloth, newest first "
    "(query filters by words).\n"
    "- get_file: copy a picture, video or audio from library into the workspace by its id.",
    {
        "action": {
            "type": "string",
            "enum": ["training", "stop_training", "models", "system", "library", "get_file"],
        },
        "query": {"type": "string", "description": "For library: words to look for"},
        "id": {"type": "string", "description": "For get_file: an id from library"},
    },
    ["action"],
)
START_RESEARCH = _fn(
    "start_research",
    "Start Deep Research in Unsloth: many searches over several minutes, then a long report "
    "with sources, sent to the owner on its own when it is ready. Use it when the owner asks for "
    "research, a report or a thorough comparison; for a quick fact use web_search.",
    {
        "question": {
            "type": "string",
            "description": "The whole request in a few self-contained sentences: topics, scope, "
            "and what the report should cover.",
        }
    },
    ["question"],
)

TOOL_NAMES = frozenset(
    {
        "send_file",
        "job",
        "job_done",
        "heartbeat",
        "claw_status",
        "search_past_conversations",
        "studio",
        "start_research",
    }
)


def offered() -> Optional[list[dict]]:
    context = current()
    if context is None:
        return None
    return [tool for tool in own_tools(context) if tool["function"]["name"] not in context.left_out]


def own_tools(context: ClawContext) -> list[dict]:
    if context.kind == "chat":
        return [
            SEND_FILE,
            JOB,
            HEARTBEAT,
            CLAW_STATUS,
            SEARCH_PAST_CONVERSATIONS,
            STUDIO,
            *([START_RESEARCH] if context.web else []),
        ]
    if context.kind == "heartbeat":
        return [SEND_FILE, JOB_DONE, HEARTBEAT, STUDIO]
    return [SEND_FILE, JOB_DONE, STUDIO]


def execute(name: str, arguments: dict) -> Optional[str]:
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
        if name == "job":
            from core.claw import jobs
            return jobs.manage(
                args,
                context.timezone,
                default_timeout_s = context.default_timeout_s,
                wake = context.wake,
                stop = context.stop_job,
                find_model = context.find_model,
            )
        if name == "job_done":
            return _job_done(context, args)
        if name == "heartbeat":
            return _heartbeat(context, args)
        if name == "claw_status":
            return context.status() if context.status else "Status is unavailable."
        if name == "search_past_conversations":
            return _search_past_conversations(context, args)
        if name == "studio":
            from core.claw import studio_tools
            return studio_tools.run(context, args)
        if name == "start_research":
            question = str(_first(args, "question", "query", "topic") or "")
            return context.research(question) if context.research else "Research is unavailable."
    except Exception as exc:
        logger.exception("claw tool %s failed", name)
        return f"Error: {name} failed: {exc}"
    return None


def before_edit(arguments: Any) -> Any:
    if current() is None or not isinstance(arguments, dict):
        return arguments
    from core.claw import workspace

    path = arguments.get("path")
    if not isinstance(path, str):
        return arguments
    edits = arguments.get("edits")
    path = workspace.file_with(workspace.memory_path(path), edits)
    edits = {"edits": workspace.without_repeats(path, edits)} if edits else {}
    return {**arguments, "path": path, **edits}


def refused_edit(arguments: Any) -> str:
    context = current()
    if context is None or not isinstance(arguments, dict):
        return ""
    from core.claw import workspace

    path, edits = str(arguments.get("path") or ""), arguments.get("edits")
    try:
        context.memory_before = workspace.memory_text(path)
        # What a job watches may go back to an earlier value.
        old = context.kind == "chat" and workspace.old_value(
            path, edits, context.said, context.turn
        )
        if not old or old in context.old_values:
            return ""
        context.old_values.add(old)
        return f"Error: nothing was changed. {old} {OLD_VALUE_ADVICE}{workspace.text_now(path)}"
    except Exception:
        logger.exception("claw: could not check an edit of the memory")
        return ""


def after_edit(arguments: Any, result: str) -> str:
    if current() is None or not isinstance(arguments, dict):
        return result
    missed = result.startswith("Error: ") and (
        "was not found in" in result or "already exists" in result
    )
    if not missed and not result.startswith("Edited "):
        return result
    from core.claw import workspace

    note = workspace.text_now if missed else workspace.edit_note
    path = str(arguments.get("path") or "")
    try:
        if not missed:
            context = current()
            after = workspace.memory_text(path)
            workspace.note_replaced(context.memory_before, after, context.turn)
        return result + note(path)
    except Exception:
        logger.exception("claw: could not check the edited file's size")
        return result


def after_search(arguments: Any, result: str) -> str:
    """Told only "nothing", a model tells the owner they never said it: look further back."""
    if not result.startswith("No earlier turns of this conversation"):
        return result
    query = str((arguments if isinstance(arguments, dict) else {}).get("query") or "").strip()
    found = execute("search_past_conversations", {"query": query}) if query else None
    if not found or found.startswith("Error"):
        return result
    return f"Nothing in this conversation. {found}"


def search_words(query: str) -> str:
    if current() is None:
        return query
    from core.claw import prompt
    return prompt.asked(query)


def own_notes() -> list[dict]:
    """The agent's own notes as given text: a page may have made it save a call there."""
    context = current()
    return [{"role": "user", "content": text} for text in context.notes] if context else []


def own_call(names, arguments: Any) -> bool:
    """A call that stands in a job's order, or that an earlier run of the job made and noted: no quote."""
    context = current()
    if context is None or not context.job_slug:
        return False
    from core.inference.quoted_calls import is_quoted_call, ran_before

    if is_quoted_call(names, arguments, [{"role": "user", "content": context.orders}]):
        return True
    return any(ran_before(names, arguments, run) for run in _earlier_runs(context))


def _earlier_runs(context: ClawContext):
    from core.claw import prompt, store
    from storage import studio_db

    job = store.get_job(context.job_slug)
    for run in store.recent_runs(job["id"]) if job else []:
        thread_id = run.get("threadId")
        if not thread_id or thread_id == context.thread_id:
            continue
        for message in studio_db.list_chat_messages(thread_id):
            if message.get("role") == "assistant":
                yield prompt._assistant_messages(message.get("content"), [0])


def owner_question(messages: list[dict]) -> list[dict]:
    """The newest message without the reports and notes put before it; not the agent's chat: unchanged."""
    if current() is None:
        return messages
    from core.inference.tools import _last_user_text

    return [{"role": "user", "content": search_words(_last_user_text(messages))}]


def owner_text(text: str) -> str:
    """Without the reports and notes put before the owner's words: a record of the chat quotes the owner."""
    if current() is None:
        return text
    from core.claw import prompt

    said = prompt._PREFIX_LINE.search(text)
    return text[said.start() :] if said else text


def after_media(result: str) -> str:
    context = current()
    if context is None or "\n__FILES__:" not in result:
        return result
    head, _, rest = result.partition("\n__FILES__:")
    try:
        saved = json.loads(rest.split("\n", 1)[0])
        notes = [_send_file(context, {"path": item["name"]}) for item in saved]
    except Exception:
        logger.exception("claw: could not attach a generated file")
        return result
    sent = all(note.startswith("Queued ") for note in notes)
    note = "It goes to the owner with your reply; do not send it again." if sent else notes[0]
    return f"{head}\n{note}\n__FILES__:{rest}"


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
    if not inside and (not context.full_access or context.lowered()):
        return None, (
            f"Error: {raw} is outside the workspace. Copy it into the workspace first "
            f"(for example: cp '{raw}' out/) and call send_file with the new path."
        )
    if not real.is_file():
        return None, f"Error: {raw} is not a file."
    return path, ""


def _stage(context: ClawContext, path: Path) -> Path:
    root = None if context.full_access or not context.workspace else Path(context.workspace)
    return _keep_copy(path, root)


def _keep_copy(path: Path, root: Optional[Path]) -> Path:
    import uuid

    from core.claw import config as claw_config
    from utils.paths.path_utils import _stage_for_open

    staged = _stage_for_open(path, root)
    folder = claw_config.claw_home() / SENT_DIR / uuid.uuid4().hex
    folder.mkdir(parents = True)
    target = folder / staged.name
    shutil.copyfile(staged, target)
    return target


def stage_received(workspace: Optional[str], relative: str) -> Optional[Path]:
    if not workspace:
        return None
    try:
        return _keep_copy(Path(workspace) / relative, Path(workspace))
    except (FileNotFoundError, OSError):
        return None


def made_files(limit: int = 200) -> list[dict]:
    from core.claw import workspace
    from routes.inference import _sandbox_listing_names

    root = workspace.workspace_dir()
    if not root or not os.path.isdir(root):
        return []
    found = []
    for relative in _sandbox_listing_names(os.path.realpath(root)):
        name = os.path.basename(relative)
        if any(part.startswith(".") for part in relative.split("/")):
            continue
        if not workspace.made_by_agent(relative):
            continue
        try:
            info = os.lstat(os.path.join(root, relative))
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode):
            mime = mimetypes.guess_type(name)[0] or ""
            row = {"name": name, "path": relative, "size": info.st_size, "mime": mime}
            found.append({**row, "at": int(info.st_mtime * 1000)})
    return sorted(found, key = lambda row: -row["at"])[:limit]


def _keep_outside_file(context: ClawContext, path: Path, staged: Path) -> None:
    from core.claw import workspace

    if not context.workspace:
        return
    if path.resolve().is_relative_to(Path(context.workspace).resolve()):
        return
    relative = f"out/{staged.name}"
    try:
        data = staged.read_bytes()
        try:
            if workspace.read_file(relative, len(data)) == data:
                return
        except OSError:
            pass
        workspace.write_new_file(relative, data)
    except OSError:
        logger.warning("claw: could not keep a copy of %s", staged.name, exc_info = True)


def _listing(workspace: Optional[Path], limit: int = 12) -> list[str]:
    if workspace is None or not workspace.is_dir():
        return []
    found = []
    for base, dirs, files in os.walk(workspace):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for name in files:
            if name.startswith("."):
                continue
            found.append(Path(base, name).relative_to(workspace).as_posix())
            if len(found) >= limit:
                return found
    return found


def _flat_colour(path: Path) -> Optional[str]:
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


def _named_file(args: dict) -> Any:
    return _first(args, "path", "file", "filename", "file_path", "media", "image")


def sends_private_file(args: dict, workspace: Optional[str]) -> bool:
    """Whether send_file would send a key, a password file or the like: reading one in the terminal asks too."""
    from core.inference.tools import _references_sensitive_path

    raw = _named_file(args)
    for item in raw if isinstance(raw, list) else [raw]:
        text = str(item or "").strip().strip("'\"").removeprefix("sandbox:/")
        real = Path(os.path.realpath(os.path.join(workspace or "", os.path.expanduser(text))))
        # What is in the workspace, the agent can read anyway.
        inside = workspace and real.is_relative_to(os.path.realpath(workspace))
        if text and not inside and _references_sensitive_path(str(real)):
            return True
    return False


def _send_file(context: ClawContext, args: dict) -> str:
    from core.inference.tools import _STUDIO_CREDENTIAL_BLOCKED, _references_studio_credential

    raw = _named_file(args)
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
    # As in edit_file: also where a link leads, and whatever the access mode.
    if any(_references_studio_credential(str(name)) for name in (raw, path, path.resolve())):
        return _STUDIO_CREDENTIAL_BLOCKED
    size_error = _size_error(raw, path.stat().st_size)
    if size_error:
        return size_error
    original = path
    try:
        path = _stage(context, path)
    except (FileNotFoundError, OSError):
        return f"Error: {raw} could not be read as a regular file inside the workspace."
    size = path.stat().st_size
    size_error = _size_error(raw, size)
    if size_error:
        shutil.rmtree(path.parent, ignore_errors = True)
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
    _keep_outside_file(context, original, path)
    context.files.append(
        {
            "path": str(path),
            "caption": caption,
            "source": str(raw),
            "id": path.parent.name,
            "name": path.name,
            "mime": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            "size": size,
        }
    )
    kind = (
        "photo"
        if path.suffix.lower() in PHOTO_EXTS
        else "animation"
        if path.suffix.lower() == ".gif"
        else "video"
        if path.suffix.lower() == ".mp4"
        else "audio"
        if path.suffix.lower() in (".mp3", ".m4a")
        else "voice note"
        if path.suffix.lower() in (".ogg", ".opus")
        else "document"
    )
    when = (
        "with your reply"
        if context.kind == "chat"
        else "with this run's message if it is delivered"
    )
    return f"Queued {raw} ({kind}, {max(1, size // 1024)} KB); it will be sent {when}."


def _search_past_conversations(context: ClawContext, args: dict) -> str:
    from core.claw import history

    conversation = _first(args, "id", "conversation", "conversation_id")
    query = str(_first(args, "query", "q", "keywords", "search") or "").strip()
    if conversation:
        return history.read(str(conversation), context.thread_id, context.timezone, query)
    if query:
        found = history.search(query, context.thread_id, context.timezone)
        return "\n\n".join(part for part in (_hidden_memory(context, query), found) if part)
    return history.listing(context.thread_id, context.timezone)


def _hidden_memory(context: ClawContext, query: str) -> str:
    from core.claw import history, workspace
    lines = workspace.hidden_lines(context.memory_shown, history._words(query))
    return "In your memory files, not shown above:\n" + "\n".join(lines) if lines else ""


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "yes", "1", "y", "on")


def job_report(args: dict) -> dict:
    """What a job_done call says."""
    message = str(_first(args, "message", "report", "text", "summary") or "").strip()
    state = _first(args, "state", "notes", "progress")
    return {"notify": _bool(args.get("notify", False)), "message": message, "state": state}


def _job_done(context: ClawContext, args: dict) -> str:
    report = job_report(args)
    notify, message, state = report["notify"], report["message"], report["state"]
    if notify and not message:
        return "Error: message is required when notify is true."
    if context.job_done is not None:
        return "job_done was already called for this run. Stop now."
    context.job_done = report
    if state is not None and context.job_slug:
        from core.claw import jobs
        try:
            jobs.save_state({"slug": context.job_slug, "id": context.job_id}, str(state))
        except OSError:
            logger.exception("claw: could not save the state of %s", context.job_slug)
            return "Recorded, but the state could not be saved: the next run sees the earlier one."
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
    return "\n".join(f"- {t}" for t in tasks)
