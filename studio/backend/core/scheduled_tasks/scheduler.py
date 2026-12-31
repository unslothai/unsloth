# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Runs scheduled tasks while Studio is up: one loop, one run at a time, each saved as a chat."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import threading
import time
import uuid
import weakref
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from starlette.requests import Request

from core.characters.prompt import ChatPrompt, ChatTurn, character_prompt, plain_prompt
from core.inference.message_content import with_attachments
from core.inference.sse_control_frames import delta_reasoning_text
from core.inference.usage_cap import TokenLimitReached
from core.scheduled_tasks.schedule import next_run_after, parse_schedule, resolve_timezone
from core.training.account_jobs import job_accounts
from loggers import get_logger
from models.providers import custom_effort_levels
from storage import scheduled_tasks_db as db
from storage.api_usage_db import hour_cache_writes
from utils.account_context import AccountContext, arun_as, current_account_id, run_as
from utils.reasoning_levels import closest_effort, offered_levels

logger = get_logger(__name__)

# Longest sleep: asyncio's clock stops while a computer sleeps, so a run due meanwhile starts at most this late.
_POLL_SECONDS = 60.0
# Floor after a pass that claimed nothing, so an unclaimable due task cannot spin the loop.
_MIN_SLEEP_SECONDS = 1.0
_HEARTBEAT_SECONDS = 30.0
_STALE_RUN_MS = 2 * 60 * 1000
# Without progress, as Chat's background runs; total time is not capped.
_RUN_TIMEOUT_SECONDS = 20 * 60
_SECONDS_PER_MINUTE = 60
# Not `: keep-alive`: the routes also send it while generation is stalled.
_PROGRESS_MARKERS = (
    b": tool-heartbeat",
    b": prefill-progress",
    b": admission-wait",
    b": admission-done",
)
_CANCEL_GRACE_SECONDS = 10.0
_COMPUTER_AWAY_SECONDS = 300
# Chat's Code group (features/chat/api/chat-adapter.ts).
_CODE_TOOLS = ("python", "terminal", "edit_file", "view_image")
_STOP_GRACE_SECONDS = 5.0
_SETTLE_ATTEMPTS = 3
_SETTLE_RETRY_SECONDS = 1.0
_ERROR_TEXT_LIMIT = 500
# Studio counts as in use this long after its last inference request; a run then asks before swapping.
_AWAY_SECONDS = 5 * 60
_YIELD_SECONDS = 5 * 60
_YIELD_POLL_SECONDS = 2.0

_schedulers: "weakref.WeakSet[ScheduledTaskScheduler]" = weakref.WeakSet()


class RunFailed(Exception):
    """A run that ends without a chat. ``code`` is a reason the UI words itself."""

    def __init__(
        self,
        code: Optional[str] = None,
        message: Optional[str] = None,
    ):
        super().__init__(message or code or "failed")
        self.code = code
        self.message = message


@dataclass
class Answer:
    content: str
    reasoning: str
    model: Optional[str]
    # What Chat selects to continue the conversation; `model` is the reply's display name.
    checkpoint: Optional[str] = None
    gguf_variant: Optional[str] = None
    provider: Optional[dict] = None
    # The task chat's message the history ended on; the answer is saved under it.
    chat_parent_id: Optional[str] = None
    steps: list[dict] = field(default_factory = list)
    reasoning_durations: list[int] = field(default_factory = list)
    replay: dict = field(default_factory = dict)
    usage: Optional[dict] = None
    session_id: Optional[str] = None
    folder: int = 0


@dataclass
class _Swap:
    """A run that loads its task's model in place of what was loaded, put back afterwards."""

    previous: Optional[tuple]
    model: Optional[str] = None
    subject: Optional[str] = None
    timezone: str = "UTC"
    task_id: Optional[str] = None
    # llama_keepwarm.attended_stamp() at the swap: a different one later means someone came back.
    attended: Optional[float] = None
    # A Transformers or MLX model in the primary has no GGUF identity: it is loaded back by name.
    previous_model: Optional[str] = None
    previous_launch: Optional[dict] = None


@dataclass
class SwapHolder:
    """A swap left for the next run, so back-to-back runs on one model load it once."""

    pending: Optional[_Swap] = None


@dataclass
class _ActiveRun:
    account_id: str
    task_id: str
    run_id: str
    cancel_event: threading.Event


def cancel_account_runs(account_id: str) -> None:
    for scheduler in list(_schedulers):
        scheduler.cancel_account(account_id)


def retire_account_scheduled_tasks(account: AccountContext) -> None:
    cancel_account_runs(account.account_id)


def next_run_for(task: dict, after_ms: int) -> Optional[int]:
    return next_run_after(
        parse_schedule(task["schedule"]),
        task["timezone"],
        after_ms,
        anchor_ms = task.get("nextRunAt"),
    )


def _local_time(task: dict, now_ms: int) -> datetime:
    try:
        zone = resolve_timezone(task["timezone"])
    except ValueError:
        zone = timezone.utc
    return datetime.fromtimestamp(now_ms / 1000, tz = zone)


def system_prompt(task: dict, now_ms: int) -> str:
    local = _local_time(task, now_ms)
    when = f"{local:%A}, {local:%B} {local.day}, {local.year} at {local:%H:%M}"
    return (
        f"This is a scheduled task the user set up in Unsloth Studio, running on {when} "
        f"({task['timezone']}). The user is not watching this chat and will read your reply "
        "later, so complete the task directly and do not ask follow-up questions."
    )


_PROMPT_VARIABLE = re.compile(r"{{\s*([a-zA-Z_$][a-zA-Z0-9_$.-]*)\s*}}")


def _reject_json_constant(name: str) -> Any:
    # NaN and Infinity are not JSON to Chat's JSON.parse, which then drops the whole map.
    raise ValueError(name)


def _resolve_prompt_variables(prompt: str, variables_raw: Any, task: dict, now_ms: int) -> str:
    # Mirrors resolveSystemPromptVariables in chat-adapter.ts, using the task timezone.
    local = _local_time(task, now_ms)
    offset = local.strftime("%z")
    builtins = {
        "$date": f"{local:%Y-%m-%d}",
        "$time": f"{local:%H:%M:%S}",
        "$now": f"{local:%Y-%m-%dT%H:%M:%S}{offset[:3]}:{offset[3:]}",
    }
    try:
        custom = (
            json.loads(variables_raw, parse_constant = _reject_json_constant)
            if isinstance(variables_raw, str) and variables_raw.strip()
            else {}
        )
    except ValueError:
        custom = {}
    if not isinstance(custom, dict):
        custom = {}

    def replace(match: re.Match) -> str:
        key = match.group(1).strip()
        if key in builtins:
            return builtins[key]
        current: Any = custom
        parts = [part.strip() for part in key.split(".") if part.strip()]
        if not parts:
            return match.group(0)
        for part in parts:
            if not isinstance(current, dict) or part not in current:
                return match.group(0)
            current = current[part]
        if current is None:
            return ""
        if isinstance(current, str):
            return current
        return json.dumps(current, ensure_ascii = False, separators = (",", ":"))

    return _PROMPT_VARIABLE.sub(replace, prompt)


def _run_instructions(
    task: dict,
    now_ms: int,
    chat_settings: Optional[dict] = None,
    character_system: Optional[str] = None,
) -> str:
    from core.agents_md import agents_md_text
    from core.project_instructions import project_instructions_text
    from storage import studio_db
    from utils.device_sync_settings import get_client_preferences

    project = studio_db.get_chat_project(task["projectId"]) if task.get("projectId") else None
    agents_md = agents_md_text(project).strip()
    instructions = project_instructions_text(project)
    if "{{" in instructions:
        instructions = _resolve_prompt_variables(instructions, None, task, now_ms).strip()
    chat_settings = chat_settings or {}
    chat_prompt = chat_settings.get("systemPrompt")
    global_prompt = get_client_preferences().get("globalSystemPrompt")
    global_prompt = global_prompt if isinstance(global_prompt, dict) else {}
    global_text = global_prompt.get("systemPrompt")
    parts = [
        f"<agents_md>\n{agents_md}\n</agents_md>" if agents_md else "",
        f"<project_instructions>\n{instructions}\n</project_instructions>" if instructions else "",
        _resolve_prompt_variables(
            global_text if isinstance(global_text, str) else "",
            global_prompt.get("systemVariables"),
            task,
            now_ms,
        ).strip(),
        _resolve_prompt_variables(
            chat_prompt if isinstance(chat_prompt, str) else "",
            chat_settings.get("systemVariables"),
            task,
            now_ms,
        ).strip()
        if character_system is None
        else character_system,
        system_prompt(task, now_ms),
    ]
    return "\n\n".join(part for part in parts if part)


def _run_memory(task: dict) -> Optional[dict]:
    from core import chat_memory

    target = _target_chat(task)
    if target is not None:
        return chat_memory.thread_context(target["id"])
    if not chat_memory.enabled():
        return None
    project_id = _project_or_none(task.get("projectId"))
    mode = chat_memory.project_mode(project_id)
    return None if mode == "off" else {"projectId": project_id, "memoryMode": mode}


def _connection_memory_limit(config: dict, model: str) -> Optional[int]:
    # The budget Chat's apiCompactionRequestFields gives remembered facts.
    from routes.providers import cached_catalog_chat_context
    from storage import studio_db

    if studio_db.list_chat_settings().get("autoCompactEnabled") is False:
        return None
    window = cached_catalog_chat_context(config["provider_type"], model)
    percent = (config.get("auto_compact_percent_by_model") or {}).get(
        model, config.get("auto_compact_percent")
    )
    tokens = config.get("auto_compact_tokens")
    if percent is not None:
        threshold = max(1, window * percent // 100) if window else None
    elif tokens is not None:
        threshold = min(tokens, window) if window else tokens
    else:
        threshold = min(2_000_000, int(window * 0.75)) if window else None
    requested = threshold or window
    return min(requested, window) if window and requested else requested


# Each serves whatever its owner put on it, so nothing here says which of its models read pictures.
_SELF_HOSTED_PROVIDERS = frozenset(
    {"custom", "lemonade", "llama_cpp", "ollama", "unsloth_studio", "vllm"}
)


def _connection_reads_pictures(config: dict, model: str) -> bool:
    from core.inference.providers import get_provider_info
    from routes.inference import _external_takes_mcp_images
    from routes.providers import cached_catalog_model_inputs

    provider_type = config["provider_type"]
    if provider_type == "openai_codex":
        return "image" in (cached_catalog_model_inputs("openai", model) or ())
    info = get_provider_info(provider_type) or {}
    if provider_type in _SELF_HOSTED_PROVIDERS or not _external_takes_mcp_images(
        provider_type, bool(info.get("supports_vision")), model, info
    ):
        return False
    if model in (info.get("model_capabilities") or {}):
        return True
    inputs = cached_catalog_model_inputs(provider_type, model)
    return inputs is None or "image" in inputs


_CHAT_SAMPLING_FIELDS = {
    "temperature": "temperature",
    "topP": "top_p",
    "topK": "top_k",
    "minP": "min_p",
    "repetitionPenalty": "repetition_penalty",
    "presencePenalty": "presence_penalty",
    "seed": "seed",
}


def _chat_setting_readable(key: str, value: Any) -> bool:
    if key in ("systemPrompt", "systemVariables"):
        return isinstance(value, str)
    if key not in _CHAT_SAMPLING_FIELDS and key != "maxTokens":
        return False
    if key == "seed":
        return value is None or (isinstance(value, int) and not isinstance(value, bool))
    return isinstance(value, (int, float)) and not isinstance(value, bool)


_PATH_WITH_QUANT = re.compile(r"^(.*[\\/].*):([\w.-]+)$")


def _without_quant(model: str) -> str:
    from core.inference.model_identity import is_local, split_variant
    if is_local(model):
        match = _PATH_WITH_QUANT.match(model)
        return match.group(1) if match else model
    return split_variant(model)[0]


def _remembered_model_entry(by_model: Any, model: Optional[str]) -> Any:
    if not isinstance(by_model, dict) or not model:
        return None
    if model in by_model:
        return by_model[model]
    return by_model.get(_without_quant(model))


def _chat_settings(task: dict, model: Optional[str]) -> dict:
    from storage import studio_db

    thread = _target_chat(task)
    if thread is None:
        return {}
    saved = studio_db.list_chat_settings()
    defaults = saved.get("inferenceParams")
    sources = [defaults if isinstance(defaults, dict) else {}]
    if saved.get("rememberParamsPerModel") is not False:
        # Per model, unedited sampling follows each model's recommendation, so only the prompt is shared.
        sources[0] = {key: sources[0].get(key) for key in ("systemPrompt", "systemVariables")}
        entry = _remembered_model_entry(saved.get("inferenceParamsByModel"), model)
        sources.append(entry if isinstance(entry, dict) else {})
    sources.append(thread.get("settings") if isinstance(thread.get("settings"), dict) else {})
    settings: dict = {}
    for source in sources:
        settings.update(
            (key, value) for key, value in source.items() if _chat_setting_readable(key, value)
        )
    return settings


def _chat_sampling(settings: dict) -> dict:
    return {
        field: settings[key]
        for key, field in _CHAT_SAMPLING_FIELDS.items()
        if key != "seed" and settings.get(key) is not None
    }


_HISTORY_TURNS = 40
_HISTORY_CHARS = 48_000
_HISTORY_PICTURES = 8
_PICTURE_OMITTED = "[image omitted]"
_ATTACHMENT_CUT_NOTE = "\n[The attached text was cut here to fit; the rest is not shown.]"


def _target_chat(task: dict) -> Optional[dict]:
    from storage import studio_db

    thread_id = task.get("threadId")
    if not thread_id:
        return None
    thread = studio_db.get_chat_thread(thread_id)
    return thread if thread is not None and not thread.get("pairId") else None


def _message_pictures(message: dict) -> list[str]:
    parts = with_attachments(message) if message.get("role") == "user" else None
    return [
        part["image"]
        for part in (parts if isinstance(parts, list) else [])
        if isinstance(part, dict)
        and part.get("type") == "image"
        and part.get("mcpToolOnly") is not True
        and str(part.get("image")).startswith("data:")
    ]


def show_pictures(payload: Any) -> None:
    from models.inference import ImageContentPart, ImageUrl, TextContentPart
    for index, (message, pictures) in enumerate(payload._scheduled_pictures):
        text = message.content.replace(_PICTURE_OMITTED, "").strip()
        words = [TextContentPart(type = "text", text = text)] if text else []
        shown = [
            ImageContentPart(type = "image_url", image_url = ImageUrl(url = url)) for url in pictures
        ]
        # Gemma 4 can miss a chat's first picture when its question comes before it.
        message.content = [*shown, *words] if index == 0 else [*words, *shown]


def serving_model_reads_pictures() -> bool:
    from routes.inference import (
        _peek_inference_backend,
        _resident_npu_model,
        get_llama_cpp_backend,
    )

    npu_model, llama = _resident_npu_model(), get_llama_cpp_backend()
    if npu_model is not None:
        return bool(npu_model.vision)
    if getattr(llama, "is_loaded", False):
        return bool(getattr(llama, "is_vision", False))
    backend = _peek_inference_backend()
    models = getattr(backend, "models", None) or {}
    return bool((models.get(getattr(backend, "active_model_name", None)) or {}).get("is_vision"))


_ROLE_ORDER = {"system": 0, "user": 1, "assistant": 2}


def _shown_branch(messages: list[dict]) -> list[dict]:
    """The branch Chat shows, oldest first; mirrors resolveSavedBranchHead and createParentResolver."""
    if not messages:
        return []
    ordered = sorted(
        messages,
        key = lambda m: (m.get("createdAt") or 0, _ROLE_ORDER.get(m.get("role") or "", 99), m["id"]),
    )
    by_id = {message["id"]: message for message in ordered}
    order = {message["id"]: index for index, message in enumerate(ordered)}
    parent_of: dict[str, Optional[str]] = {}
    children: dict[str, list[str]] = {}
    previous: Optional[str] = None
    saw_recorded = False
    for message in ordered:
        recorded = message.get("parentId")
        parent = previous if recorded is None and not saw_recorded else recorded
        saw_recorded = saw_recorded or recorded is not None
        parent_of[message["id"]] = parent
        if parent is not None:
            children.setdefault(parent, []).append(message["id"])
        previous = message["id"]
    head, head_order = ordered[-1]["id"], -1
    pending, seen = [head], set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        below = children.get(node)
        if below:
            pending.extend(below)
        elif order[node] > head_order:
            head, head_order = node, order[node]
    branch: list[dict] = []
    walked: set[str] = set()
    current: Optional[str] = head
    while current is not None and current in by_id and current not in walked:
        walked.add(current)
        branch.append(by_id[current])
        current = parent_of.get(current)
    return branch[::-1]


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    parts = content if isinstance(content, list) else []
    return "\n".join(
        str(part.get("text") or "")
        for part in parts
        if isinstance(part, dict) and part.get("type") == "text"
    ).strip()


def _chat_branch(task: dict) -> list[dict]:
    from storage import studio_db
    thread = _target_chat(task)
    return _shown_branch(studio_db.list_chat_messages(thread["id"])) if thread else []


def _spoken(branch: list[dict]) -> list[dict]:
    return [message for message in branch if message.get("role") in ("user", "assistant")]


def _account_name(subject: str) -> str:
    # Mirrors the browser's addressName and loginDisplayName.
    from auth.storage import DEFAULT_ADMIN_USERNAME
    from utils.personalization_settings import get_personalization

    profile = get_personalization().get("profile")
    profile = profile if isinstance(profile, dict) else {}
    names = [
        str(profile.get("nickname") or "").strip(),
        *str(profile.get("displayName") or "").split(),
    ]
    login = "Unsloth" if subject == DEFAULT_ADMIN_USERNAME else subject
    return next((name for name in names if name), login)


def _chat_prompt(task: dict, branch: list[dict], now_ms: int, model: Optional[str]) -> ChatPrompt:
    from core.characters.starters import is_downloaded
    from storage import characters_db
    from utils.device_sync_settings import get_client_preferences

    thread = _target_chat(task)
    spoken = _spoken(branch)
    turns = [
        ChatTurn(
            message["role"],
            _message_text(message.get("content")),
            ((message.get("metadata") or {}).get("roleplay") or {}).get("kind"),
        )
        for message in spoken
    ]
    turns.append(ChatTurn("user", task["prompt"]))
    scene = characters_db.get_chat_scene(thread["id"]) if thread else None
    if scene is None or not scene["cast"]:
        return plain_prompt(turns)
    character = characters_db.get_character(scene["cast"][0]["characterId"])
    if len(scene["cast"]) > 1 or character is None:
        return plain_prompt(turns, "")
    acts = {"code", "computer"} & set(task.get("tools") or ()) or task.get("mcpServerIds")
    # Its hidden text could turn these tools on the user, and nobody is there to refuse a call.
    if acts and is_downloaded(character):
        return plain_prompt(turns, "")
    persona = characters_db.get_persona(scene["personaId"]) if scene["personaId"] else None
    preferences = get_client_preferences().get("characters") or {}
    persona = persona or {"name": _account_name(task["ownerSubject"]), "description": ""}
    return character_prompt(
        character,
        turns,
        user = persona["name"],
        about_user = persona["description"],
        scene = scene["settings"],
        seed = scene["threadId"],
        started_at = _local_time(task, spoken[0]["createdAt"] if spoken else now_ms),
        now = _local_time(task, now_ms),
        model = re.split(r"[\\/]", _without_quant(model or "").rstrip("\\/"))[-1],
        language = task.get("language") or "",
        with_examples = preferences.get("exampleDialogue") != "never",
    )


def _chat_history(branch: list[dict], prompt: ChatPrompt) -> tuple[list[dict], Optional[str]]:
    turns: list[dict] = []
    pieces: list[tuple[str, str]] = []
    starts: list[int] = []
    for index, message in enumerate(_spoken(branch)):
        typed = prompt.text(index)
        attached = _message_text(with_attachments({**message, "content": None}))
        pictures = _message_pictures(message)
        attached = attached or (_PICTURE_OMITTED if pictures and not typed else "")
        text = "\n".join(part for part in (typed, attached) if part)
        if not prompt.sent[index] or not text:
            continue
        if turns and turns[-1]["role"] == message["role"]:
            turns[-1]["content"] += "\n\n" + text
            turns[-1]["pictures"] += pictures
            was_typed, was_attached = pieces[-1]
            pieces[-1] = (
                f"{was_typed}\n\n{typed}".strip(),
                f"{was_attached}\n\n{attached}".strip(),
            )
        else:
            turns.append({"role": message["role"], "content": text, "pictures": pictures})
            pieces.append((typed, attached))
            starts.append(index)
    kept: list[dict] = []
    total = 0
    recent = list(zip(turns, pieces))[-_HISTORY_TURNS:]
    for turn, (typed, attached) in reversed(recent):
        room = _HISTORY_CHARS - total
        if len(turn["content"]) > room and attached and (len(typed) < room or not kept):
            both = "\n".join(part for part in (typed, attached) if part)
            head = both[: max(room - len(_ATTACHMENT_CUT_NOTE), len(typed))]
            head = head[: max(head.rfind("\n"), len(typed))]
            turn = {**turn, "content": head.strip() + _ATTACHMENT_CUT_NOTE}
        total += len(turn["content"])
        if total > _HISTORY_CHARS and kept:
            break
        kept.append(turn)
    room = _HISTORY_PICTURES
    for turn in kept:
        turn["pictures"] = turn["pictures"][max(0, len(turn["pictures"]) - room) :]
        room -= len(turn["pictures"])
    kept.reverse()
    while kept and kept[0]["role"] != "user":
        kept.pop(0)
    last = len(prompt.texts) - 1
    first = starts[-len(kept)] if kept else last
    lost = [note for at in sorted(prompt.notes) if at < first for note in prompt.notes[at]]
    if lost and kept:
        kept[0]["content"] = "\n\n".join([kept[0]["content"], *lost])
    elif lost:
        prompt.notes[last] = lost + prompt.notes.get(last, [])
    return kept, (branch[-1]["id"] if branch else None)


def _loop_cancelled(current: Optional[asyncio.Task], stopping: bool) -> bool:
    """Whether the scheduler's own task is being cancelled. ``Task.cancelling()`` is 3.11+; before it only stop() does."""
    if current is None:
        return False
    cancelling = getattr(current, "cancelling", None)
    return bool(cancelling()) if cancelling is not None else stopping


def in_process_request(
    app: Any,
    path: str,
    tz: str,
    headers: tuple = (),
    state: Optional[dict] = None,
) -> Request:
    from core.inference.tool_time_zone import CHOSEN_ZONE_SCOPE_KEY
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
            (CURRENT_DATE_TIMEZONE_HEADER.encode("latin-1"), tz.encode("latin-1", "ignore")),
            *headers,
        ],
        "client": ("127.0.0.1", 0),
        "server": ("127.0.0.1", 0),
        "app": app,
        CHOSEN_ZONE_SCOPE_KEY: True,
        "state": {
            "api_monitor_via_api_key": False,
            # Created by a signed-in user, so never classified as keyless loopback traffic.
            KEYLESS_ADMISSION_STATE_KEY: False,
            **(state or {}),
        },
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(scope, receive)


def _producer_request(
    app: Any,
    run_id: str,
    cancel_event: threading.Event,
    tz: str,
    loaded_only: bool = True,
) -> Request:
    from routes.inference import (
        LOADED_MODELS_ONLY_SCOPE_KEY,
        REQUIRE_TEXT_HEADER,
        disable_auto_download_for_request,
    )

    request = in_process_request(
        app,
        f"/api/scheduled-tasks/runs/{run_id}",
        tz,
        headers = ((REQUIRE_TEXT_HEADER.lower().encode("latin-1"), b"1"),),
        state = {"generation_cancel_event": cancel_event, "reply_is_saved": True},
    )
    if loaded_only:
        # The kept model it names may be unloaded before routing: never load it back.
        request.scope[LOADED_MODELS_ONLY_SCOPE_KEY] = True
    disable_auto_download_for_request(request.scope)
    return request


def _error_text(detail: Any) -> str:
    if isinstance(detail, dict):
        nested = detail.get("error")
        if isinstance(nested, dict):
            detail = nested
        detail = detail.get("message") or detail.get("detail") or detail.get("error") or detail
    text = detail if isinstance(detail, str) else json.dumps(detail, default = str)
    return text.strip()[:_ERROR_TEXT_LIMIT] or "The model could not answer."


def _chat_model_loaded() -> bool:
    from routes.inference import _loaded_slot_ident
    return _loaded_slot_ident() is not None


def _speech_only(llama: Any, orchestrator: Any) -> bool:
    """A loaded audio model a text-only run cannot use: TTS answers with speech, Whisper refuses a request without audio."""
    if getattr(llama, "is_loaded", False):
        return bool(getattr(llama, "_is_audio", False))
    active = getattr(orchestrator, "active_model_name", None)
    info = (getattr(orchestrator, "models", None) or {}).get(active) or {}
    return bool(info.get("is_audio"))


# Translate's models (frontend lib/translation-models.ts): Chat reads their slot as empty, so a run does too.
_TRANSLATION_ONLY_REPOS = frozenset(
    {
        "unslothai/hy-mt3-1.8b-gguf",
        "unslothai/hy-mt3-7b-gguf",
        "unslothai/hy-mt3-30b-a3b-gguf",
        "unslothai/hy-mt3-1.8b-fp8",
        "unslothai/hy-mt3-7b-fp8",
        "unslothai/hy-mt3-30b-a3b-fp8",
        "unsloth/hy-mt2-1.8b-gguf",
        "unsloth/hy-mt2-7b-gguf",
    }
)


def _translation_only(name: Optional[str]) -> bool:
    return (name or "").strip().lower() in _TRANSLATION_ONLY_REPOS


def _slot_model(slot: Any) -> Optional[str]:
    if _speech_only(slot.llama, slot.orchestrator):
        return None
    if getattr(slot.llama, "is_loaded", False) and getattr(slot.llama, "model_identifier", None):
        name = slot.llama.model_identifier
    else:
        name = getattr(slot.orchestrator, "active_model_name", None)
    return str(name) if name and not _translation_only(name) else None


def _sole_kept_model() -> Optional[str]:
    """With no primary this account may use for text, its one model kept alongside: named, a run routes to it without a load."""
    from core.inference import model_slots
    from hub.services.models import account_access
    from routes.inference import _loaded_slot_ident, _peek_inference_backend, get_llama_cpp_backend

    primary = _loaded_slot_ident()
    if (
        primary is not None
        and not (
            account_access.managed_account() and account_access.resident_hidden("chat", primary)
        )
        and not _speech_only(get_llama_cpp_backend(), _peek_inference_backend())
        and not _translation_only(primary)
    ):
        return None
    names = [name for name in map(_slot_model, model_slots.visible()) if name]
    return names[0] if len(names) == 1 else None


def _chat_checkpoint(kept: Optional[str]) -> Optional[str]:
    from core.inference import model_slots
    from core.inference.llama_keepwarm import get_last_unloaded_model
    from routes.inference import (
        _llama_status_checkpoint_id,
        _loaded_slot_ident,
        get_llama_cpp_backend,
    )
    from utils.native_path_leases import display_label_for_native_path

    name = kept
    if name:
        llama = next(
            (slot.llama for slot in model_slots.visible() if _slot_model(slot) == name), None
        )
    else:
        name, llama = _loaded_slot_ident(), get_llama_cpp_backend()
    if (
        name
        and getattr(llama, "is_loaded", False)
        and getattr(llama, "model_identifier", None) == name
    ):
        return _llama_status_checkpoint_id(llama)
    if name:
        return name
    stash = get_last_unloaded_model()
    return display_label_for_native_path(str(stash[0])) if stash and stash[0] else None


def _primary_serves(model: str) -> bool:
    from routes.inference import _loaded_identity_satisfies, _loaded_satisfies
    return _loaded_satisfies(model) or _loaded_identity_satisfies(model)


def _model_is_loaded(model: str) -> bool:
    """Loaded as the primary or alongside it; the producer routes to whichever serves it."""
    from core.inference import model_slots

    if _primary_serves(model):
        return True
    candidates = model_slots.visible()
    return (
        bool(candidates)
        and model_slots.serving_slot(model, candidates, _primary_serves) is not None
    )


# Levels Lowest/Highest may pick; a template may list others, which they never send.
_EFFORT_LEVELS = ("minimal", "low", "medium", "high", "max", "xhigh")


def _reasoning_fields(
    effort: Optional[str],
    connection: bool,
    flags: Optional[dict] = None,
) -> dict:
    """Request fields for a task's effort (None: the model's default) given the model's ``flags``."""
    if effort is None:
        return {}
    relative = {"off": "none", "lowest": "low", "highest": "high"}
    if connection:
        own = offered_levels((flags or {}).get("reasoning_effort_levels"))
        if own and effort in ("lowest", "highest"):
            return {"reasoning_effort": own[0] if effort == "lowest" else own[-1]}
        return {"reasoning_effort": relative.get(effort, effort)}
    if effort not in relative:
        if flags is None:
            return {"enable_thinking": True, "reasoning_effort": effort}
        if not flags.get("supports_reasoning"):
            return {}
        style = flags.get("reasoning_style")
        if style == "enable_thinking":
            return {"enable_thinking": True}
        offered = flags.get("reasoning_effort_levels") or ["low", "medium", "high"]
        fields = {"reasoning_effort": closest_effort(effort, offered)}
        if style == "enable_thinking_effort":
            fields["enable_thinking"] = True
        return fields
    if flags is None:
        if effort == "off":
            return {"enable_thinking": False}
        return {
            "enable_thinking": True,
            "reasoning_effort": "low" if effort == "lowest" else "high",
        }
    if not flags.get("supports_reasoning"):
        return {}
    style = flags.get("reasoning_style")
    levels = [
        level
        for level in (flags.get("reasoning_effort_levels") or ["low", "medium", "high"])
        if level in _EFFORT_LEVELS
    ] or ["low", "high"]
    if effort == "off":
        if flags.get("reasoning_always_on"):
            return {}
        if style == "reasoning_effort":
            # Effort-only templates ignore enable_thinking: name the level, "none" when offered.
            offers_none = "none" in (flags.get("reasoning_effort_levels") or ())
            return {"reasoning_effort": "none" if offers_none else levels[0]}
        return {"enable_thinking": False}
    if style == "enable_thinking":
        return {"enable_thinking": True}
    fields = {"reasoning_effort": levels[0] if effort == "lowest" else levels[-1]}
    if style == "enable_thinking_effort":
        fields["enable_thinking"] = True
    return fields


def _model_fields(model: Optional[str], may_load: bool) -> tuple[dict, Optional[dict], bool]:
    """The request fields that pick the task's model, and whether it must be loaded; raises RunFailed."""
    from routes.inference import _connection_model_ref, _idle_unload_will_restore
    from storage import providers_db
    from utils.openai_auto_switch_settings import get_openai_auto_switch_enabled

    if not model:
        return {}, None, False
    connection = _connection_model_ref(model)
    if connection is not None:
        provider_id, external_model = connection
        config = providers_db.get_provider(provider_id)
        if config is None or not config["is_enabled"]:
            raise RunFailed("connection_unavailable")
        if config["provider_type"] == "claude_agent":
            from core.inference.providers import CLAUDE_AGENT_OFF, claude_agent_enabled

            # Allowed on purpose: the owner's task runs on the owner's own Claude login.
            if not claude_agent_enabled():
                raise RunFailed(None, CLAUDE_AGENT_OFF)
        # The proxy relays a stream:false provider body as is, so stream and collect the chunks.
        return (
            {
                "model": model,
                "provider_id": provider_id,
                "external_model": external_model,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            config,
            False,
        )
    if _model_is_loaded(model) or _idle_unload_will_restore(model):
        return {"model": model}, None, False
    # Loading replaces Chat's model, so only with the user's yes; otherwise RunFailed asks for it.
    if may_load or get_openai_auto_switch_enabled():
        from core.inference import pc_restart_guard

        interrupted = pc_restart_guard.interrupted_load([model])
        if interrupted is not None:
            raise RunFailed(None, pc_restart_guard.blocked_message(interrupted))
        return {"model": model}, None, True
    raise RunFailed("model_not_loaded")


async def _plan_swap(task: dict, model: str, unattended: bool, carried: Optional[_Swap]) -> _Swap:
    """What a load must put back; an unattended run swaps only a restorable GGUF while Studio is idle."""
    from core.inference.llama_keepwarm import (
        attended_stamp,
        idle_for,
        launch_to_replay,
        loaded_identity,
    )
    from routes.inference import (
        _loaded_slot_ident,
        _resident_npu_model,
        _training_is_active,
        get_inference_backend,
    )
    from hub.services.models import account_access

    if unattended:
        unrestorable = _resident_npu_model() is not None or getattr(
            await asyncio.to_thread(get_inference_backend), "active_model_name", None
        )
        # Another account's model, which this account could not load back afterwards.
        resident = _loaded_slot_ident()
        foreign = resident is not None and account_access.resident_hidden("chat", resident)
        if (
            unrestorable
            or foreign
            or not idle_for(_AWAY_SECONDS)
            or await asyncio.to_thread(_training_is_active)
        ):
            raise RunFailed("model_busy")
    # A model loaded since the carried swap is the user's latest choice, and the one to put back.
    keep_carried = carried is not None and carried.model and _model_is_loaded(carried.model)
    previous = carried.previous if keep_carried else loaded_identity()
    previous_model = carried.previous_model if keep_carried else None
    previous_launch = carried.previous_launch if keep_carried else launch_to_replay()
    if not keep_carried and previous is None and _resident_npu_model() is None:
        previous_model = getattr(
            await asyncio.to_thread(get_inference_backend), "active_model_name", None
        )
    return _Swap(
        previous,
        model = model,
        subject = task["ownerSubject"],
        timezone = task["timezone"],
        task_id = task["id"],
        attended = attended_stamp(),
        previous_model = previous_model,
        previous_launch = previous_launch,
    )


def _require_still_away(swap: _Swap, run_counted: bool = True) -> None:
    from core.inference.llama_keepwarm import attended_stamp, other_inference_request_count
    if attended_stamp() != swap.attended or other_inference_request_count(
        current_request_counted = run_counted
    ):
        raise RunFailed("model_busy")


async def _restore_after_swap(swap: _Swap, app: Any) -> None:
    """Put back what the run's load replaced, unless someone used or loaded a model since. Best effort."""
    from core.inference.llama_keepwarm import (
        attended_stamp,
        end_in_process_request,
        idle_for,
        loaded_identity,
        stash_for_reload,
        unattended_activity,
    )
    from models.inference import UnloadRequest
    from routes.inference import (
        _RELOAD_ONLY_MODEL,
        _maybe_auto_switch_model,
        _unload_model_impl,
        allow_model_switch_for_request,
        get_inference_backend,
    )

    try:
        if not idle_for(0) or attended_stamp() != swap.attended:
            return
        with unattended_activity():
            current = loaded_identity()
            if not _primary_serves(swap.model) and _model_is_loaded(swap.model):
                # Unload runs in its own task so its context variable cannot stick.
                await asyncio.ensure_future(
                    _unload_model_impl(UnloadRequest(model_path = swap.model), swap.subject)
                )
                return
            if _model_is_loaded(swap.model):
                # A Transformers or MLX task model has no GGUF identity; it holds the primary all the same.
                target = (
                    current[0]
                    if current is not None
                    else getattr(
                        await asyncio.to_thread(get_inference_backend), "active_model_name", None
                    )
                )
                if target:
                    await _unload_model_impl(UnloadRequest(model_path = target), swap.subject)
            elif current is not None:
                return
            if swap.previous is None and not swap.previous_model:
                return
            if swap.previous is not None:
                stash_for_reload(swap.previous, swap.previous_launch)
            # Named for a non-GGUF model, which must not be held to what is loaded now.
            request = _producer_request(
                app,
                f"{swap.task_id}:restore",
                threading.Event(),
                swap.timezone,
                loaded_only = swap.previous is not None,
            )
            allow_model_switch_for_request(request.scope)
            restored = False
            try:
                await _maybe_auto_switch_model(
                    _RELOAD_ONLY_MODEL if swap.previous is not None else swap.previous_model,
                    request,
                    swap.subject,
                )
                restored = True
            finally:
                # No middleware ends this in-process request; its admission would block previews.
                end_in_process_request(request.scope, answered = restored)
    except Exception as exc:  # noqa: BLE001 - the run's own outcome stands
        logger.warning(
            "Scheduled task %s could not restore the earlier model: %s", swap.task_id, exc
        )


def _task_session(task: dict, run: dict) -> tuple[str, int]:
    from core.inference.tools import project_session_id
    from storage import studio_db

    target = _target_chat(task)
    # A missing selection falls back to the reply chat, then to the run's own chat.
    project_id = task.get("projectId") if not target or task.get("useProjectFolder", True) else None
    project = studio_db.get_chat_project(project_id) if project_id else None
    if not project and target and target.get("projectId"):
        project = studio_db.get_chat_project(target["projectId"])
    if project:
        return project_session_id(project["id"]), project["folder"]
    return (target["id"] if target is not None else db.chat_id_for_run(run["id"])), 0


def _tool_fields(task: dict, run: dict) -> tuple[dict, int]:
    from core.inference.computer_use.tool import COMPUTER_TOOL_NAME
    from state.tool_policy import TOOL_CALLS_PAUSED_MESSAGE, get_tool_policy, tool_calls_paused

    tools = set(task.get("tools") or ())
    skills_on = task.get("skills") is not None
    mcp_enabled = bool(task.get("mcpServerIds"))
    web_search = "web_search" in tools
    # --disable-tools also covers a connection's hosted search, which the local loop's veto would not reach.
    if get_tool_policy() is False:
        if tools & {"code", "computer"} or skills_on or mcp_enabled:
            if tool_calls_paused():
                raise RunFailed(message = TOOL_CALLS_PAUSED_MESSAGE)
            raise RunFailed("tools_disabled")
        web_search = False
    enabled: list[str] = []
    if web_search:
        enabled.append("web_search")
    if "code" in tools:
        enabled.extend(_CODE_TOOLS)
    if skills_on:
        enabled.append("read_skill")
    if "computer" in tools:
        enabled.append(COMPUTER_TOOL_NAME)
    if not enabled and not mcp_enabled:
        # Both opt-outs: --enable-tools overrides enable_tools, and omitted enabled_tools means every built-in tool.
        return {"tool_choice": "none", "enabled_tools": []}, 0
    fields: dict = {
        "enable_tools": True,
        "enabled_tools": enabled,
        "mcp_enabled": mcp_enabled,
        # Studio's search, not a provider's hosted one, as Chat sends it.
        "run_tools_locally": True,
        "nudge_tool_calls": False,
        "max_tool_calls_per_message": int(task.get("maxToolCalls") or 200),
    }
    if task.get("access") == "full" and tools & {"code", "computer"}:
        fields.update({"permission_mode": "full", "bypass_permissions": True})
    else:
        # confirm_tool_calls stays unset, as Chat sends Off: an explicit False opts out of the risky-call gate.
        fields.update(
            {"permission_mode": "off", "sandbox_level": task.get("sandboxLevel") or "high"}
        )
    folder = 0
    if tools & {"code", "computer"}:
        fields["session_id"], folder = _task_session(task, run)
    return fields, folder


def _computer_guard(since: Optional[float]) -> Any:
    if since is None:
        return contextlib.nullcontext()
    from core.inference.computer_use import policy
    return policy.unattended_computer_use(since = since)


def _check_computer(task: dict) -> Optional[float]:
    if "computer" not in (task.get("tools") or ()):
        return None
    from core.inference.computer_use import policy
    from core.inference.computer_use.backends import get_backend

    reason = policy.scheduled_unavailable_reason()
    if reason:
        code = {"off": "computer_off", "no_idle_time": "computer_no_idle_time"}.get(
            policy.scheduled_unavailable_code(reason) or "", "computer_unavailable"
        )
        raise RunFailed(code, reason)
    since = time.time()
    backend = get_backend()
    idle = backend.seconds_since_user_input()
    if idle is None:
        raise RunFailed("computer_no_idle_time", policy.NO_IDLE_TIME)
    # A chat's input can hide the user's; a scheduled run's can't, so back-to-back tasks still run.
    driven = since - backend.last_chat_input_at
    if idle < _COMPUTER_AWAY_SECONDS or driven < _COMPUTER_AWAY_SECONDS:
        raise RunFailed("computer_busy")
    return since


def _shows_progress(chunk: Any) -> bool:
    raw = chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8", "replace")
    for line in raw.splitlines():
        line = line.strip()
        if line and (not line.startswith(b":") or line.startswith(_PROGRESS_MARKERS)):
            return True
    return False


def _streamed_model(chunk: Any) -> Optional[str]:
    raw = chunk if isinstance(chunk, bytes) else str(chunk).encode("utf-8", "replace")
    for line in raw.splitlines():
        if line.startswith(b"data:"):
            try:
                model = json.loads(line[len(b"data:") :]).get("model")
            except (ValueError, AttributeError):
                continue
            if isinstance(model, str) and model:
                return model
    return None


async def _stamping_progress(
    chunks: Any,
    stamp: Any,
    seen: Optional[dict] = None,
):
    try:
        async for chunk in chunks:
            if _shows_progress(chunk):
                stamp()
                if seen is not None and "model" not in seen and (model := _streamed_model(chunk)):
                    seen["model"] = model
            yield chunk
    finally:
        aclose = getattr(chunks, "aclose", None)
        if aclose is not None:
            await aclose()


class _ToolSteps:
    def __init__(
        self,
        on_text: Optional[Callable[[str], None]] = None,
        on_event: Optional[Callable[[dict], None]] = None,
        card_session: Optional[str] = None,
    ) -> None:
        self._card_session = card_session
        self._on_text = on_text
        self._on_event = on_event
        self.parts: list[dict] = []
        self.text = ""
        self.reasoning = ""
        self.reasoning_durations: list[int] = []
        self._thought: list[float] = []
        self._active: dict[Any, dict] = {}
        self._extra: dict[Any, dict] = {}
        self._indexed: dict[Any, Any] = {}
        self._round: list[Any] = []
        self._held: dict[Any, dict[str, list]] = {}
        self._saved: dict[Any, str] = {}
        self._calls: dict[Any, dict] = {}
        self.replay: dict[str, dict] = {}

    async def relay(self, lines: Any):
        async for line in lines:
            try:
                event = json.loads(line[len("data:") :]) if line.startswith("data:") else None
            except ValueError:
                event = None
            if not isinstance(event, dict):
                yield line
                continue
            if self._on_event is not None:
                self._on_event(event)
            nested = event.get("_toolEvent")
            if isinstance(event.get("context_truncated"), dict):
                self.replay["contextTruncation"] = _merge_truncation(
                    self.replay.get("contextTruncation"), event["context_truncated"]
                )
            if isinstance(event.get("type"), str):
                self._tool_event(event)
                if event["type"] in ("tool_start", "tool_end"):
                    continue
            elif isinstance(nested, dict):
                self._tool_event(nested)
            stripped = False
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                self._delta(delta)
                if choice.get("finish_reason"):
                    self._round = []
                # Studio ran these calls; the string-only collector chokes on decoded-object arguments.
                if isinstance(delta, dict) and delta.pop("tool_calls", None) is not None:
                    stripped = True
            yield "data: " + json.dumps(event) if stripped else line

    def _tool_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "tool_start":
            self._start(event)
        elif kind == "tool_end":
            call = self._active.pop(event.get("tool_call_id"), None)
            if call is not None:
                _merge_provenance(call, event.get("provenance"))
                call["result"] = _tool_result(
                    call["toolName"], event.get("result") or "", self._card_session
                )
        elif kind == "tool_model_note":
            call = self._calls.get(event.get("tool_call_id"))
            suffix = event.get("suffix")
            if call is not None and isinstance(suffix, str) and suffix:
                provenance = call.get("provenance") or {}
                previous = provenance.get("model_suffix")
                previous = previous if isinstance(previous, str) else ""
                if not previous.endswith(suffix):
                    call["provenance"] = {**provenance, "model_suffix": previous + suffix}

    def _delta(self, delta: dict) -> None:
        self.text += delta.get("content") or ""
        thought = delta_reasoning_text(delta)
        if thought:
            self.reasoning += thought
            self._thought = [*self._thought[:1], time.monotonic()]
        for call in delta.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            call_id = call.get("id") or self._indexed.get(call.get("index"))
            if call.get("id"):
                self._indexed[call.get("index")] = call["id"]
                if call["id"] not in self._round:
                    self._round.append(call["id"])
                    self._saved.pop(call["id"], None)
            extra = call.get("extra_content")
            if not call_id or not isinstance(extra, dict):
                continue
            target = self._active.get(call_id)
            if target is not None:
                target["extra_content"] = {**target.get("extra_content", {}), **extra}
            else:
                self._extra[call_id] = {**self._extra.get(call_id, {}), **extra}
        self._reasoning_items(delta.get("extra_content"))

    def _reasoning_items(self, extra: Any) -> None:
        # OpenAI and Codex send a round's encrypted reasoning once, keyed to its first call as Chat keeps it.
        if not isinstance(extra, dict):
            return
        for key, ledger in _REPLAY_LEDGERS.items():
            items = extra.get(key)
            if not isinstance(items, list) or not items:
                continue
            if not self._round:
                self.replay.setdefault(ledger, {"byToolCall": {}})["final"] = items
                continue
            first = self._round[0]
            if first in self._saved:
                self._ledger(ledger)[self._saved[first]] = items
            else:
                self._held.setdefault(first, {})[ledger] = items

    def _ledger(self, name: str) -> dict:
        return self.replay.setdefault(name, {"byToolCall": {}})["byToolCall"]

    def flush_reasoning(self) -> None:
        if self.reasoning.strip():
            self.parts.append({"type": "reasoning", "text": self.reasoning})
            self.reasoning_durations.append(max(0, round(self._thought[-1] - self._thought[0])))
        self.reasoning = ""
        self._thought = []

    def _start(self, event: dict) -> None:
        name = str(event.get("tool_name") or "tool")
        call_id = event.get("tool_call_id")
        args = event.get("arguments") if isinstance(event.get("arguments"), dict) else {}
        fields = {
            "toolName": name,
            "args": args,
            "argsText": event.get("arguments_text") or json.dumps(args, ensure_ascii = False),
        }
        call = self._active.get(call_id) if call_id else None
        if call is not None:
            call.update(fields)
            _merge_provenance(call, event.get("provenance"))
            return
        self.flush_reasoning()
        if self.text.strip():
            self.parts.append({"type": "text", "text": self.text})
            if self._on_text is not None:
                self._on_text(self.text)
        self.text = ""
        # Backend ids like call_0 restart each round; GGUF replay strips the uuid back off.
        call = {
            "type": "tool-call",
            "toolCallId": f"{call_id or name}:{uuid.uuid4()}",
            **fields,
        }
        _merge_provenance(call, event.get("provenance"))
        extra = self._extra.pop(call_id, None) if call_id else None
        if extra:
            call["extra_content"] = extra
        if call_id:
            self._saved[call_id] = call["toolCallId"]
            self._calls[call_id] = call
        for ledger, items in (self._held.pop(call_id, None) or {}).items():
            self._ledger(ledger)[call["toolCallId"]] = items
        self._indexed.clear()
        if call_id:
            self._active[call_id] = call
        self.parts.append(call)


_REPLAY_LEDGERS = {
    "openai_responses_reasoning": "openaiResponsesReasoning",
    "openai_codex_reasoning": "openaiCodexReasoning",
}


def _merge_truncation(current: Optional[dict], incoming: dict) -> dict:
    if not current:
        return dict(incoming)
    merged = {
        **current,
        **incoming,
        "dropped_messages": (current.get("dropped_messages") or 0)
        + (incoming.get("dropped_messages") or 0),
    }
    if "checkpoint_started" in current or "checkpoint_started" in incoming:
        merged["checkpoint_started"] = (
            current.get("checkpoint_started") is True or incoming.get("checkpoint_started") is True
        )
    for key, first, second in (
        ("prompt_tokens_before", current, incoming),
        ("prompt_tokens_after", incoming, current),
    ):
        value = first.get(key) if first.get(key) is not None else second.get(key)
        if value is not None:
            merged[key] = value
    for key in ("archived_messages", "recalled_chunks"):
        if key in current or key in incoming:
            merged[key] = (current.get(key) or 0) + (incoming.get(key) or 0)
    # As the page does: only a fit that dropped messages says which policy cut them.
    if bool(current.get("dropped_messages")) != bool(incoming.get("dropped_messages")):
        cut = current if current.get("dropped_messages") else incoming
        merged.pop("checkpoint", None)
        if "checkpoint" in cut:
            merged["checkpoint"] = cut["checkpoint"]
    if incoming.get("fits"):
        for key in (
            "irreducible_tokens",
            "latest_turn_tokens",
            "latest_turn_exact",
            "shared_prompt_tokens",
        ):
            merged.pop(key, None)
    return merged


def _merge_provenance(call: dict, incoming: Any) -> None:
    if not isinstance(incoming, dict):
        return
    existing = call.get("provenance") or {}
    merged = {**existing, **incoming}
    for key in ("healed", "forced", "provisional", "duplicate"):
        if existing.get(key) is True or incoming.get(key) is True:
            merged[key] = True
    call["provenance"] = merged


def _tool_result(
    name: str,
    result: str,
    card_session: Optional[str] = None,
) -> Any:
    from core.inference import mcp_images, search_images

    if name == "web_search":
        text, images = search_images.split_images_envelope(result)
        return {"text": text, "webImages": images} if images else result
    if name.startswith(mcp_images.MCP_TOOL_PREFIX):
        result, ui = _split_mcp_ui(result)
        text, images = mcp_images.split_images(result)
        shaped: dict = {"text": text, "images": images} if images else {"text": result}
        if ui is not None:
            shaped["ui"] = ui
        return shaped if len(shaped) > 1 else result
    if card_session:
        from core.inference.tool_loop_controller import card_result
        return card_result(name, result, card_session)
    return result


def _split_mcp_ui(result: str) -> tuple[str, Optional[dict]]:
    marker = "\n__MCP_UI__:"
    start = result.rfind(marker)
    if start == -1:
        return result, None
    end = result.find("\n", start + len(marker))
    end = len(result) if end == -1 else end
    try:
        ui = json.loads(result[start + len(marker) : end])
    except (ValueError, RecursionError):
        return result, None
    if not isinstance(ui, dict) or not isinstance(ui.get("resourceUri"), str):
        return result, None
    return result[:start] + result[end:], ui


_ABSOLUTE_WEB_URL = re.compile(r"https?://[^\x00-\x20\x7f]+\Z", re.IGNORECASE)


def _search_sources(parts: list[dict]) -> list[dict]:
    from urllib.parse import urlparse

    sources = []
    for part in parts:
        result = part.get("result")
        if part.get("toolName") not in ("web_search", "web_fetch") or not result:
            continue
        text = result if isinstance(result, str) else result.get("text") or ""
        for block in text.split("\n---\n"):
            title = re.search(r"Title:\s*(.+)", block)
            url = re.search(r"URL:\s*(.+)", block)
            if not title or not url:
                continue
            href = url[1].strip()
            # Chat's isSafeNavigableSourceUrl: `https:evil.example` would open as a relative link.
            if not _ABSOLUTE_WEB_URL.match(href):
                continue
            try:
                if not urlparse(href).hostname:
                    continue
            except ValueError:
                continue
            snippet = re.search(r"Snippet:\s*(.+)", block)
            source = {
                "type": "source",
                "sourceType": "url",
                "id": href,
                "url": href,
                "title": title[1].strip(),
            }
            if snippet and snippet[1].strip():
                source["metadata"] = {"description": snippet[1].strip()}
            sources.append(source)
    return sources


async def _collected_reply(response: Any, model: str, steps: _ToolSteps) -> Any:
    from routes.inference import _collect_chat_completion, _sse_data_lines
    lines = _sse_data_lines(response.body_iterator)
    try:
        return await _collect_chat_completion(steps.relay(lines), model)
    finally:
        await lines.aclose()


def _pins_local_model(model: Optional[str]) -> bool:
    from routes.inference import _connection_model_ref
    return bool(model) and _connection_model_ref(model) is None


async def generate_answer(
    app: Any,
    task: dict,
    run: dict,
    cancel_event: threading.Event,
    holder: Optional[SwapHolder] = None,
) -> Answer:
    """Ask the chat model to do the task with its explicitly selected tools."""
    from fastapi import HTTPException

    from core.inference.gpu_arbiter import GpuBusyForAnotherAccountError
    from core.inference.llama_keepwarm import (
        InferenceActivityReservation,
        end_in_process_request,
        unattended_activity,
    )

    from models.inference import ChatCompletionRequest
    from routes.inference import (
        _loaded_slot_ident,
        allow_model_switch_for_request,
        require_for_model_switch,
    )

    deadline = asyncio.get_running_loop().time() + _SECONDS_PER_MINUTE * int(
        task.get("maxRunMinutes") or 30
    )
    carried = holder.pending if holder is not None else None
    if carried is not None and not _pins_local_model(task.get("model")):
        holder.pending = None
        await _restore_after_swap(carried, app)
        carried = None
    # Off the loop: after a PC restart this can read the Windows event log.
    model_fields, provider, allow_switch = await asyncio.to_thread(
        _model_fields,
        task.get("model"),
        bool(task.get("allowModelLoad") or run.get("allowModelLoad")),
    )
    unattended = run.get("source") == "schedule" and not run.get("allowModelLoad")
    swap = await _plan_swap(task, task["model"], unattended, carried) if allow_switch else None
    if holder is not None:
        holder.pending = swap or carried
    loop = asyncio.get_running_loop()
    progressed_at = loop.time()

    def stamp_progress() -> None:
        nonlocal progressed_at
        progressed_at = loop.time()

    def budget() -> tuple[float, str]:
        stalled = progressed_at + _RUN_TIMEOUT_SECONDS - loop.time()
        limited = deadline - loop.time()
        if limited <= stalled:
            return max(0.0, limited), "time_limit"
        return max(0.0, stalled), "timeout"

    def time_left() -> float:
        return budget()[0]

    request = _producer_request(
        app, run["id"], cancel_event, task["timezone"], loaded_only = not task.get("model")
    )
    if allow_switch:
        allow_model_switch_for_request(request.scope)
    away_swap = swap if unattended else None
    refused: list[bool] = []
    if away_swap is not None:
        # The switch rechecks under its gates; it can only answer with an HTTP error, read back as model_busy.
        def still_away() -> None:
            try:
                _require_still_away(away_swap)
            except RunFailed:
                refused.append(True)
                raise HTTPException(status_code = 409, detail = "model_busy") from None

        require_for_model_switch(request.scope, still_away)
    with unattended_activity():
        activity = InferenceActivityReservation()
        activity.reserve()
        producer: Optional[asyncio.Future] = None
        response = None
        mcp_thread: Optional[str] = None
        try:
            # Also bounds a stuck model load or unload so one wait cannot block other tasks.
            try:
                await asyncio.wait_for(activity.start(cancel_event), timeout = time_left())
            except asyncio.TimeoutError:
                raise RunFailed(budget()[1]) from None
            stamp_progress()
            if cancel_event.is_set():
                raise RunFailed("cancelled")
            if away_swap is not None:
                # Admission can wait out a load the user started, so the idle check before it may be stale.
                _require_still_away(away_swap)
            # Built once admitted: a model kept alongside is chosen as it stands now, not before a load or unload.
            if not task.get("model") and (kept := _sole_kept_model()):
                model_fields = {"model": kept}
            elif not task.get("model") and _translation_only(_loaded_slot_ident()):
                raise RunFailed("no_model")
            settings_model = task.get("model") or _chat_checkpoint(model_fields.get("model"))
            started_ms = db.now_ms()
            # A project folder on a stalled mount must not keep the scheduler from every other task.
            try:
                (
                    chat_settings,
                    branch,
                    prompt,
                    instructions,
                    (history, chat_parent_id),
                    memory,
                    memory_limit,
                ) = await asyncio.wait_for(
                    asyncio.to_thread(
                        lambda: (
                            settings := _chat_settings(task, settings_model),
                            branch := _chat_branch(task),
                            prompt := _chat_prompt(
                                task,
                                branch,
                                started_ms,
                                model_fields.get("external_model") or settings_model,
                            ),
                            _run_instructions(task, started_ms, settings, prompt.system),
                            _chat_history(branch, prompt),
                            _run_memory(task),
                            provider
                            and _connection_memory_limit(provider, model_fields["external_model"]),
                        )
                    ),
                    timeout = time_left(),
                )
            except asyncio.TimeoutError:
                raise RunFailed(budget()[1]) from None
            mcp_server_ids = frozenset(task.get("mcpServerIds", ()))
            tool_fields, folder = _tool_fields(task, run)
            if tool_fields.get("tool_choice") != "none":
                request.state.ui_stream_events = True
            computer_since = _check_computer(task)
            if history and history[-1]["role"] == "user":
                # Strict chat templates need alternating roles; the task prompt is a user turn.
                history.append(
                    {
                        "role": "assistant",
                        "content": "[No assistant reply was recorded for the preceding message.]",
                    }
                )
            payload = ChatCompletionRequest.model_validate(
                {
                    "messages": [
                        {"role": "system", "content": instructions},
                        *history,
                        {"role": "user", "content": prompt.text(len(prompt.texts) - 1)},
                    ],
                    **({"stop": prompt.stop} if prompt.stop else {}),
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "cancel_id": run["id"],
                    # Overflow drops the oldest turns rather than failing the run.
                    **(
                        {"context_overflow": "truncate_oldest"}
                        if history or provider is None
                        else {}
                    ),
                    **({"context_policy": "rolling"} if history else {}),
                    **tool_fields,
                    **model_fields,
                    **(_chat_sampling(chat_settings) if provider is None else {}),
                    **(
                        _reasoning_fields(
                            task.get("reasoningEffort"),
                            True,
                            {
                                "reasoning_effort_levels": custom_effort_levels(
                                    provider.get("reasoning_config")
                                )
                            },
                        )
                        if provider is not None
                        else {}
                    ),
                }
            )
            payload._scheduled_pictures = [
                (message, turn["pictures"])
                for message, turn in zip(payload.messages[1:], history)
                if turn.get("pictures")
            ]
            if provider is not None and _connection_reads_pictures(
                provider, model_fields["external_model"]
            ):
                show_pictures(payload)
            payload._scheduled_memory = memory
            payload._scheduled_memory_limit = memory_limit
            if provider is None:
                # Resolved by the chat route against the model that serves the run, once loaded or routed.
                payload._scheduled_reasoning_effort = task.get("reasoningEffort")
                payload._scheduled_seed = chat_settings.get("seed")

            if isinstance(task.get("skills"), list):
                payload._scheduled_skill_names = frozenset(task["skills"])
            if mcp_server_ids:
                payload._scheduled_mcp_server_ids = mcp_server_ids
                # Stateful MCP sessions last one run, closed in release().
                payload.thread_id = mcp_thread = run["id"]

            serving: dict = {}
            steps = _ToolSteps(card_session = tool_fields.get("session_id"))

            def loaded() -> None:
                serving["loaded"] = _model_is_loaded(payload.model)

            with _computer_guard(computer_since):
                producer = asyncio.ensure_future(
                    produce_collected(
                        payload,
                        request,
                        task["ownerSubject"],
                        cancel_event,
                        provider,
                        stamp_progress,
                        serving,
                        steps,
                        answered = loaded if allow_switch else None,
                    )
                )
            while not (await asyncio.wait({producer}, timeout = time_left()))[0]:
                if not time_left():
                    raise RunFailed(budget()[1])
            try:
                response = producer.result()
            except TokenLimitReached as exc:
                raise RunFailed(None, str(exc)) from None
            except HTTPException as exc:
                if refused:
                    raise RunFailed("model_busy") from None
                if allow_switch and not _model_is_loaded(payload.model):
                    raise RunFailed("model_load_failed", _error_text(exc.detail)) from None
                # Named kept model's refusal is not nothing-loaded, unless unloaded first.
                if provider is None and not task.get("model"):
                    named = "model" in payload.model_fields_set
                    if (not named and not _chat_model_loaded()) or (
                        named and _sole_kept_model() is None
                    ):
                        raise RunFailed("no_model") from None
                raise RunFailed(None, _error_text(exc.detail)) from None
            except GpuBusyForAnotherAccountError as exc:
                raise RunFailed(None, _error_text(exc.as_http_exception().detail)) from None
            if refused:
                raise RunFailed("model_busy")
            if serving.get("loaded") is False:
                raise RunFailed("model_load_failed")
        finally:
            if producer is not None and not producer.done():
                # A timeout or shutdown: stop the generation itself, not just this wait.
                cancel_event.set()
                producer.cancel()
                await asyncio.wait({producer}, timeout = _CANCEL_GRACE_SECONDS)

            def release(*_: Any) -> None:
                activity.finish(request.scope)
                if mcp_thread is not None:
                    from core.inference.llama_cpp import forget_chats
                    from core.inference.tools import close_mcp_thread_sessions

                    # Off the loop: past the cleanup queue's cap a close runs inline.
                    loop.run_in_executor(None, close_mcp_thread_sessions, mcp_thread)
                    forget_chats(current_account_id(), [mcp_thread])
                if producer is None:
                    end_in_process_request(request.scope, answered = False)

            if producer is not None and not producer.done():
                # Its worker has not unwound yet: the model stays busy until it does.
                producer.add_done_callback(release)
            else:
                release()
            if holder is None and swap is not None and not cancel_event.is_set():
                await _restore_after_swap(swap, app)
            elif (
                holder is not None
                and carried is not None
                and holder.pending is swap
                and not _model_is_loaded(swap.model)
                and _model_is_loaded(carried.model)
            ):
                # This load failed and left the carried model in place: that swap still has to be put back.
                holder.pending = carried
    if cancel_event.is_set() and not serving.get("failed"):
        raise RunFailed("cancelled")
    body = getattr(response, "body", None)
    if body is None:
        raise RunFailed(None, "The model did not return a reply.")
    data = json.loads(bytes(body))
    if int(getattr(response, "status_code", 200)) >= 400:
        raise RunFailed(None, _error_text(data))
    choices = data.get("choices") or [{}]
    message = choices[0].get("message") or {}
    content = steps.text if steps.parts else message.get("content") or ""
    if steps.parts:
        steps.flush_reasoning()
    if not content.strip() and not any(part["type"] == "text" for part in steps.parts):
        raise RunFailed("empty")
    return Answer(
        content = content,
        reasoning = "" if steps.parts else message.get("reasoning_content") or "",
        model = serving.get("model") or data.get("model") or None,
        checkpoint = serving.get("checkpoint"),
        gguf_variant = serving.get("gguf_variant"),
        provider = provider,
        chat_parent_id = chat_parent_id,
        steps = steps.parts,
        reasoning_durations = steps.reasoning_durations,
        replay = steps.replay,
        usage = data.get("usage"),
        session_id = tool_fields.get("session_id"),
        folder = folder,
    )


async def produce_collected(
    payload: Any,
    request: Request,
    owner_subject: str,
    cancel_event: threading.Event,
    provider: Optional[dict],
    stamp_progress: Callable[[], None],
    serving: dict,
    steps: _ToolSteps,
    answered: Optional[Callable[[], None]] = None,
) -> Any:
    from fastapi.responses import StreamingResponse

    from core.inference.llama_keepwarm import end_in_process_request
    from routes.inference import (
        _relay_split_thinking,
        _responses_should_parse_think_markers,
        get_llama_cpp_backend,
        produce_openai_chat_completions,
    )

    reply = None
    if getattr(payload, "_scheduled_skill_names", None) is not None:
        from core.inference.skills import set_skill_scope
        set_skill_scope(payload._scheduled_skill_names)
    try:
        reply = await produce_openai_chat_completions(
            payload,
            request,
            owner_subject,
            cancel_on_disconnect = False,
        )
        if isinstance(reply, StreamingResponse):
            reply.body_iterator = _stamping_progress(
                reply.body_iterator,
                stamp_progress,
                serving if provider is None else None,
            )
            reply.body_iterator = _relay_split_thinking(
                reply.body_iterator,
                payload.stop,
                parse_thinking = (
                    payload.enable_thinking is not False
                    if provider is not None
                    else _responses_should_parse_think_markers(payload, get_llama_cpp_backend())
                ),
            )
            cancelled = cancel_event.is_set()
            reply = await _collected_reply(reply, payload.model, steps)
            serving["failed"] = not cancelled and int(reply.status_code) >= 400
        if provider is None:
            serving.update(_serving_checkpoint())
        if answered is not None and int(getattr(reply, "status_code", 200)) < 400:
            answered()
        return reply
    finally:
        end_in_process_request(
            request.scope,
            answered = reply is not None and int(getattr(reply, "status_code", 200)) < 400,
        )


def _serving_checkpoint() -> dict:
    """The model that answered, as Chat names it: read in the producer's task, where its slot was routed."""
    from routes.inference import _loaded_slot_ident, get_llama_cpp_backend

    llama = get_llama_cpp_backend()
    variant = getattr(llama, "hf_variant", None) if getattr(llama, "is_loaded", False) else None
    return {"checkpoint": _loaded_slot_ident(), "gguf_variant": variant or None}


def _project_or_none(project_id: Optional[str]) -> Optional[str]:
    from storage import studio_db
    return project_id if project_id and studio_db.get_chat_project(project_id) else None


def save_chat(task: dict, run: dict, answer: Answer, started_at: int, finished_at: int) -> str:
    from storage import studio_db

    target = _target_chat(task)
    if target is not None:
        thread_id = target["id"]
        user_message_id, answer_message_id = db.message_ids_for_run(run["id"])
        messages = studio_db.list_chat_messages(thread_id)
        # Under the turns the model read, even if the chat moved on while it answered.
        if any(message["id"] == answer.chat_parent_id for message in messages):
            parent_id = answer.chat_parent_id
        else:
            branch = _shown_branch(messages)
            parent_id = branch[-1]["id"] if branch else None
    else:
        thread_id = db.chat_id_for_run(run["id"])
        user_message_id, answer_message_id = str(uuid.uuid4()), str(uuid.uuid4())
        parent_id = None
    # After the prompt even within one millisecond, which the message order relies on.
    answered_at = max(finished_at, started_at + 1)
    model = answer.model or ""
    checkpoint = answer.checkpoint or model
    if target is None:
        _new_run_chat(task, thread_id, checkpoint, answer, started_at, answered_at)
    parts, metadata = _answer_parts(task, run, answer, checkpoint, model, started_at, answered_at)
    source = {"taskId": task["id"], "runId": run["id"]}
    try:
        studio_db.sync_chat_messages(
            thread_id,
            [
                {
                    "id": user_message_id,
                    "threadId": thread_id,
                    "parentId": parent_id,
                    "role": "user",
                    "content": [{"type": "text", "text": task["prompt"]}],
                    "metadata": {"scheduledTask": source},
                    "createdAt": started_at,
                },
                {
                    "id": answer_message_id,
                    "threadId": thread_id,
                    "parentId": user_message_id,
                    "role": "assistant",
                    "content": parts,
                    "metadata": metadata,
                    "createdAt": answered_at,
                },
            ],
            return_rows = False,
        )
    except Exception:
        # Never leave an empty chat behind.
        if target is None:
            _discard_chat(thread_id)
        raise
    return thread_id


def _new_run_chat(
    task: dict, thread_id: str, checkpoint: str, answer: Answer, started_at: int, answered_at: int
) -> None:
    from storage import studio_db
    studio_db.upsert_chat_thread(
        {
            "id": thread_id,
            "title": task["title"],
            "modelType": "base",
            "modelId": checkpoint,
            "modelGgufVariant": answer.gguf_variant,
            "createdAt": started_at,
            "updatedAt": answered_at,
            "scheduledTaskId": task["id"],
            "projectId": _project_or_none(task.get("projectId")),
            "archived": bool(task.get("archiveSuccessful")),
        }
    )


def _answer_parts(
    task: dict,
    run: dict,
    answer: Answer,
    checkpoint: str,
    model: str,
    started_at: int,
    answered_at: int,
) -> tuple[list[dict], dict]:
    source = {"scheduledTask": {"taskId": task["id"], "runId": run["id"]}}
    return answer_parts(answer, source, checkpoint, model, started_at, answered_at)


def answer_parts(
    answer: Answer, source: dict, checkpoint: str, model: str, started_at: int, answered_at: int
) -> tuple[list[dict], dict]:
    parts: list[dict] = []
    metadata: dict = {
        **source,
        "responseDetails": {
            "modelId": checkpoint,
            "modelLabel": model,
            "responseModelId": model,
            **(
                {
                    "providerId": answer.provider["id"],
                    "providerName": answer.provider["display_name"],
                    "providerType": answer.provider["provider_type"],
                }
                if answer.provider
                else {"providerName": "Local model", "providerType": "local"}
            ),
            "startedAt": started_at,
            "finishedAt": answered_at,
            "durationMs": answered_at - started_at,
            "toolCalls": [part["toolName"] for part in answer.steps if part["type"] == "tool-call"],
        },
    }
    if answer.session_id:
        metadata["responseDetails"].update(sessionId = answer.session_id, folder = answer.folder)
    if answer.reasoning.strip():
        parts.append({"type": "reasoning", "text": answer.reasoning})
        seconds = max(0, round((answered_at - started_at) / 1000))
        metadata.update(reasoningDuration = seconds, reasoningDurations = [seconds])
    elif answer.reasoning_durations:
        metadata.update(
            reasoningDuration = sum(answer.reasoning_durations),
            reasoningDurations = answer.reasoning_durations,
        )
    metadata.update(answer.replay)
    usage = answer.usage
    if isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
        if not isinstance(details, dict):
            details = {}
        cached = details.get("cached_tokens")
        written = usage.get("cache_creation_input_tokens")
        prior = usage.get("prior_tool_prompts") or {}
        counts = {
            "priorToolInput": prior.get("input"),
            "priorToolCache": prior.get("cached"),
            "promptTokens": usage.get("prompt_tokens"),
            "completionTokens": usage.get("completion_tokens"),
            "totalTokens": usage.get("total_tokens"),
            "contextTokens": usage.get("context_tokens"),
            "cachedTokens": cached if cached is not None else usage.get("cache_read_input_tokens"),
            "cacheWriteTokens": written
            if written is not None
            else details.get("cache_write_tokens"),
            "cacheWriteHourTokens": hour_cache_writes(usage) or None,
            "largestPromptTokens": usage.get("largest_prompt_tokens"),
        }
        reported = {k: v for k, v in counts.items() if type(v) is int and v >= 0}
        if not reported.keys().isdisjoint(("promptTokens", "completionTokens", "totalTokens")):
            metadata["contextUsage"] = {"modelId": model, **reported}
            if usage.get("speed") == "fast":
                metadata["contextUsage"]["speed"] = "fast"
    parts.extend(answer.steps)
    if answer.content.strip() or not answer.steps:
        parts.append({"type": "text", "text": answer.content})
    parts.extend(_search_sources(answer.steps))
    return parts, metadata


def _discard_chat(thread_id: str) -> None:
    from storage import studio_db
    try:
        studio_db.delete_chat_threads([thread_id])
    except Exception:
        logger.exception("scheduled_tasks.discard_chat_failed")


def _discard_run(run_id: str) -> None:
    try:
        db.discard_run(run_id)
    except Exception:
        logger.exception("scheduled_tasks.discard_chat_failed")


class ScheduledTaskScheduler:
    def __init__(self, app: Any) -> None:
        _schedulers.add(self)
        self.app = app
        self.worker_id = uuid.uuid4().hex
        self._task: Optional[asyncio.Task] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        # Made in start(): an asyncio.Event is bound to its loop, and a second lifespan may run on another.
        self._wake: Optional[asyncio.Event] = None
        self._stopping = False
        self._active: Optional[_ActiveRun] = None
        self._last_account: Optional[str] = None
        self._due: Optional[int] = None
        self._swap = SwapHolder()
        self._swap_account: Optional[AccountContext] = None

    def start(self) -> None:
        if self._task is not None:
            return
        self._stopping = False
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self._task = asyncio.create_task(self._run_loop(), name = "scheduled-task-scheduler")

    async def stop(self) -> None:
        self._stopping = True
        self.wake()
        active = self._active
        if active is not None:
            active.cancel_event.set()
        task, self._task = self._task, None
        if task is None:
            return
        done, _ = await asyncio.wait({task}, timeout = _STOP_GRACE_SECONDS)
        if not done:
            task.cancel()
            await asyncio.wait({task}, timeout = _STOP_GRACE_SECONDS)

    def wake(self) -> None:
        """Re-check what is due now. Safe from any thread: sync routes run in a pool."""
        loop, event = self._loop, self._wake
        if loop is None or event is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(event.set)

    def cancel_task_run(
        self,
        task_id: str,
        account_id: Optional[str] = None,
    ) -> None:
        active = self._active
        account_id = current_account_id() if account_id is None else account_id
        if active is not None and active.task_id == task_id and active.account_id == account_id:
            active.cancel_event.set()

    def cancel_account(self, account_id: str) -> None:
        active = self._active
        if active is not None and active.account_id == account_id:
            active.cancel_event.set()

    async def _run_loop(self) -> None:
        while not self._stopping:
            # Cleared before looking, so a wake that lands while this pass runs is not lost.
            self._wake.clear()
            try:
                claimed = await asyncio.to_thread(self._claim)
                if claimed is not None:
                    account, task, run = claimed
                    # Shutdown began after the claim: give it back. Past here nothing awaits before the run is active.
                    if self._stopping:
                        await asyncio.to_thread(self._release, account, task, run)
                        return
                    swapped_by = self._swap_account
                    if swapped_by is not None and swapped_by.account_id != account.account_id:
                        await self._restore_swap()
                    await arun_as(account, self._execute(account, task, run))
                    if self._swap.pending is not None:
                        self._swap_account = account
                    continue
                await self._restore_swap()
                # Sleep until the next run is due (APScheduler, Celery beat); wake() cuts it short on any change.
                delay = _POLL_SECONDS
                if self._due is not None:
                    delay = min(delay, max(_MIN_SLEEP_SECONDS, (self._due - db.now_ms()) / 1000))
            except asyncio.CancelledError:
                raise
            except Exception:
                # Never escape the loop: that would stop every schedule for the life of the process.
                logger.exception("scheduled_tasks.loop_iteration_failed")
                delay = 5.0
            if self._stopping:
                return
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout = delay)

    async def _restore_swap(self) -> None:
        swap, account = self._swap.pending, self._swap_account
        self._swap.pending = self._swap_account = None
        if swap is None or self._stopping:
            return
        from core.inference.llama_keepwarm import unattended_activity

        with unattended_activity():
            if account is None:
                await _restore_after_swap(swap, self.app)
            else:
                await arun_as(account, _restore_after_swap(swap, self.app))

    async def _yield_to_inference(self, cancel_event: threading.Event) -> None:
        from core.inference.llama_keepwarm import inference_in_flight
        deadline = asyncio.get_running_loop().time() + _YIELD_SECONDS
        while (
            inference_in_flight()
            and not cancel_event.is_set()
            and not self._stopping
            and asyncio.get_running_loop().time() < deadline
        ):
            await asyncio.sleep(_YIELD_POLL_SECONDS)

    async def _wait_out_start(self, task: dict, cancel_event: threading.Event) -> None:
        from core.inference.llama_keepwarm import (
            STARTED_AT,
            attended_stamp,
            idle_for,
            inference_in_flight,
        )

        def fresh() -> bool:
            return (
                attended_stamp() == STARTED_AT
                and not idle_for(_AWAY_SECONDS)
                and not inference_in_flight()
                and not cancel_event.is_set()
                and not self._stopping
            )

        if not fresh():
            return
        try:
            _, _, loads = await asyncio.to_thread(
                _model_fields, task.get("model"), bool(task.get("allowModelLoad"))
            )
        except RunFailed:
            return
        while loads and fresh():
            await asyncio.sleep(_YIELD_POLL_SECONDS)

    def _accounts(self) -> list[AccountContext]:
        accounts = job_accounts()
        for index, account in enumerate(accounts):
            if account.account_id == self._last_account:
                return accounts[index + 1 :] + accounts[: index + 1]
        return accounts

    def _claim(self) -> Optional[tuple[AccountContext, dict, dict]]:
        """One pass, one read per account: claim the next due run, else note in ``_due`` when one is."""
        now = db.now_ms()
        self._due = None
        for account in self._accounts():
            if self._stopping:
                return None
            try:
                claimed, due = run_as(
                    account, db.poll, now, now - _STALE_RUN_MS, self.worker_id, next_run_for
                )
            except Exception:
                logger.exception("scheduled_tasks.claim_failed_for_account")
                continue
            if claimed is not None:
                # stop() cannot cancel this thread, so give the claim back here; its occurrence runs at next start.
                if self._stopping:
                    self._release(account, *claimed)
                    return None
                self._last_account = account.account_id
                return (account, *claimed)
            if due is not None and (self._due is None or due < self._due):
                self._due = due
        return None

    def _release(self, account: AccountContext, task: dict, run: dict) -> None:
        try:
            run_as(account, db.release_claim, run["id"], self.worker_id, task["nextRunAt"])
        except Exception:
            logger.exception("scheduled_tasks.release_failed")

    async def _heartbeat(self, run_id: str) -> None:
        while True:
            await asyncio.sleep(_HEARTBEAT_SECONDS)
            with contextlib.suppress(Exception):
                await asyncio.to_thread(db.heartbeat, run_id, self.worker_id)

    async def _execute(self, account: AccountContext, task: dict, run: dict) -> None:
        cancel_event = threading.Event()
        self._active = _ActiveRun(account.account_id, task["id"], run["id"], cancel_event)
        heartbeat = asyncio.create_task(self._heartbeat(run["id"]))
        started_at = run["startedAt"] or db.now_ms()
        outcome: dict[str, Any] = {"status": "failed"}
        saving = False
        try:
            if not await asyncio.to_thread(self._still_wanted, account, task["id"]):
                outcome = {"status": "failed", "error_code": "cancelled"}
                return
            if run.get("source") == "schedule":
                await self._yield_to_inference(cancel_event)
                if not run.get("allowModelLoad"):
                    await self._wait_out_start(task, cancel_event)
                if cancel_event.is_set():
                    raise RunFailed("cancelled")
            answer = await generate_answer(self.app, task, run, cancel_event, self._swap)
            if not await asyncio.to_thread(db.task_exists, task["id"]):
                return
            saving = True
            thread_id = await asyncio.to_thread(
                save_chat, task, run, answer, started_at, db.now_ms()
            )
            outcome = {"status": "succeeded", "thread_id": thread_id, "model": answer.model}
        except RunFailed as failure:
            if self._stopping and failure.code == "cancelled":
                failure = RunFailed("interrupted")
            outcome = {
                "status": "failed",
                "error_code": failure.code,
                "error": failure.message,
            }
        except asyncio.CancelledError:
            if _loop_cancelled(asyncio.current_task(), self._stopping):
                outcome = {"status": "failed", "error_code": "interrupted"}
                raise
            # This run's own cancel (the unload gate raises it while waiting): ends the run, not the loop.
            outcome = {
                "status": "failed",
                "error_code": "interrupted" if self._stopping else "cancelled",
            }
        except Exception as exc:
            logger.exception("scheduled_tasks.run_failed")
            outcome = {"status": "failed", "error": _error_text(str(exc))}
        finally:
            heartbeat.cancel()
            self._active = None
            # A chat stands only for a succeeded run; a failure removes it in the same transaction.
            discard = saving and outcome["status"] != "succeeded"
            settled = await self._settle(run["id"], {**outcome, "discard_chat": discard})
            if saving and settled is not True:
                await asyncio.to_thread(_discard_run, run["id"])

    @staticmethod
    def _still_wanted(account: AccountContext, task_id: str) -> bool:
        return db.task_exists(task_id) and any(
            entry.account_id == account.account_id for entry in job_accounts()
        )

    async def _settle(self, run_id: str, outcome: dict[str, Any]) -> Optional[bool]:
        for attempt in range(_SETTLE_ATTEMPTS):
            try:
                return await asyncio.to_thread(db.finish_run, run_id, self.worker_id, **outcome)
            except Exception:
                logger.exception("scheduled_tasks.finish_failed")
            if attempt + 1 < _SETTLE_ATTEMPTS:
                await asyncio.sleep(_SETTLE_RETRY_SECONDS)
        return None
