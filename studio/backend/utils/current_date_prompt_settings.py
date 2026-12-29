# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
import os
import re
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from utils.live_replies_prompt import is_live_replies_prompt
from utils.bool_settings import read_bool_setting, save_bool_setting

CURRENT_DATE_PROMPT_SETTING_KEY = "include_current_date_in_prompt"
CURRENT_DATE_PROMPT_PREFIX = "The current date is "
# Leads the turn: trailing, it made small models answer about the date (PR #12096).
CURRENT_DATE_UPDATE_PREFIX = "[Current date: "
CURRENT_DATE_UPDATE_NOTE_RE = re.compile(
    rf"^\s*{re.escape(CURRENT_DATE_UPDATE_PREFIX)}[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}\]\s*"
)
CURRENT_DATE_PROMPT_LINE_RE = re.compile(
    rf"(?m)^{re.escape(CURRENT_DATE_PROMPT_PREFIX)}[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}\.(?=\r?$)"
)
# On by default: date-blind models assume their training cutoff.
DEFAULT_CURRENT_DATE_PROMPT_ENABLED = True
CURRENT_DATE_TIMEZONE_HEADER = "x-unsloth-timezone"
CURRENT_DATE_TIMEZONE_OFFSET_HEADER = "x-unsloth-timezone-offset-minutes"
MAX_TIMEZONE_OFFSET_MINUTES = 14 * 60


def contains_current_date_prompt_line(text: str) -> bool:
    return CURRENT_DATE_PROMPT_LINE_RE.search(text) is not None


def replace_current_date_prompt_lines(text: str, date_line: str) -> str:
    return CURRENT_DATE_PROMPT_LINE_RE.sub(date_line, text)


def strip_current_date_prompt_lines(text: str) -> str:
    if not contains_current_date_prompt_line(text):
        return text
    return "".join(
        line
        for line in text.splitlines(keepends = True)
        if not CURRENT_DATE_PROMPT_LINE_RE.fullmatch(line.rstrip("\r\n"))
    ).strip()


def get_current_date_prompt_enabled() -> bool:
    return read_bool_setting(CURRENT_DATE_PROMPT_SETTING_KEY, DEFAULT_CURRENT_DATE_PROMPT_ENABLED)


def set_current_date_prompt_enabled(value: Any) -> bool:
    return save_bool_setting(
        CURRENT_DATE_PROMPT_SETTING_KEY,
        value,
        "Include current date in prompt must be true or false.",
    )


def _request_local_date(request: Any, now: datetime | None = None) -> date:
    instant = now or datetime.now(timezone.utc)
    try:
        headers = request.headers
    except Exception:
        return instant.astimezone().date()

    timezone_name = str(headers.get(CURRENT_DATE_TIMEZONE_HEADER) or "").strip()
    if timezone_name and len(timezone_name) <= 64:
        try:
            return instant.astimezone(ZoneInfo(timezone_name)).date()
        except (ValueError, ZoneInfoNotFoundError, OSError):
            pass

    try:
        offset_minutes = int(headers.get(CURRENT_DATE_TIMEZONE_OFFSET_HEADER, ""))
    except (TypeError, ValueError):
        return instant.astimezone().date()
    if abs(offset_minutes) > MAX_TIMEZONE_OFFSET_MINUTES:
        return instant.astimezone().date()
    browser_zone = timezone(timedelta(minutes = -offset_minutes))
    return instant.astimezone(browser_zone).date()


def current_date_prompt_line(today: date | None = None, request: Any = None) -> str:
    if not get_current_date_prompt_enabled():
        return ""
    resolved_date = today or _request_local_date(request)
    return f"{CURRENT_DATE_PROMPT_PREFIX}{resolved_date.isoformat()}."


_PROBE_SYSTEM = "UNSLOTH_DATE_PROBE_SYSTEM"
_PROBE_USER = "UNSLOTH_DATE_PROBE_USER"
# Stand-ins for control tokens, to detect a default that carries one.
_PROBE_SPECIAL_TOKENS = {
    f"{name}_token": f"UNSLOTH_DATE_PROBE_{name.upper()}"
    for name in ("bos", "eos", "pad", "unk", "sep", "cls", "mask")
}
# A caller's template kwarg with one of these names would collide.
PROBE_RENDER_KEYS = frozenset(
    {"messages", "tools", "documents", "add_generation_prompt", *_PROBE_SPECIAL_TOKENS}
)
PROBE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "probe",
            "description": "Probe.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


def _compile_probe(chat_template: str, today: date):
    from core.inference.chat_template_helpers import chat_template_tojson

    from jinja2.exceptions import TemplateError
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise TemplateError(message)

    class _GenerationTag(Extension):
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(["name:endgeneration"], drop_needle = True)

    # Match transformers' syntax; a generation block is transparent in this text-only probe.
    env = ImmutableSandboxedEnvironment(
        trim_blocks = True,
        lstrip_blocks = True,
        extensions = [_GenerationTag, "jinja2.ext.loopcontrols"],
    )
    env.filters["tojson"] = chat_template_tojson
    env.globals["raise_exception"] = raise_exception
    # The user's day, so a self-dating default is dated for them.
    env.globals["strftime_now"] = today.strftime
    return env.from_string(chat_template)


def _render_probe(template, messages: list[dict], tools: list | None, controls: dict) -> str:
    return template.render(
        messages = messages,
        tools = tools,
        documents = None,
        add_generation_prompt = False,
        **_PROBE_SPECIAL_TOKENS,
        **controls,
    )


def _is_whitespace_normalized_substring(value: str, container: str) -> bool:
    return " ".join(value.split()) in " ".join(container.split())


@lru_cache(maxsize = 16)
def template_accepts_followup_system(
    chat_template: str | None, date_line: str, controls: tuple
) -> bool:
    """A second system turn must survive replay and eviction of the preceding exchange."""
    if not chat_template:
        return False
    try:
        today = date.fromisoformat(date_line[len(CURRENT_DATE_PROMPT_PREFIX) : -1])
        template = _compile_probe(chat_template, today)
        history = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
        for turns in (history, []):
            messages = [
                {"role": "system", "content": date_line},
                *turns,
                {"role": "system", "content": _PROBE_SYSTEM},
                {"role": "user", "content": _PROBE_USER},
            ]
            rendered = _render_probe(template, messages, None, dict(controls))
            before, after = rendered.split(_PROBE_SYSTEM)
            if (
                date_line not in before
                or _PROBE_USER not in after
                or (turns and "Hello" not in before)
            ):
                return False
    except Exception:
        return False
    return True


@lru_cache(maxsize = 16)
def template_system_turn(
    chat_template: str | None,
    today: date,
    tools: bool = False,
    controls: tuple = (),
) -> tuple[bool, str | None]:
    """Default is "" if absent or unrenderable; None when no system turn reproduces it."""
    if not chat_template:
        return True, ""
    catalog = PROBE_TOOLS if tools else None
    kwargs = dict(controls)
    renders_chat = False
    prefix = None
    try:
        template = _compile_probe(chat_template, today)
    except Exception:
        return True, ""
    # Some templates read text only from content parts.
    for content in (lambda text: text, lambda text: [{"type": "text", "text": text}]):
        user = {"role": "user", "content": content(_PROBE_USER)}

        def render(system: str | None) -> str:
            turns = [{"role": "system", "content": content(system)}] if system is not None else []
            return _render_probe(template, [*turns, user], catalog, kwargs)

        try:
            bare = render(None)
        except Exception:
            continue
        renders_chat = True
        try:
            with_system = render(_PROBE_SYSTEM)
        except Exception:
            continue
        if with_system.count(_PROBE_SYSTEM) != 1:
            continue
        head, tail = with_system.split(_PROBE_SYSTEM)
        without_system = head + tail
        if _is_whitespace_normalized_substring(bare, without_system):
            return True, ""
        if prefix is None:
            try:
                prefix = _render_probe(template, [], catalog, kwargs)
            except Exception:
                # A template that reads messages[0] cannot render no chat: take what both renders open with.
                prefix = os.path.commonprefix([bare, head])
        # Text before any message (BOS, GLM's [gMASK]<sop>) is no turn.
        fixed = len(prefix) if bare.startswith(prefix) and head.startswith(prefix) else 0
        if fixed and _is_whitespace_normalized_substring(bare[fixed:], without_system[fixed:]):
            return True, ""
        if len(bare) <= len(without_system) or not bare.startswith(head) or not bare.endswith(tail):
            # Replaying would silently replace the native default with the date: non-replayable.
            return True, None
        default = bare[len(head) : len(bare) - len(tail)]
        try:
            replayed = render(default)
        except Exception:
            replayed = None
        # Replayed as text, a control token would no longer be one.
        carries_token = any(token in default for token in _PROBE_SPECIAL_TOKENS.values())
        return True, (default.strip() if replayed == bare and not carries_token else None)
    return not renders_chat, ("" if not renders_chat else None)


@lru_cache(maxsize = 16)
def template_system_text(
    chat_template: str | None,
    today: date,
    tools: bool = False,
    controls: tuple = (),
) -> tuple[bool, bool]:
    """Returns (template writes today's date, template puts system text in the user turn)."""
    if not chat_template:
        return False, False
    catalog = PROBE_TOOLS if tools else None
    try:
        days = [_compile_probe(chat_template, d) for d in (today, today + timedelta(days = 1))]
    except Exception:
        return False, False
    for content in (lambda text: text, lambda text: [{"type": "text", "text": text}]):
        turns = [
            {"role": "system", "content": content(_PROBE_SYSTEM)},
            {"role": "user", "content": content(_PROBE_USER)},
        ]
        try:
            rendered, tomorrow = (_render_probe(t, turns, catalog, dict(controls)) for t in days)
            between, _ = rendered.split(_PROBE_SYSTEM, 1)[1].split(_PROBE_USER, 1)
        except Exception:
            continue
        return rendered != tomorrow, not between.strip()
    return False, False


def _server_date() -> date:
    return date.today()


def template_dates_itself(
    chat_template: str | None,
    today: date,
    tools: bool = False,
    controls: tuple = (),
) -> bool:
    """The engine dates from the server's clock, so the user's day must match it."""
    return (
        today == _server_date() and template_system_text(chat_template, today, tools, controls)[0]
    )


def studio_system_text(text: str) -> tuple[str, str] | None:
    """(date line, live replies guide) of a system text that holds only one or both of them."""
    date_line, more, guide = text.partition("\n\n")
    if not CURRENT_DATE_PROMPT_LINE_RE.fullmatch(date_line):
        date_line, guide = "", text
    elif not more:
        return date_line, ""
    return (date_line, guide) if is_live_replies_prompt(guide) else None


def _leading_studio_text(messages: list) -> tuple[str, str] | None:
    if len(messages) < 2:
        return None
    if messages[0].get("role") != "system" or messages[1].get("role") != "user":
        return None
    content = messages[0].get("content")
    if isinstance(content, list):
        part = content[0] if len(content) == 1 else None
        content = part.get("text") if isinstance(part, dict) else None
    return studio_system_text(content) if isinstance(content, str) else None


def leading_date_turn(messages: list) -> str | None:
    """The ISO date when the chat opens with a system turn that is only the date line, with or
    without the live replies guide, before a user turn."""
    date_line, _ = _leading_studio_text(messages) or ("", "")
    return date_line[len(CURRENT_DATE_PROMPT_PREFIX) : -1] or None


def date_as_own_turns(messages: list, chat_template: str | None) -> list:
    """Gemma 3 answers about a date in the user turn, so give a folded date its own exchange."""
    if not isinstance(chat_template, str):
        return messages
    date_line, guide = _leading_studio_text(messages) or ("", "")
    if not date_line:
        return messages
    iso = date_line[len(CURRENT_DATE_PROMPT_PREFIX) : -1]
    parts = isinstance(messages[0]["content"], list)
    try:
        in_user_turn = template_system_text(chat_template, date.fromisoformat(iso))[1]
    except ValueError:
        return messages
    if not in_user_turn:
        return messages
    said, answer, rest = (
        [{"type": "text", "text": text}] if parts else text
        for text in (f"Today's date is {iso}.", "Understood.", guide)
    )
    return [
        *([{**messages[0], "content": rest}] if guide else []),
        {"role": "user", "content": said},
        {"role": "assistant", "content": answer},
        *messages[1:],
    ]


def strip_current_date_update_note(text: str) -> str:
    return CURRENT_DATE_UPDATE_NOTE_RE.sub("", text)
