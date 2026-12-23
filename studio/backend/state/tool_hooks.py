# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner-written tool rules: allow, ask or deny a call before it runs, matched on tool name and arguments.

Deny beats ask beats allow. Deny and ask hold under Full access and in every account; allow only lifts
the approval prompt, never the OS sandbox, and only in the owner's own chats.
"""

from __future__ import annotations

import contextvars
import fnmatch
import re
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Iterator, Optional

TOOL_HOOKS_SETTING_KEY = "tool_hooks"
EVENTS = ("pre_tool_use",)
ACTIONS = ("allow", "ask", "deny")
SCOPES = ("global", "model", "project")
MAX_RULES = 200
MAX_TEXT = 1000
# Longer argument text is matched on its head; a deny pattern past it would not see the tail.
MAX_SUBJECT_CHARS = 200_000
_RANK = {"allow": 0, "ask": 1, "deny": 2}

DENIED_MESSAGE = 'This tool call was blocked by the tool rule "{name}", so nothing ran.'
UNANSWERABLE_MESSAGE = (
    'The tool rule "{name}" needs your approval for this call, and this request can\'t show an '
    "approval card, so nothing ran."
)


@dataclass(frozen = True)
class HookVerdict:
    action: str
    rule_id: str
    rule_name: str


@dataclass(frozen = True)
class _Rule:
    id: str
    name: str
    tool: tuple[str, ...]
    field: str
    pattern: Optional[re.Pattern]
    action: str
    scope: str
    scope_value: str


_lock = threading.Lock()
_cache: Optional[tuple[_Rule, ...]] = None
# Whether this request's stream can show an approval card; Full access sends confirm_tool_calls=false.
_card_channel: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "tool_hooks_card_channel", default = False
)


def set_card_channel(available: bool) -> None:
    """Called by the chat routes once they know whether the client renders approval cards."""
    _card_channel.set(bool(available))


def _text(
    value: Any,
    label: str,
    number: int,
    *,
    required: bool = False,
) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValueError(f"Rule {number}: {label} must be text.")
    value = value.strip()
    if len(value) > MAX_TEXT:
        raise ValueError(f"Rule {number}: {label} is longer than {MAX_TEXT} characters.")
    if required and not value:
        raise ValueError(f"Rule {number}: {label} is required.")
    return value


def _choice(value: Any, options: tuple[str, ...], label: str, number: int, default: str) -> str:
    if value is None or value == "":
        return default
    if not isinstance(value, str) or value.strip().lower() not in options:
        raise ValueError(f"Rule {number}: {label} must be one of {', '.join(options)}.")
    return value.strip().lower()


def normalize_rules(value: Any) -> list[dict[str, Any]]:
    """Validates a rule list from the settings page; raises ValueError with a message for the user."""
    if not isinstance(value, list):
        raise ValueError("Tool rules must be a list.")
    if len(value) > MAX_RULES:
        raise ValueError(f"At most {MAX_RULES} tool rules.")
    rules: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, item in enumerate(value, 1):
        if not isinstance(item, dict):
            raise ValueError(f"Rule {number} must be an object.")
        rule_id = _text(item.get("id"), "id", number) or uuid.uuid4().hex[:12]
        if rule_id in seen:
            rule_id = uuid.uuid4().hex[:12]
        seen.add(rule_id)
        tool = _text(item.get("tool"), "tool", number) or "*"
        pattern = _text(item.get("pattern"), "pattern", number)
        if pattern:
            try:
                re.compile(pattern, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(
                    f"Rule {number}: pattern is not a valid regular expression ({exc})."
                ) from None
        scope = _choice(item.get("scope"), SCOPES, "scope", number, "global")
        scope_value = _text(
            item.get("scope_value"), "scope value", number, required = scope != "global"
        )
        enabled = item.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"Rule {number}: enabled must be true or false.")
        rules.append(
            {
                "id": rule_id,
                "name": _text(item.get("name"), "name", number),
                "enabled": enabled,
                "event": _choice(item.get("event"), EVENTS, "event", number, "pre_tool_use"),
                "tool": tool,
                "field": _text(item.get("field"), "field", number),
                "pattern": pattern,
                "action": _choice(item.get("action"), ACTIONS, "action", number, "ask"),
                "scope": scope,
                "scope_value": scope_value if scope != "global" else "",
            }
        )
    return rules


def get_tool_hooks() -> list[dict[str, Any]]:
    """Raises when the store cannot be read, so the settings page never shows an empty list for it."""
    from storage.studio_db import get_app_setting
    from utils.account_context import OWNER, run_as

    value = run_as(OWNER, get_app_setting, TOOL_HOOKS_SETTING_KEY, None)
    if not isinstance(value, list):
        return []
    try:
        return normalize_rules(value)
    except ValueError:
        # A hand-edited store: keep the rules that still read, drop the rest.
        kept = []
        for item in value:
            try:
                kept.extend(normalize_rules([item]))
            except ValueError:
                continue
        return kept


def set_tool_hooks(value: Any) -> list[dict[str, Any]]:
    from storage.studio_db import upsert_app_settings
    from utils.account_context import OWNER, run_as

    rules = normalize_rules(value)
    run_as(OWNER, upsert_app_settings, {TOOL_HOOKS_SETTING_KEY: rules})
    invalidate()
    return rules


def invalidate() -> None:
    global _cache
    with _lock:
        _cache = None


def _compile(rules: list[dict[str, Any]]) -> tuple[_Rule, ...]:
    compiled = []
    for rule in rules:
        if not rule["enabled"] or rule["event"] != "pre_tool_use":
            continue
        compiled.append(
            _Rule(
                id = rule["id"],
                name = rule["name"] or rule["tool"],
                tool = tuple(part.strip() for part in rule["tool"].split("|") if part.strip())
                or ("*",),
                field = rule["field"],
                pattern = re.compile(rule["pattern"], re.IGNORECASE) if rule["pattern"] else None,
                action = rule["action"],
                scope = rule["scope"],
                scope_value = rule["scope_value"],
            )
        )
    return tuple(compiled)


def _active_rules() -> tuple[_Rule, ...]:
    global _cache
    with _lock:
        if _cache is not None:
            return _cache
    try:
        rules = _compile(get_tool_hooks())
    except Exception:  # noqa: BLE001 - an unreadable store adds no rule, as before this feature
        return ()
    with _lock:
        _cache = rules
    return rules


def _strings(value: Any, depth: int = 0) -> Iterator[str]:
    if depth > 12:
        return
    if isinstance(value, str):
        yield value[:MAX_SUBJECT_CHARS]
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield str(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item, depth + 1)


def _tool_matches(rule: _Rule, name: str) -> bool:
    lowered = name.lower()
    return any(fnmatch.fnmatchcase(lowered, glob.lower()) for glob in rule.tool)


def _arguments_match(rule: _Rule, arguments: Any) -> bool:
    if rule.field:
        if not isinstance(arguments, dict) or rule.field not in arguments:
            return False
        subject = arguments[rule.field]
    else:
        subject = arguments
    if rule.pattern is None:
        return True
    return any(rule.pattern.search(text) for text in _strings(subject))


def _scope_matches(
    rule: _Rule, model: Optional[str], session_id: Optional[str], thread_id: Optional[str]
) -> bool:
    if rule.scope == "global":
        return True
    if rule.scope == "model":
        return bool(model) and fnmatch.fnmatchcase(str(model).lower(), rule.scope_value.lower())
    # A project's chats share session_id "project-<id>"; a lone chat's session is its thread.
    wanted = {rule.scope_value, f"project-{rule.scope_value}"}
    return bool(wanted & {session_id or "", thread_id or ""} - {""})


def _owner_chat() -> bool:
    from utils.account_context import is_owner_context, via_api_key_context
    try:
        return is_owner_context() and not via_api_key_context()
    except Exception:  # noqa: BLE001 - no account context reads as not the owner
        return False


def evaluate(
    name: str,
    arguments: Any,
    *,
    model: Optional[str] = None,
    session_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> Optional[HookVerdict]:
    """The strongest matching rule's verdict, or None when no rule matches."""
    if not isinstance(name, str) or not name:
        return None
    rules = _active_rules()
    if not rules:
        return None
    best: Optional[_Rule] = None
    for rule in rules:
        if best is not None and _RANK[rule.action] <= _RANK[best.action]:
            continue
        if (
            _tool_matches(rule, name)
            and _scope_matches(rule, model, session_id, thread_id)
            and _arguments_match(rule, arguments)
        ):
            best = rule
            if rule.action == "deny":
                break
    if best is None:
        return None
    if best.action == "allow" and not _owner_chat():
        # Allow widens what runs unasked: the owner's console only, as with trusted folders.
        return None
    return HookVerdict(best.action, best.id, best.name)


def denial(
    name: str,
    arguments: Any,
    *,
    confirm_tool_calls: bool,
    model: Optional[str] = None,
    session_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> Optional[str]:
    """The tool result for a call a rule stops outright, or None to carry on to the approval check."""
    verdict = evaluate(name, arguments, model = model, session_id = session_id, thread_id = thread_id)
    if verdict is None:
        return None
    if verdict.action == "deny":
        return DENIED_MESSAGE.format(name = verdict.rule_name)
    if verdict.action == "ask" and not (confirm_tool_calls or _card_channel.get()):
        return UNANSWERABLE_MESSAGE.format(name = verdict.rule_name)
    return None


def may_gate(name: str) -> bool:
    """Before the arguments are known: whether an ask or deny rule could stop a call to ``name``."""
    if not isinstance(name, str) or not name:
        return False
    return any(rule.action != "allow" and _tool_matches(rule, name) for rule in _active_rules())


def asking_rule(
    name: str,
    arguments: Any,
    *,
    model: Optional[str] = None,
    session_id: Optional[str] = None,
    thread_id: Optional[str] = None,
) -> Optional[str]:
    """The name of the ask rule behind an approval card; the client never answers that card from memory."""
    verdict = evaluate(name, arguments, model = model, session_id = session_id, thread_id = thread_id)
    return verdict.rule_name if verdict is not None and verdict.action == "ask" else None
