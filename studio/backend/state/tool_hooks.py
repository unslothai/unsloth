# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Owner-written tool rules: ask before a call, or block it, matched on tool name and arguments.

Rules only restrict: they hold under Full access and in every account, and an unreadable store or a pattern
that runs too long restricts too. ``execute_tool`` enforces them; the tool loops check first to show a card.
"""

from __future__ import annotations

import contextvars
import fnmatch
import logging
import re
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Iterator, Optional

# Not stdlib re: a saved pattern must stop at MATCH_TIMEOUT_S instead of hanging the call.
import regex as _engine

logger = logging.getLogger(__name__)

TOOL_HOOKS_SETTING_KEY = "tool_hooks"
ACTIONS = ("ask", "deny")
MAX_RULES = 200
MAX_TEXT = 1000
# A pattern that backtracks past this counts as matched.
MATCH_TIMEOUT_S = 0.25

DENIED_MESSAGE = 'This tool call was blocked by the tool rule "{name}", so nothing ran.'
UNANSWERABLE_MESSAGE = (
    'The tool rule "{name}" needs your approval for this call, and this request can\'t show an '
    "approval card, so nothing ran."
)
# Their call is itself a card the user answers, so an ask rule adds nothing; deny still applies.
SELF_ASKING_TOOLS = frozenset({"ask_user", "connect_app"})
UNREADABLE_RULE_NAME = "tool rules could not be read"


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
    pattern: Any
    action: str
    project_id: str


_lock = threading.Lock()
_cache: Optional[tuple[_Rule, ...]] = None
_damaged = False
# Whether this request can show an approval card; None when no route said, so confirm_tool_calls decides.
_card_channel: contextvars.ContextVar[Optional[bool]] = contextvars.ContextVar(
    "tool_hooks_card_channel", default = None
)


def set_card_channel(available: bool) -> None:
    _card_channel.set(bool(available))


def _text(
    value: Any,
    label: str,
    number: int,
    *,
    strip: bool = True,
) -> str:
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValueError(f"Rule {number}: {label} must be text.")
    if strip:
        value = value.strip()
    if len(value) > MAX_TEXT:
        raise ValueError(f"Rule {number}: {label} is longer than {MAX_TEXT} characters.")
    return value


def _choice(value: Any, options: tuple[str, ...], label: str, number: int, default: str) -> str:
    if value is None or value == "":
        return default
    if not isinstance(value, str) or value.strip().lower() not in options:
        raise ValueError(f"Rule {number}: {label} must be one of {', '.join(options)}.")
    return value.strip().lower()


def _compile_pattern(pattern: str) -> Any:
    return _engine.compile(pattern, _engine.IGNORECASE)


def normalize_rules(value: Any) -> list[dict[str, Any]]:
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
        pattern = _text(item.get("pattern"), "pattern", number, strip = False)
        if not pattern.strip():
            pattern = ""
        if pattern:
            try:
                _compile_pattern(pattern)
            except _engine.error as exc:
                raise ValueError(
                    f"Rule {number}: pattern is not a valid regular expression ({exc})."
                ) from None
        enabled = item.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"Rule {number}: enabled must be true or false.")
        rules.append(
            {
                "id": rule_id,
                "name": _text(item.get("name"), "name", number),
                "enabled": enabled,
                "tool": tool,
                "field": _text(item.get("field"), "field", number),
                "pattern": pattern,
                "action": _choice(item.get("action"), ACTIONS, "action", number, "ask"),
                "project_id": _text(item.get("project_id"), "project", number),
            }
        )
    return rules


class DamagedRules(ValueError):
    """Stored rules that do not all read as rules: refused, never read as fewer rules.

    ``rules`` holds the ones that did read, so the settings page can show them for a save.
    """

    def __init__(
        self,
        message: str,
        rules: Optional[list[dict[str, Any]]] = None,
    ):
        super().__init__(message)
        self.rules = rules or []


def get_tool_hooks() -> list[dict[str, Any]]:
    """Raises when the store cannot be read, so the settings page never shows an empty list for it."""
    from storage.studio_db import get_app_settings
    from utils.account_context import OWNER, run_as

    stored = run_as(OWNER, get_app_settings, [TOOL_HOOKS_SETTING_KEY])
    if TOOL_HOOKS_SETTING_KEY not in stored:
        return []
    value = stored[TOOL_HOOKS_SETTING_KEY]
    if not isinstance(value, list):
        # Unparseable JSON reads as None; a newer Studio's shape would read as a dict.
        raise DamagedRules("The saved tool rules are damaged.")
    try:
        return normalize_rules(value)
    except ValueError:
        # A rule that no longer reads may have been a Block, so every call is refused
        # until a save replaces the list; the readable ones are only shown for that save.
        raise DamagedRules("The saved tool rules are damaged.", _readable_rules(value)) from None


def _readable_rules(value: list[Any]) -> list[dict[str, Any]]:
    readable = []
    for item in value:
        try:
            readable.extend(normalize_rules([item]))
        except ValueError:
            pass
    return readable


def set_tool_hooks(value: Any) -> list[dict[str, Any]]:
    from storage.studio_db import upsert_app_settings
    from utils.account_context import OWNER, run_as

    rules = normalize_rules(value)
    global _cache, _damaged
    with _lock:
        run_as(OWNER, upsert_app_settings, {TOOL_HOOKS_SETTING_KEY: rules})
        _cache = _compile(rules)
        _damaged = False
    return rules


def invalidate() -> None:
    global _cache
    with _lock:
        _cache = None


def _compile(rules: list[dict[str, Any]]) -> tuple[_Rule, ...]:
    compiled = []
    for rule in rules:
        if not rule["enabled"]:
            continue
        compiled.append(
            _Rule(
                id = rule["id"],
                name = rule["name"] or rule["tool"],
                tool = tuple(part.strip() for part in rule["tool"].split("|") if part.strip())
                or ("*",),
                field = rule["field"],
                pattern = _compile_pattern(rule["pattern"]) if rule["pattern"] else None,
                action = rule["action"],
                project_id = rule["project_id"],
            )
        )
    return tuple(compiled)


def _active_rules() -> Optional[tuple[_Rule, ...]]:
    """None when the store cannot be read, which callers refuse on: a block rule may be in it."""
    global _cache, _damaged
    # Read under the lock, so a save cannot land between the read and the cache write.
    with _lock:
        if _cache is None:
            try:
                _cache = _compile(get_tool_hooks())
                _damaged = False
            except DamagedRules:
                _damaged = True
                logger.warning("tool_hooks.damaged")
            except Exception:  # noqa: BLE001 - retried on the next call
                _damaged = False
                logger.warning("tool_hooks.read_failed", exc_info = True)
        return _cache


def _strings(value: Any) -> Iterator[str]:
    # A stack, not recursion: every level is matched, however deep the call nests it.
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, bool):
            yield "true" if item else "false"
        elif isinstance(item, (int, float)):
            yield str(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)


def _tool_matches(rule: _Rule, name: str) -> bool:
    lowered = str(name or "").lower()
    return any(fnmatch.fnmatchcase(lowered, glob.lower()) for glob in rule.tool)


def _pattern_matches(rule: _Rule, text: str) -> bool:
    try:
        return rule.pattern.search(text, timeout = MATCH_TIMEOUT_S, concurrent = True) is not None
    except TimeoutError:
        logger.warning("tool_hooks.pattern_timed_out rule=%s", rule.id)
        return True


SHELL_TOOLS = frozenset({"terminal"})
_COMMAND_BREAK = re.compile(r"&&|\|\||\$\(|[;&|\n()`{}]")
# `> log git push` and `2>&1 git push` still run `git push`. Taken out before the line is
# split, so the `&` of `2>&1` is not read as a separator.
_REDIRECTION = re.compile(
    r"(?<![\w=$])\d*(?:&>>?|>>|>&|<&|>\||<<<|<<-?|<>|>|<)\s*"
    r"(?:'[^']*'|\"(?:\\.|[^\"\\])*\"|&?[^\s;&|()<>'\"]+)?"
)
_LEADING_ASSIGNMENT = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*=(?:'[^']*'|\"(?:\\.|[^\"\\])*\"|[^\s'\"])*\s+"
)
# Words that run a later word as a command. Their options vary (`xargs -n 1`, `sudo -u root`,
# `timeout 5`), so every word after one is checked as the start of a command.
_RUNS_A_COMMAND = frozenset(
    {
        "sudo", "doas", "env", "command", "exec", "nohup", "time", "builtin", "nice", "ionice",
        "eval", "xargs", "timeout", "setsid", "stdbuf", "taskset", "chroot", "flock", "watch",
        "find", "parallel", "busybox", "sh", "bash", "zsh", "dash", "ksh", "fish",
        "coproc", "unbuffer", "caffeinate", "systemd-run", "runuser", "su", "pkexec", "strace",
        "ltrace", "valgrind", "xvfb-run", "firejail", "nsenter", "unshare", "chrt", "numactl",
        "if", "then", "else", "elif", "while", "until", "do", "!",
    }
)  # fmt: skip


# bash's $'...' decodes C escapes, so r$'\x6d' runs `rm`; $"..." is a plain "..." outside a locale.
_ANSI_C_QUOTE = re.compile(r"\$'((?:[^'\\]|\\.)*)'", re.S)
_ANSI_C_ESCAPE = re.compile(
    r"\\(x[0-9A-Fa-f]{1,2}|u[0-9A-Fa-f]{1,4}|U[0-9A-Fa-f]{1,8}|[0-7]{1,3}|c.|.)", re.S
)
_ANSI_C_SIMPLE = {
    "a": "\a",
    "b": "\b",
    "e": "\x1b",
    "E": "\x1b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
}


def _ansi_c_char(match: re.Match) -> str:
    code = match.group(1)
    if code[0] in "xuU":
        return chr(min(int(code[1:], 16), 0x10FFFF))
    if code[0] in "01234567":
        return chr(int(code, 8) & 0xFF)
    if code[0] == "c":
        return chr(ord(code[1]) & 0x1F)
    return _ANSI_C_SIMPLE.get(code, code)


def _decode_ansi_c(text: str) -> str:
    # bash ends the string at a decoded NUL, so rm$'\0junk' runs `rm`.
    text = _ANSI_C_QUOTE.sub(
        lambda m: _ANSI_C_ESCAPE.sub(_ansi_c_char, m.group(1)).split("\0", 1)[0], text
    )
    return text.replace('$"', '"')


def _plain_shell(text: str) -> str:
    # What the shell runs once it has dropped quotes, escapes and extra spacing.
    text = _decode_ansi_c(text)
    text = re.sub(r"\\\n", " ", text)
    text = re.sub(r"\\(.)", r"\1", text, flags = re.S)
    text = text.replace("'", "").replace('"', "")
    return re.sub(r"[ \t]+", " ", text).strip()


def _shell_forms(text: str) -> Iterator[str]:
    """Each command in a line as the shell would run it, so ``^git push`` and quoting both hold."""
    yield _plain_shell(text)
    for part in _COMMAND_BREAK.split(_REDIRECTION.sub(" ", text)):
        part = part.strip()
        while (lead := _LEADING_ASSIGNMENT.match(part)) is not None:
            part = part[lead.end() :]
        words = _plain_shell(part).split(" ")
        if not words[0]:
            continue
        yield " ".join(words)
        if words[0].rsplit("/", 1)[-1] in _RUNS_A_COMMAND:
            for start in range(1, len(words)):
                yield " ".join(words[start:])


# `{rm,-rf,x}` runs `rm -rf x`: bash turns pre{a,b}post into the words prea... preb...
_SHELL_WORD = re.compile(r"[^\s;&|()<>'\"`]+")
_MAX_BRACE_WORDS = 256


_BRACE_RANGE = re.compile(r"(-?\d+|[A-Za-z])\.\.(-?\d+|[A-Za-z])(?:\.\.(-?\d+))?")


def _brace_range(body: str) -> Optional[list[str]]:
    """`{1..3}`, `{a..e..2}`: the items bash writes, or None when it is not a range."""
    found = _BRACE_RANGE.fullmatch(body)
    if found is None:
        return None
    first, last, step = found[1], found[2], abs(int(found[3] or 1)) or 1
    numeric = first.lstrip("-").isdigit()
    if numeric != last.lstrip("-").isdigit():
        return None
    low, high = (int(first), int(last)) if numeric else (ord(first), ord(last))
    count = abs(high - low) // step + 1
    if count > _MAX_BRACE_WORDS:
        return None
    sign = 1 if high >= low else -1
    values = [low + sign * step * n for n in range(count)]
    return [str(v) for v in values] if numeric else [chr(v) for v in values]


def _brace_words(word: str) -> list[str]:
    depth, start, commas = 0, -1, []
    for i, char in enumerate(word):
        if char == "{" and (i == 0 or word[i - 1] != "$"):
            if depth == 0:
                start, commas = i, []
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0 and not commas and (items := _brace_range(word[start + 1 : i])):
                pre, post = word[:start], word[i + 1 :]
                words = [w for item in items for w in _brace_words(pre + item + post)]
                return [w for w in words if w][:_MAX_BRACE_WORDS]
            if depth == 0 and commas:
                pre, post = word[:start], word[i + 1 :]
                cuts = [start, *commas, i]
                words = []
                for left, right in zip(cuts, cuts[1:]):
                    words.extend(_brace_words(pre + word[left + 1 : right] + post))
                    if len(words) > _MAX_BRACE_WORDS:
                        break
                return [w for w in words if w][:_MAX_BRACE_WORDS]
        elif char == "," and depth == 1:
            commas.append(i)
    return [word]


def _expand_braces(text: str) -> str:
    return _SHELL_WORD.sub(lambda m: " ".join(_brace_words(m[0])), text)


_EXPANDED = "\x00"
_NAME_CHAR = re.compile(r"[A-Za-z0-9_]")


def _mask_expansions(text: str) -> str:
    # $(...), `...`, ${...} and $NAME become one marker: words the shell only writes at run time.
    out, i = [], 0
    while i < len(text):
        char, nxt = text[i], text[i + 1 : i + 2]
        if char == "$" and nxt in ("(", "{"):
            close, depth, j = ")" if nxt == "(" else "}", 1, i + 2
            while j < len(text) and depth:
                depth += (text[j] == nxt) - (text[j] == close)
                j += 1
            out.append(_EXPANDED)
            i = j
        elif char == "$" and nxt and (_NAME_CHAR.match(nxt) or nxt in "@*#?!-"):
            j = i + 2
            if _NAME_CHAR.match(nxt) and not nxt.isdigit():
                while j < len(text) and _NAME_CHAR.match(text[j]):
                    j += 1
            out.append(_EXPANDED)
            i = j
        elif char == "`":
            end = text.find("`", i + 1)
            out.append(_EXPANDED)
            i = len(text) if end < 0 else end + 1
        else:
            out.append(char)
            i += 1
    return "".join(out)


def _words_before_expansion(text: str) -> Iterator[str]:
    """The words of each command up to the first one the shell builds at run time."""
    masked = _mask_expansions(text)
    if _EXPANDED not in masked:
        return
    for form in _shell_forms(masked):
        if _EXPANDED in form:
            yield form[: form.index(_EXPANDED)]


def _could_start_match(rule: _Rule, lead: str) -> bool:
    # `git "$(printf push)"` runs git push: a match the rest of the line could complete counts.
    if not lead.strip():
        return True  # the command's name itself is decided at run time
    try:
        found = rule.pattern.search(lead, partial = True, timeout = MATCH_TIMEOUT_S, concurrent = True)
    except TimeoutError:
        return True
    return found is not None and found.start() < len(lead)


def _arguments_match(
    rule: _Rule,
    arguments: Any,
    shell: bool = False,
) -> bool:
    if rule.field:
        if not isinstance(arguments, dict) or rule.field not in arguments:
            return False
        arguments = arguments[rule.field]
    if rule.pattern is None:
        return True
    for text in _strings(arguments):
        if _pattern_matches(rule, text):
            return True
        if shell and any(_shell_line_matches(rule, line) for line in {text, _expand_braces(text)}):
            return True
    return False


def _shell_line_matches(rule: _Rule, line: str) -> bool:
    return any(_pattern_matches(rule, form) for form in _shell_forms(line)) or any(
        _could_start_match(rule, lead) for lead in _words_before_expansion(line)
    )


def _in_scope(rule: _Rule, session_id: Optional[str]) -> bool:
    # A project's chats share the session "project-<id>".
    return not rule.project_id or session_id == f"project-{rule.project_id}"


def evaluate(
    name: str,
    arguments: Any,
    *,
    session_id: Optional[str] = None,
) -> Optional[HookVerdict]:
    rules = _active_rules()
    if rules is None:
        return HookVerdict("deny", "", UNREADABLE_RULE_NAME)
    asked = None
    shell = str(name or "").lower() in SHELL_TOOLS
    for rule in rules:
        if rule.action == "ask" and (asked or name in SELF_ASKING_TOOLS):
            continue
        if (
            _in_scope(rule, session_id)
            and _tool_matches(rule, name)
            and _arguments_match(rule, arguments, shell)
        ):
            verdict = HookVerdict(rule.action, rule.id, rule.name)
            if rule.action == "deny":
                return verdict
            asked = verdict
    return asked


def denial(
    name: str,
    arguments: Any,
    *,
    confirm_tool_calls: bool,
    session_id: Optional[str] = None,
) -> Optional[str]:
    """The tool result for a call a rule stops outright, or None to carry on to the approval check."""
    from core.inference.llama_keepwarm import is_unattended

    cards = _card_channel.get()
    can_ask = not is_unattended() and (confirm_tool_calls if cards is None else cards)
    return execution_refusal(name, arguments, session_id = session_id, approved = can_ask)


def denied_message(verdict: HookVerdict) -> str:
    if verdict.rule_name == UNREADABLE_RULE_NAME and not verdict.rule_id:
        if _damaged:
            return (
                "Studio could not read the tool rules, so nothing ran. They are damaged: "
                "save the tool rules in Settings again to replace them."
            )
        return "Studio could not read the tool rules, so nothing ran. Try again."
    return DENIED_MESSAGE.format(name = verdict.rule_name)


def execution_refusal(
    name: str,
    arguments: Any,
    *,
    session_id: Optional[str] = None,
    approved: bool = False,
) -> Optional[str]:
    """Why the call must not run. An ask rule stops it too unless the user ``approved`` this call."""
    verdict = evaluate(name, arguments, session_id = session_id)
    if verdict is None:
        return None
    if verdict.action == "deny":
        return denied_message(verdict)
    return None if approved else UNANSWERABLE_MESSAGE.format(name = verdict.rule_name)


def may_restrict(name: Optional[str], *, session_id: Optional[str] = None) -> bool:
    """Before the arguments are known: whether a rule could stop a call to ``name``, or to any tool when None."""
    rules = _active_rules()
    return rules is None or any(
        _in_scope(rule, session_id) and (name is None or _tool_matches(rule, name))
        for rule in rules
    )


def asking_rule(
    name: str,
    arguments: Any,
    *,
    session_id: Optional[str] = None,
) -> Optional[str]:
    verdict = evaluate(name, arguments, session_id = session_id)
    return verdict.rule_name if verdict is not None and verdict.action == "ask" else None
