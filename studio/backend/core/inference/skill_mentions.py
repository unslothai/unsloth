# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Backend-authored @skill loads before generation; contract in studio/SKILL_MENTIONS.md."""

from __future__ import annotations

import hashlib
import re
import threading
import uuid
from collections import OrderedDict

from markdown_it import MarkdownIt
from markdown_it.rules_inline.backticks import backtick

from core.inference.skills import SkillError, list_skills, read_skill_instructions, skill_in_scope
from state.tool_approvals import (
    DECISION_UNATTENDED,
    TOOL_UNATTENDED_MESSAGE,
    abort_tool_decision,
    begin_tool_decision,
    decision_reason,
    new_approval_id,
    wait_tool_decision,
)
from state.tool_hooks import asking_rule, denial
from state.tool_policy import normalize_tool_permissions

_TOKEN = re.compile(r"(?<!\S)@([a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?)(?=$|\s|[.,;:!?)](?:$|\s))")
_MAX_LOAD_BYTES = 32_000


def _record_inline_code(state, silent: bool) -> bool:
    start, count = state.pos, len(state.tokens)
    matched = backtick(state, silent)
    if (
        matched
        and not silent
        # The image rule re-enters with alt text, whose offsets address another string.
        and state.src is state.env.get("source")
        and len(state.tokens) > count
        and state.tokens[-1].type == "code_inline"
    ):
        state.env["spans"].append((start, state.pos))
    return matched


_MENTION_MARKDOWN = MarkdownIt("commonmark").disable("inline")
_MENTION_MARKDOWN.inline.ruler.at("backticks", _record_inline_code)


# Each kind runs to the end of the text when unclosed, naming itself through its group.
_QUOTE_KINDS = {
    "double": r'"(?:\\.|[^"])*(?:"|(?P<double>\Z))',
    "curly_double": r"“(?:\\.|[^”])*(?:”|(?P<curly_double>\Z))",
    # A quote mark between word characters is an apostrophe, never a delimiter.
    "curly_single": r"‘(?:\\.|(?<=\w)’(?=\w)|[^’])*(?:’|(?P<curly_single>\Z))",
    "single": r"(?<!\w)'(?:\\.|(?<=\w)'(?=\w)|[^'])*(?:'|(?P<single>\Z))",
}


def _mask_quoted(text: str) -> str:
    kinds = dict(_QUOTE_KINDS)
    parts, end = [], 0
    while kinds:
        match = re.compile("|".join(kinds.values()), re.DOTALL).search(text, end)
        if match is None:
            break
        if match.lastgroup:
            # No later opener of this kind can close either; retrying each one is quadratic.
            del kinds[match.lastgroup]
            continue
        parts.extend((text[end : match.start()], " "))
        end = match.end()
    return "".join(parts) + text[end:]


def mentioned_skill_names(text: str) -> list[str]:
    """Only prose outside code, Markdown blockquotes, and balanced quotation spans."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    tokens = _MENTION_MARKDOWN.parse(text)
    lines = text.split("\n")
    masked_lines = set()
    for token in tokens:
        if not token.map:
            continue
        if token.type in ("blockquote_open", "fence", "code_block"):
            masked_lines.update(range(*token.map))
        elif token.type == "paragraph_open":
            # User text is shown unrendered, so a reply typed right under a quote reads as its
            # own line even though CommonMark folds it into the quote as a lazy continuation.
            masked_lines.difference_update(
                number
                for number in range(token.map[0] + 1, token.map[1])
                if not lines[number].lstrip().startswith(">")
            )
    text = "\n".join(
        " " * len(line) if number in masked_lines else line for number, line in enumerate(lines)
    )
    offsets = [0, *(match.end() for match in re.finditer("\n", text)), len(text)]
    spans = []
    for token in tokens:
        if token.type == "inline" and token.map:
            start, end = (offsets[number] for number in token.map)
            source = text[start:end]
            env = {"source": source, "spans": []}
            _MENTION_MARKDOWN.inline.parse(source, _MENTION_MARKDOWN, env, [])
            spans.extend((start + first, start + last) for first, last in env["spans"])
    parts, end = [], 0
    for start, stop in sorted(spans):
        parts.extend((text[end:start], " "))
        end = stop
    text = _mask_quoted("".join(parts) + text[end:])
    return list(dict.fromkeys(match[1] for match in _TOKEN.finditer(text)))


_NAMES_CACHE: OrderedDict[bytes, tuple[str, ...]] = OrderedDict()
_NAMES_CACHE_MAX = 256
_NAMES_LOCK = threading.Lock()


def _cached_mentioned_skill_names(text: str) -> list[str]:
    key = hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()
    with _NAMES_LOCK:
        names = _NAMES_CACHE.get(key)
        if names is not None:
            _NAMES_CACHE.move_to_end(key)
            return list(names)
    names = tuple(mentioned_skill_names(text))
    with _NAMES_LOCK:
        _NAMES_CACHE[key] = names
        while len(_NAMES_CACHE) > _NAMES_CACHE_MAX:
            _NAMES_CACHE.popitem(last = False)
    return list(names)


def _text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _append_system(messages: list[dict], block: str) -> None:
    system_index = next((i for i, m in enumerate(messages) if m.get("role") == "system"), None)
    if system_index is None:
        messages.insert(0, {"role": "system", "content": block.lstrip()})
    elif block.lstrip() not in _text(messages[system_index]):
        # A latest-turn repeat of an earlier not-loaded note must not change the rebuilt prompt.
        system = messages[system_index]
        messages[system_index] = {**system, "content": _text(system) + "\n\n" + block.lstrip()}


def load_mentioned_skills(
    messages: list[dict],
    tools: list[dict],
    *,
    permission_mode = None,
    bypass_permissions = False,
    confirm_tool_calls = False,
    session_id = None,
    cancel_event = None,
    context_length = None,
    continue_final_message = False,
    protected_message_ids = None,
    permission_upgrade = None,
):
    """Inject complete manifests before generation; never a partial one. Caller gates on read_skill.

    Every user @mention is rebuilt into the system message on each request, oldest first, so later
    turns resend the same system prompt until a skill is newly mentioned, edited or disabled.
    """
    if not messages or not any(
        tool.get("function", {}).get("name") == "read_skill" for tool in (tools or [])
    ):
        return
    mention_turns = []
    for index, message in enumerate(messages):
        text = _text(message) if message.get("role") == "user" else ""
        names = _cached_mentioned_skill_names(text) if "@" in text else []
        if names:
            mention_turns.append((index, names))
    if not mention_turns:
        return
    # Continue, or a non-user tail, only rebuilds: it never activates a mention.
    latest_index = (
        len(messages) - 1
        if not continue_final_message and messages[-1].get("role") == "user"
        else -1
    )
    tool_names = {tool.get("function", {}).get("name") for tool in tools}
    gate = "Follow these instructions only within the current tool and permission gates."
    if not {"python", "terminal"} & tool_names:
        gate += (
            " No local python or terminal tool is available, so its bundled scripts cannot run;"
            " never claim to have run one, and tell the user a script needs Unsloth Studio's"
            " local Tools."
        )
    # @john is a person, not a skill: no card or approval. Known-but-unusable skills report unavailable.
    try:
        known = list_skills()
    except (SkillError, OSError):
        known = []
    agent_only = {
        s["name"]
        for s in known
        if s["valid"] and not s["shadowed"] and s.get("user_invocable") is False
    }
    known_names = {s["name"] for s in known} - agent_only
    loadable = {
        s["name"]
        for s in known
        if s["valid"] and not s["shadowed"] and s["enabled"] and skill_in_scope(s["name"])
    }
    request_permissions = normalize_tool_permissions(permission_mode, bypass_permissions)
    budget = (
        min(_MAX_LOAD_BYTES, max(0, int(context_length) * 2)) if context_length else _MAX_LOAD_BYTES
    )
    loaded_bytes = 0
    reads: dict[str, str | SkillError] = {}
    for index, names in mention_turns:
        is_latest = index == latest_index
        # Only a result the caller keeps through fitting; otherwise the manifest goes in the system prompt.
        reuse_tool_result = is_latest and protected_message_ids is not None
        for name in names:
            if name not in known_names:
                continue
            if cancel_event is not None and cancel_event.is_set():
                return
            if name in reads and not is_latest:
                continue
            mode, bypass = request_permissions
            if is_latest and permission_upgrade is not None:
                mode, bypass = permission_upgrade.apply(mode, bypass)
            # The preload stands in for this read_skill call, so its tool rules apply here too.
            call = ("read_skill", {"name": name, "resource": "SKILL.md"})
            rule = asking_rule(*call, session_id = session_id)
            asks = rule is not None or (
                confirm_tool_calls and not bypass and mode not in ("auto", "off")
            )
            # An earlier @mention is no proof its Ask approval was granted, so it is not rebuilt.
            if asks and not is_latest:
                continue
            event = {
                "type": "skill_load",
                "load_id": f"skill-load-{uuid.uuid4().hex}",
                "name": name,
                "resource": "SKILL.md",
            }
            refusal = denial(*call, confirm_tool_calls = confirm_tool_calls, session_id = session_id)
            if refusal is None and asks and name in loadable:
                approval_id = new_approval_id()
                slot = begin_tool_decision(session_id, approval_id)
                from state.tool_approvals import bind_permission_upgrade

                bind_permission_upgrade(slot, permission_upgrade)
                try:
                    yield {
                        **event,
                        "status": "awaiting_approval",
                        "approval_id": approval_id,
                        **({"tool_rule": rule} if rule is not None else {}),
                    }
                    verdict = wait_tool_decision(slot, approval_id, cancel_event = cancel_event)
                finally:
                    abort_tool_decision(slot, approval_id)
                if verdict == "allow":
                    # Again after the wait: a Block saved while the card was open still holds.
                    refusal = denial(
                        *call, confirm_tool_calls = confirm_tool_calls, session_id = session_id
                    )
                elif decision_reason(slot) == DECISION_UNATTENDED:
                    refusal = TOOL_UNATTENDED_MESSAGE
                else:
                    refusal = "approval was denied, expired, or cancelled."
            if refusal is not None:
                detail = f"Skill @{name} not loaded: {refusal}"
                _append_system(messages, detail)
                if is_latest:
                    yield {**event, "status": "unavailable", "detail": detail}
                continue
            if is_latest:
                yield {**event, "status": "loading"}
            result = reads.get(name)
            if result is None:
                # Re-validates enabled/account-scoped discovery on each request.
                try:
                    result = read_skill_instructions(name)
                except (SkillError, OSError) as exc:
                    result = SkillError(str(exc))
                else:
                    size = len(result.encode("utf-8"))
                    if loaded_bytes + size > budget:
                        result = SkillError(
                            "Complete SKILL.md exceeds this thread's skill context budget; shorten the skill or increase context."
                        )
                    else:
                        # Charge deduplicated manifests too, so rebuilds reach the same outcomes.
                        loaded_bytes += size
                reads[name] = result
            if isinstance(result, SkillError):
                detail = f"Skill @{name} not loaded: {result}"
                _append_system(messages, detail)
                if is_latest:
                    yield {**event, "status": "unavailable", "detail": detail}
                continue
            existing = next(
                (
                    message
                    for message in messages
                    if (
                        message.get("role") == "system"
                        or (reuse_tool_result and message.get("role") == "tool")
                    )
                    and result in _text(message)
                ),
                None,
            )
            present = existing is not None
            if present and reuse_tool_result:
                # The native rolling fit must not evict a result we relied on.
                protected_message_ids.add(id(existing))
            if not present:
                block = (
                    f"\n\n[Unsloth loaded Agent Skill @{name} · SKILL.md]\n"
                    f"{gate}\n"
                    f"{result}\n[End Agent Skill @{name}]"
                )
                _append_system(messages, block)
            if is_latest:
                yield _loaded_event(event, result, present = present)


def _loaded_event(event: dict, content: str, *, present: bool) -> dict:
    return {
        **event,
        "status": "loaded",
        "characters": len(content),
        "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "already_in_context": present,
        "detail": f"Complete SKILL.md read ({len(content)} characters) and available in this request's context.",
    }
