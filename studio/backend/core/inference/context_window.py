# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import operator
import os
import bisect
import re
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, Optional

_OMITTED_TOOL_EXCHANGE = "[Earlier tool exchange omitted from the rolling context window.]"
_UNPRICED_MEDIA_TYPES = frozenset(
    ("image_url", "input_audio", "audio", "input_image", "input_video", "video_url")
)

# Trim BELOW the budget, else the boundary creeps every turn and the prefix cache dies.
_COMPACTION_HEADROOM_RATIO = max(
    0.0, min(0.9, float(os.environ.get("ROLLING_COMPACTION_HEADROOM_RATIO", "0.25")))
)


def _priced_as_reported(part: Any) -> Any:
    if not (isinstance(part, dict) and part.get("type") == "compaction" and "tokens" in part):
        return part
    if part["tokens"]:
        return _image_stand_in(part["tokens"])
    return {"type": "text", "text": part.get("content") or ""}


def _message_without_unpriced_media(message: dict, priced: frozenset = frozenset()) -> dict:
    content = message.get("content")
    if not isinstance(content, list):
        return message
    countable = [
        _priced_as_reported(part)
        for part in content
        if not (isinstance(part, dict) and part.get("type") in _UNPRICED_MEDIA_TYPES - priced)
    ]
    if len(countable) == len(content) and all(map(operator.is_, countable, content)):
        return message
    copy = dict(message)
    copy["content"] = countable or ""
    return copy


_IMAGE_PART_TYPES = frozenset(("image_url", "input_image"))
# One token per repeat on the tokenizers Studio serves (#14968).
_IMAGE_STAND_IN_TOKEN = " the"


def _image_stand_in(tokens: int) -> dict:
    return {"type": "text", "text": _IMAGE_STAND_IN_TOKEN * max(0, int(tokens))}


def _message_with_priced_images(message: dict, price_image: Callable[[dict], int]) -> dict:
    content = message.get("content")
    if not isinstance(content, list):
        return message
    countable = []
    changed = False
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in _IMAGE_PART_TYPES:
            countable.append(_image_stand_in(price_image(part)))
            changed = True
        elif kind in _UNPRICED_MEDIA_TYPES:
            if kind == "input_audio" and (tokens := part.get("studio_audio_tokens")):
                countable.append(_image_stand_in(tokens))
            changed = True
        else:
            countable.append(part)
    if not changed:
        return message
    copy = dict(message)
    copy["content"] = countable or ""
    return copy


def messages_with_priced_images(
    messages: list[dict], price_image: Callable[[dict], int]
) -> list[dict]:
    priced = [_message_with_priced_images(message, price_image) for message in messages]
    return messages if all(before is after for before, after in zip(messages, priced)) else priced


def estimate_message_tokens_with_priced_images(
    message: dict, price_image: Callable[[dict], int]
) -> int:
    """Added rather than rendered, so the estimate never serialises a long stand-in."""
    content = message.get("content")
    estimate = estimate_message_tokens_without_unpriced_media(message)
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            kind = part.get("type")
            if kind in _IMAGE_PART_TYPES:
                estimate += price_image(part)
            elif kind == "input_audio":
                estimate += part.get("studio_audio_tokens", 0)
    return estimate


def image_dimensions(part: dict) -> Optional[tuple[int, int]]:
    image = part.get("image_url")
    url = image.get("url") if isinstance(image, dict) else image
    if not isinstance(url, str) or not url.startswith("data:"):
        return None
    return _data_url_dimensions(url)


_DATA_URL_DIMENSIONS: dict[tuple[int, int], Optional[tuple[int, int]]] = {}
_DATA_URL_DIMENSIONS_MAX = 256


def _data_url_dimensions(url: str) -> Optional[tuple[int, int]]:
    """Cached for tool-loop recounts; hash-keyed, since lru_cache would pin multi-MB base64."""
    key = (hash(url), len(url))
    try:
        return _DATA_URL_DIMENSIONS[key]
    except KeyError:
        pass
    dims = _read_data_url_dimensions(url)
    if len(_DATA_URL_DIMENSIONS) >= _DATA_URL_DIMENSIONS_MAX:
        _DATA_URL_DIMENSIONS.clear()
    _DATA_URL_DIMENSIONS[key] = dims
    return dims


def _read_data_url_dimensions(url: str) -> Optional[tuple[int, int]]:
    try:
        import base64
        import io

        from PIL import Image

        _, _, payload = url.partition(",")
        with Image.open(io.BytesIO(base64.b64decode(payload))) as img:
            width, height = img.size
    except Exception:
        return None
    return (int(width), int(height)) if width > 0 and height > 0 else None


def estimate_message_tokens(message: dict) -> int:
    try:
        return max(1, len(json.dumps(message, ensure_ascii = False)) // 4)
    except Exception:
        return 1


def estimate_message_tokens_without_unpriced_media(message: dict) -> int:
    return estimate_message_tokens(_message_without_unpriced_media(message))


def estimate_messages_tokens(messages: list[dict]) -> int:
    return sum(estimate_message_tokens(message) for message in messages)


def _ascii_count(text: str) -> int:
    """Number of code points <= 127; ``errors = "ignore"`` drops every other one, surrogates included."""
    return len(text) if text.isascii() else len(text.encode("ascii", "ignore"))


def estimate_messages_tokens_dense(messages: list[dict]) -> int:
    """Charge non-ASCII per char (else 2.1x CJK undercount); eviction must not be pessimistic."""
    total = 0
    for message in messages:
        try:
            text = json.dumps(message, ensure_ascii = False)
        except Exception:
            total += 1
            continue
        dense = len(text) - _ascii_count(text)
        total += max(1, dense + (len(text) - dense) // 4)
    return total


# Base64 wraps at 76, so a run of 64 catches it.
_DENSE_RUN_CHARS = 64
# Stays below the measured cost of every sample, so no turn is over-priced.
_DENSE_RUN_CHARS_PER_TOKEN = 2
_DENSE_RUN_RE = re.compile(r"\S{%d,}" % _DENSE_RUN_CHARS)


def estimate_messages_tokens_conservative(
    messages: list[dict], *, dense_ascii: bool = False
) -> int:
    total = 0
    for message in messages:
        try:
            text = json.dumps(message, ensure_ascii = False)
        except Exception:
            total += 1
            continue
        wide = len(text) - _ascii_count(text)
        if dense_ascii:
            total += max(1, wide + (len(text) - wide) // _DENSE_RUN_CHARS_PER_TOKEN)
            continue
        # ASCII only: a run of CJK is already charged a token a character above.
        runs = sum(_ascii_count(match.group(0)) for match in _DENSE_RUN_RE.finditer(text))
        plain = len(text) - wide - runs
        total += max(1, wide + runs // _DENSE_RUN_CHARS_PER_TOKEN + plain // 4)
    return total


def group_turns(messages: list[dict]) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for message in messages:
        starts_tool_exchange = message.get("role") == "assistant" and bool(
            message.get("tool_calls")
        )
        follows_instruction = bool(groups and groups[-1][0].get("role") in ("system", "developer"))
        if (
            message.get("role") in ("system", "developer", "user")
            or starts_tool_exchange
            or follows_instruction
        ):
            groups.append([message])
        elif not groups:
            groups.append([message])
        else:
            groups[-1].append(message)
    return groups


def goes_on_from_notes(message: dict) -> bool:
    from core.inference.tool_call_parser import continue_after_length_message
    return (
        message.get("role") == "user" and message.get("content") == continue_after_length_message()
    )


class LoopNotice(dict):
    """A user message that the tool loop wrote itself."""


def with_content(message: dict, content) -> dict:
    changed = {**message, "content": content}
    return LoopNotice(changed) if isinstance(message, LoopNotice) else changed


question_may_leave: ContextVar[bool] = ContextVar("question_may_leave", default = False)


def is_loop_notice(message: dict) -> bool:
    if message.get("role") != "user":
        return False
    if isinstance(source_of(message), LoopNotice):
        return True
    # A copy, or read back from a saved chat.
    from core.inference.tool_call_parser import without_loop_notice

    text = message.get("content")
    return isinstance(text, str) and bool(text) and not without_loop_notice(text)


def newest_users_group(groups: list[list[dict]]) -> Optional[int]:
    skipped = goes_on_from_notes if question_may_leave.get() else is_loop_notice
    for at in range(len(groups) - 1, -1, -1):
        if any(m.get("role") == "user" and not skipped(m) for m in groups[at]):
            return at
    return None


def window_groups(messages: list[dict]) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for group in group_turns(messages):
        if goes_on_from_notes(group[0]) and groups:
            notes = groups[-1][-1]
            if notes.get("role") == "assistant" and not notes.get("tool_calls"):
                group.insert(0, groups[-1].pop())
                if not groups[-1]:
                    groups.pop()
        groups.append(group)
    return groups


class Shortened(dict):
    """A shorter copy; whatever tracks messages by identity must not take its ``source`` for dropped."""

    def __init__(self, message: dict, **shown):
        super().__init__(message, **shown)
        self.source = source_of(message)

    def __reduce__(self):
        return dict, (dict(self),)


class SentAgain(dict):
    """What stood in place of the first calls of a run, in the prompt that goes on from it."""


class AskedAgain(Shortened):
    """The request of such a run, with what was looked up for it."""


class WithoutThought(Shortened):
    def __init__(self, message: dict):
        super().__init__(message)
        self.pop("reasoning_content", None)
        self.whole = message


# Set while counting as if the template drops the thoughts of earlier turns.
counted_without_thoughts: ContextVar[bool] = ContextVar("counted_without_thoughts", default = False)


# (tokens of left look-ups, older turns restated): a replay must not refill their place with older turns.
left_out: ContextVar[tuple[int, Optional[int]]] = ContextVar("left_out", default = (0, None))


def source_of(message: dict) -> dict:
    return message.source if isinstance(message, Shortened) else message


def evicted_messages(before: list[dict], after: list[dict]) -> list[dict]:
    """Messages in ``before`` but not ``after``, by identity: two turns can be byte-identical."""
    kept = {id(source_of(message)) for message in after}
    return [message for message in before if id(source_of(message)) not in kept]


def truncate_oldest_messages(
    messages: list[dict],
    keep_ratio: float,
    *,
    protected_message_ids: Optional[set[int]] = None,
    min_dropped: int = 0,
    estimate_message: Callable[[dict], int] = estimate_message_tokens,
) -> tuple[list[dict], int]:
    if not messages or (keep_ratio >= 1.0 and min_dropped <= 0):
        return messages, 0

    groups = window_groups(messages)

    if len(groups) <= 1:
        return messages, 0

    estimates = {id(message): estimate_message(message) for message in messages}
    current_estimate = sum(estimates.values())
    target_estimate = int(current_estimate * max(0.0, keep_ratio))
    dropped = 0
    protected_ids = protected_message_ids or set()
    latest_user_group = newest_users_group(groups)
    # The newest notes are the only copy of a cut thought.
    newest_notes = max(
        (
            index
            for index in range(1 + (latest_user_group or 0), len(groups))
            if any(map(goes_on_from_notes, groups[index]))
        ),
        default = None,
    )
    protected_groups = {
        index
        for index, group in enumerate(groups)
        if index == len(groups) - 1
        or index in (latest_user_group, newest_notes)
        or any(message.get("role") in ("system", "developer") for message in group)
        or any(id(message) in protected_ids for message in group)
    }
    eviction_units: list[list[int]] = []
    index = 0
    while index < len(groups):
        if index in protected_groups:
            index += 1
            continue
        unit = [index]
        starts_user_turn = groups[index][0].get("role") == "user"
        next_index = index + 1
        if starts_user_turn:
            while next_index < len(groups) and groups[next_index][0].get("role") not in (
                "system",
                "developer",
                "user",
            ):
                unit.append(next_index)
                next_index += 1
        if not any(group_index in protected_groups for group_index in unit):
            eviction_units.append(unit)
        elif is_loop_notice(groups[index][0]):
            eviction_units += [[at] for at in unit[1:] if at not in protected_groups]
        index = next_index if starts_user_turn else index + 1

    dropped_groups: set[int] = set()
    for unit in eviction_units:
        if current_estimate <= target_estimate and dropped >= min_dropped:
            break
        dropped_groups.update(unit)
        for group_index in unit:
            group = groups[group_index]
            dropped += len(group)
            current_estimate -= sum(estimates[id(message)] for message in group)

    if dropped == 0:
        return messages, 0

    kept: list[dict] = []
    for index, group in enumerate(groups):
        if index not in dropped_groups:
            if kept and kept[-1].get("role") == "user" and group and group[0].get("role") == "user":
                # Strict chat templates reject adjacent user turns.
                kept.append({"role": "assistant", "content": _OMITTED_TOOL_EXCHANGE})
            kept.extend(group)
    return kept, dropped


def messages_without_unpriced_media(
    messages: list[dict], priced: frozenset = frozenset()
) -> list[dict]:
    """Lower bound without media but ``priced`` parts (caller counts them); the request still sends all media."""
    stripped = [_message_without_unpriced_media(message, priced) for message in messages]
    return (
        messages if all(before is after for before, after in zip(messages, stripped)) else stripped
    )


def has_unpriced_media(messages: list[dict]) -> bool:
    uncounted = _UNPRICED_MEDIA_TYPES - _IMAGE_PART_TYPES
    return any(
        isinstance(part, dict) and part.get("type") in uncounted
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
    )


def prompt_budget(context_length: int, max_tokens: Optional[int]) -> int:
    if context_length <= 1:
        return context_length
    requested = max_tokens if max_tokens is not None and max_tokens > 0 else context_length
    return context_length - min(requested, max(1, context_length // 4))


def reply_lends(
    context_length: int,
    max_tokens: Optional[int],
    prompt_tokens: int = 0,
) -> int:
    """What a prompt may still borrow of the room kept for the reply."""
    target = prompt_budget(context_length, max_tokens)
    return (context_length - target) // 4 - max(0, prompt_tokens - target)


def prompt_ceiling(
    context_length: int,
    max_tokens: Optional[int],
    asked: Optional[tuple[int, Optional[int]]] = None,
) -> int:
    """The budget with what the reply lends; a caller's limit that had its whole room keeps it."""
    target = prompt_budget(context_length, max_tokens)
    window, limit = asked or (context_length, max_tokens)
    kept = limit if limit and 0 < limit <= window // 4 else 0
    return max(target, min(target + reply_lends(context_length, max_tokens), window - kept))


# "Auto-compact at" never lets the prompt past this share: the reply needs room in the window too.
MAX_PROMPT_SHARE_PERCENT = 90


def prompt_trigger(window: int, percent: int) -> int:
    return max(1, window * min(int(percent), MAX_PROMPT_SHARE_PERCENT) // 100)


def context_length_for_prompt_budget(target: int, max_tokens: Optional[int]) -> int:
    target = max(1, int(target))
    if max_tokens is not None and 0 < max_tokens and 3 * max_tokens <= target:
        length = target + max_tokens
    else:
        length = target * 4 // 3
    while prompt_budget(length + 1, max_tokens) <= target:
        length += 1
    while length > 1 and prompt_budget(length, max_tokens) > target:
        length -= 1
    return length


def local_fit_limits(
    window: int, max_tokens: Optional[int], percent: Optional[int]
) -> tuple[int, Optional[int]]:
    """Keeps the real window where possible: refusal wording reads it."""
    if not percent or window <= 1:
        return window, max_tokens
    target = prompt_trigger(window, percent)
    reserve = window - target
    if reserve <= max(1, window // 4):
        return window, reserve
    return context_length_for_prompt_budget(target, None), None


_RETRIEVAL_BUDGET_SHARE = 0.5

# Small on purpose: this only rules out stub answers.
_RESCUE_REPLY_FLOOR_DIVISOR = 16


def retrieval_budget(
    context_length: int,
    max_tokens: Optional[int],
    prompt_tokens: int,
    *,
    reply_returns: bool = False,
) -> int:
    target = prompt_budget(context_length, max_tokens)
    room = max(0, target - int(prompt_tokens or 0))
    if reply_returns:
        room = min(room, int(target * _RETRIEVAL_BUDGET_SHARE))
    return room


_TOOL_RESULT_BUDGET_BUFFER = 0.99

_RESULT_NOTICE_RESERVE = 128


def tool_result_budget(
    context_length: int,
    max_tokens: Optional[int],
    prompt_tokens: int,
    *,
    buffer: float = _TOOL_RESULT_BUDGET_BUFFER,
) -> int:
    """Tokens a tool result may add before the prompt exceeds the buffered prompt_budget, so the
    reply keeps room; priced on remaining room, not a window share, and covers the notice."""
    target = prompt_budget(context_length, max_tokens)
    return max(0, int(target * buffer) - int(prompt_tokens or 0))


def turn_is_servable(
    context_length: int,
    max_tokens: Optional[int],
    prompt_tokens: int,
    *,
    buffer: float = _TOOL_RESULT_BUDGET_BUFFER,
) -> bool:
    """`tool_result_budget` clamps at zero, which hides that even an empty result cannot fit."""
    if context_length <= 1:
        return True
    return prompt_tokens + _RESULT_NOTICE_RESERVE + _reply_floor(context_length) <= context_length


def turn_overflow_tokens(context_length: int, prompt_tokens: int) -> int:
    if context_length <= 1:
        return 0
    return max(
        0,
        prompt_tokens + _RESULT_NOTICE_RESERVE + _reply_floor(context_length) - context_length,
    )


def _reply_floor(context_length: int) -> int:
    """Not `prompt_budget`: reserving all of `max_tokens` refuses turns that llama-server admits."""
    return max(1, context_length // _RESCUE_REPLY_FLOOR_DIVISOR)


_PATH_KEYS = frozenset({"path", "file_path", "filePath"})
_RECEIPT_PATH_MAX_CHARS = 120

_ARG_COMPACTION_FLOOR_CHARS = 1024
# A receipt is about 100 characters, so eliding anything shorter grows the call.
_ARG_COMPACTION_AGGREGATE_LEAF_FLOOR = 256
_ARG_COMPACTION_TOTAL_FLOOR_CHARS = 1024


def _total_leaves(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return sum(_total_leaves(item) for item in value.values())
    if isinstance(value, list):
        return sum(_total_leaves(item) for item in value)
    return 0


def _compacted_arguments(
    name: str,
    arguments: str,
    phrase: Optional[str] = None,
    reply: object = None,
) -> Optional[str]:
    """Names the path: a bare [omitted] reads as failure and draws a retry of the write."""
    # Not a default: the constant is defined below.
    phrase = phrase or _completed_phrase_for(name, reply)
    if not isinstance(arguments, str):
        return None
    # Refused calls skip the floor: the prompt is already over.
    refused = phrase == _REFUSED_PHRASE
    if not refused and len(arguments) < _ARG_COMPACTION_TOTAL_FLOOR_CHARS:
        return None
    try:
        parsed = json.loads(arguments)
    except Exception:
        # Worded from phrase so a refused call is not replayed as run.
        _unparseable = json.dumps(
            {"_unsloth_compacted": f"{len(arguments)} chars {phrase.format(where = '')}"},
            ensure_ascii = False,
        )
        return _unparseable if len(_unparseable) < len(arguments) else None
    if not isinstance(parsed, dict):
        return None
    path = parsed.get("path") or parsed.get("file_path") or parsed.get("filePath")
    elided = 0

    _leaf_floor = (
        _REFUSED_LEAF_FLOOR
        if refused
        else _ARG_COMPACTION_AGGREGATE_LEAF_FLOOR
        if _total_leaves(parsed) >= _ARG_COMPACTION_TOTAL_FLOOR_CHARS
        else _ARG_COMPACTION_FLOOR_CHARS
    )

    def _shrink(value: Any, key: str = "") -> Any:
        nonlocal elided
        if key in _PATH_KEYS:
            return value
        if isinstance(value, str) and len(value) >= _leaf_floor:
            elided += len(value)
            where = (
                f" to {path}"
                if path and key not in _PATH_KEYS and len(str(path)) <= _RECEIPT_PATH_MAX_CHARS
                else ""
            )
            # `old_string` names text the edit removed, so "already written" would be false.
            leaf_phrase = (
                _COMPLETED_NEUTRAL_PHRASE if key == "old_string" and not refused else phrase
            )
            return f"<{len(value)} chars {leaf_phrase.format(where = where)}>"
        if isinstance(value, dict):
            return {inner: _shrink(item, inner) for inner, item in value.items()}
        if isinstance(value, list):
            return [_shrink(item, key) for item in value]
        return value

    kept = {key: _shrink(value, key) for key, value in parsed.items()}
    if not elided:
        return None
    try:
        compacted = json.dumps(kept, ensure_ascii = False)
    except Exception:
        return None
    return compacted if len(compacted) < len(arguments) else None


_REFUSED_LEAF_FLOOR = 110
_REFUSED_PHRASE = (
    "of arguments you sent, elided; this call was refused before it ran and nothing was written"
)
# Must not read as tool OUTPUT: the model concluded its file was mangled.
_COMPLETED_PHRASE = "of arguments you sent, already written{where}; elided to save room. Not tool output; the file on disk holds it."
# Neutral, for non-file tools: file wording said code arg was on disk.
_COMPLETED_NEUTRAL_PHRASE = (
    "of arguments you sent, elided to save room; the call already ran. Not tool output"
)
_FILE_WRITING_TOOLS = frozenset({"edit_file"})

_RECEIPT_PHRASES = "|".join(
    re.escape(phrase).replace(r"\{where\}", rf"(?: to [^\n]{{1,{_RECEIPT_PATH_MAX_CHARS}}})?")
    for phrase in (_REFUSED_PHRASE, _COMPLETED_PHRASE, _COMPLETED_NEUTRAL_PHRASE)
)
_RECEIPT_LEAF = re.compile(rf"<\d+ chars (?:{_RECEIPT_PHRASES})>|\d+ chars (?:{_RECEIPT_PHRASES})")


def compaction_receipt_field(
    value: Any,
    where: str = "",
    match_only: "frozenset[str]" = frozenset(),
) -> Optional[str]:
    """First field holding only a receipt, or None; `match_only` keys (e.g. `old_string`) may, to repair files."""
    if isinstance(value, str):
        return (where or "arguments") if _RECEIPT_LEAF.fullmatch(value.strip()) else None
    if isinstance(value, dict):
        items = (
            (f"{where}.{key}" if where else str(key), item)
            for key, item in value.items()
            if key not in match_only
        )
    elif isinstance(value, list):
        items = ((f"{where}[{index}]", item) for index, item in enumerate(value))
    else:
        return None
    for inner, item in items:
        found = compaction_receipt_field(item, inner, match_only)
        if found is not None:
            return found
    return None


_FAILED_REPLY_MARKERS = ("error", "failed", "not found", "no such file", "traceback")

# `_fit_result_to_room` replaces even an `Error: ...` with these stubs.
_INCONCLUSIVE_REPLY_MARKERS = (
    "no context room left",
    "chars for the model;",
    "edit(s) of this call were not made",
)


def _reply_proves_a_write(name: str, content: object) -> bool:
    if name not in _FILE_WRITING_TOOLS:
        return False
    if not isinstance(content, str):
        return False
    lowered = content.lower()
    if any(marker in lowered for marker in _INCONCLUSIVE_REPLY_MARKERS):
        return False
    if _is_edit_receipt(content):
        return True
    head = content[:200].strip().lower()
    return not any(marker in head for marker in _FAILED_REPLY_MARKERS)


def _completed_phrase_for(name: str, reply: object = None) -> str:
    return _COMPLETED_PHRASE if _reply_proves_a_write(name, reply) else _COMPLETED_NEUTRAL_PHRASE


def compact_executed_call_arguments(messages: list[dict], call_id: str) -> list[dict]:
    return _compact_one_call(messages, call_id, None)


_THOUGHT_END_CHARS = 600


def ends_of_own_text(message: dict) -> dict:
    ends = {}
    for key, mark in (("reasoning_content", ""), ("content", "[… omitted …]\n")):
        if not isinstance(message.get(key), str):
            continue
        *thought, text = message[key].rsplit("</think>", 1)
        if len(text) > 2 * _THOUGHT_END_CHARS:
            end = text[-_THOUGHT_END_CHARS:]
            ends[key] = "</think>".join([*thought, mark + (end.partition(" ")[2] or end)])
    # Its own list of calls: later calls of the batch join the copy and its source.
    return Shortened(message, tool_calls = [*message["tool_calls"]], **ends) if ends else message


def without_own_text(messages: list[dict], call_id: str) -> list[dict]:
    shortened = compact_executed_call_arguments(messages, call_id)
    at = _last_index_with_call(shortened, call_id) if call_id else -1
    if at < 0:
        return shortened
    return [*shortened[:at], ends_of_own_text(shortened[at]), *shortened[at + 1 :]]


def compact_refused_tool_arguments(messages: list[dict], call_id: str) -> list[dict]:
    return _compact_one_call(messages, call_id, _REFUSED_PHRASE)


def _last_index_with_call(messages: list[dict], call_id: str) -> int:
    """Call ids repeat across turns."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls")
        if not isinstance(calls, list):
            continue
        if any(
            isinstance(call, dict) and str(call.get("id") or "") == str(call_id) for call in calls
        ):
            return index
    return -1


def _reply_for_call(messages: list[dict], call_id: str) -> object:
    for message in reversed(messages):
        if message.get("role") == "tool" and str(message.get("tool_call_id") or "") == str(call_id):
            return message.get("content")
    return None


def _compact_one_call(
    messages: list[dict],
    call_id: str,
    phrase: Optional[str] = None,
) -> list[dict]:
    if not call_id:
        return messages
    target = _last_index_with_call(messages, call_id)
    if target < 0:
        return messages
    out: list[dict] = []
    for index, message in enumerate(messages):
        calls = message.get("tool_calls")
        if index != target or not isinstance(calls, list) or not calls:
            out.append(message)
            continue
        new_calls: list[dict] = []
        changed = False
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict) or str(call.get("id") or "") != str(call_id):
                new_calls.append(call)
                continue
            replacement = _compacted_arguments(
                str(function.get("name") or ""),
                function.get("arguments"),
                phrase,
                reply = _reply_for_call(messages, call_id),
            )
            if replacement is None:
                new_calls.append(call)
                continue
            new_calls.append({**call, "function": {**function, "arguments": replacement}})
            changed = True
        out.append(Shortened(message, tool_calls = new_calls) if changed else message)
    return out


# A `role=tool` reply proves an ANSWER, not an execution: the approval gate answers declined calls too.
_DECLINED_MARKERS = (
    "the user declined to run this tool call",
    "this tool call was not run",
    "this call needs approval",
    "this tool call was cancelled",
)
_DID_NOT_RUN_MARKERS = (
    *_DECLINED_MARKERS,
    "could not be read",
    "nothing ran",
    "nothing was run",
    "nothing was written",
    "this call did not run",
)

_EDIT_RECEIPT_RE = re.compile(
    r"^(?:Edited [^\r\n]+ \([1-9]\d* replacements?\)|Created [^\r\n]+ \(\d+ lines?\))$"
)
_EDIT_RECEIPT_PREFIXES = ("Edited ", "Created ")
_EDIT_RECEIPT_SUFFIXES = (" replacement)", " replacements)", " line)", " lines)")


def _is_edit_receipt(content: str) -> bool:
    if not content.startswith(_EDIT_RECEIPT_PREFIXES):
        return False
    end = content.find("\n")
    first_line = (content if end < 0 else content[:end]).rstrip("\r")
    return first_line.endswith(_EDIT_RECEIPT_SUFFIXES) and bool(_EDIT_RECEIPT_RE.match(first_line))


def _reply_shows_execution(content: object) -> bool:
    if not isinstance(content, str):
        return True
    if _is_edit_receipt(content):
        return True
    head = content[:200].strip().lower()
    return not any(marker in head for marker in _DID_NOT_RUN_MARKERS)


def _reply_shows_a_decline(content: object) -> bool:
    return isinstance(content, str) and content.strip().lower().startswith(_DECLINED_MARKERS)


def _executed_call_sites(
    messages: list[dict], shows: Callable[[object], bool] = _reply_shows_execution
) -> "dict[tuple[int, str], object]":
    """Keyed by site, not id: ids restart each turn."""
    pending: dict[str, list[int]] = {}
    executed: dict[tuple[int, str], object] = {}
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict) and call.get("id"):
                    pending.setdefault(str(call["id"]), []).append(index)
            continue
        if role != "tool":
            continue
        call_id = message.get("tool_call_id")
        if not call_id:
            continue
        sites = pending.get(str(call_id))
        if not sites:
            continue
        # Newest pending: an older site under the same id may be stale.
        site = sites.pop()
        if shows(message.get("content")):
            executed[(site, str(call_id))] = message.get("content")
    return executed


def _compactable_calls(
    messages: list[dict],
    protect_last: int,
    declined: bool = False,
) -> list[tuple[int, int, str, int]]:
    """(message index, call position, receipt, chars saved) per finished call, oldest first, after any declined ones."""
    answered = _executed_call_sites(messages)
    refused = _executed_call_sites(messages, _reply_shows_a_decline) if declined else {}
    if not answered and not refused:
        return []
    limit = max(0, len(messages) - int(protect_last or 0))
    found: list[tuple[int, int, str, int]] = []
    found_refused: list[tuple[int, int, str, int]] = []
    for index, message in enumerate(messages[:limit]):
        calls = message.get("tool_calls")
        if message.get("role") != "assistant" or not isinstance(calls, list):
            continue
        for position, call in enumerate(calls):
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                continue
            site = (index, str(call.get("id") or ""))
            was_refused = site in refused
            if was_refused:
                if len(str(function.get("arguments") or "")) < _ARG_COMPACTION_TOTAL_FLOOR_CHARS:
                    continue
            elif site not in answered:
                continue
            replacement = _compacted_arguments(
                str(function.get("name") or ""),
                function.get("arguments"),
                _REFUSED_PHRASE if was_refused else None,
                reply = answered.get(site),
            )
            if replacement is not None:
                saved = len(str(function.get("arguments") or "")) - len(replacement)
                (found_refused if was_refused else found).append(
                    (index, position, replacement, saved)
                )
    return found_refused + found


def _newest_freeing(calls: list[tuple[int, int, str, int]], free_chars: int) -> int:
    freed = taken = 0
    for *_, saved in reversed(calls):
        if freed >= free_chars:
            break
        freed += saved
        taken += 1
    return taken


def _with_receipts(
    messages: list[dict], calls: list[tuple[int, int, str, int]]
) -> tuple[list[dict], int]:
    if not calls:
        return messages, 0
    replacements = {(index, position): receipt for index, position, receipt, _ in calls}
    out: list[dict] = []
    for index, message in enumerate(messages):
        if not any(key[0] == index for key in replacements):
            out.append(message)
            continue
        new_calls: list[dict] = []
        for position, call in enumerate(message["tool_calls"]):
            replacement = replacements.get((index, position))
            if replacement is None:
                new_calls.append(call)
                continue
            function = call["function"]
            new_calls.append({**call, "function": {**function, "arguments": replacement}})
        out.append(Shortened(message, tool_calls = new_calls))
    return out, len(replacements)


def compact_completed_tool_arguments(
    messages: list[dict],
    *,
    protect_last: int = 0,
    free_chars: Optional[int] = None,
    declined: bool = False,
) -> tuple[list[dict], int]:
    """Rewrites only the replayed copy; `free_chars` compacts newest first to keep the cached prefix (#21522)."""
    calls = _compactable_calls(messages, protect_last, declined)
    if free_chars is not None:
        calls = calls[len(calls) - _newest_freeing(calls, free_chars) :]
    return _with_receipts(messages, calls)


_ARG_CHARS_PER_TOKEN = 4


def compact_newest_tool_arguments(
    messages: list[dict],
    *,
    tokens_to_free: int,
    fits: Callable[[list[dict]], bool],
    protect_last: int = 0,
) -> tuple[list[dict], int]:
    """No headroom: it would move the change back past checkpoints a hybrid model resumes from."""
    calls = _compactable_calls(messages, protect_last, declined = True)
    if not calls:
        return messages, 0

    def newest(count: int) -> tuple[list[dict], int]:
        return _with_receipts(messages, calls[len(calls) - count :])

    def accepted(count: int) -> Optional[bool]:
        """None when the recount raised: later probes would fail too."""
        try:
            return bool(fits(newest(count)[0]))
        except Exception:
            return None

    estimate = _newest_freeing(calls, max(1, int(tokens_to_free)) * _ARG_CHARS_PER_TOKEN)
    verdict = accepted(estimate) if estimate < len(calls) else False
    if verdict:
        return newest(estimate)
    # `enough` is verified or every call, so a raising recount can stop here.
    short, enough = estimate, len(calls)
    while verdict is not None and enough - short > 1:
        middle = (short + enough) // 2
        verdict = accepted(middle)
        if verdict:
            enough = middle
        elif verdict is not None:
            short = middle
    return newest(enough)


def first_changed_message(before: list[dict], after: list[dict]) -> Optional[int]:
    """Compactions must keep unchanged messages by identity."""
    for index, (old, new) in enumerate(zip(before, after)):
        if old is not new:
            return index
    return None if len(before) == len(after) else min(len(before), len(after))


def _blamed_role(message: dict) -> str:
    role = str(message.get("role") or "")
    if role == "assistant" and message.get("tool_calls"):
        _dominant = None
        _dominant_size = -1
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                continue
            _size = len(str(function.get("arguments") or ""))
            if _size > _dominant_size:
                _dominant_size = _size
                _dominant = str(function.get("name") or "")
        if _dominant in _FILE_WRITING_TOOLS:
            return "assistant_tool_call"
        return "assistant_tool_payload"
    return role


def _blamed_role_for_turn(messages: list[dict]) -> str:
    """A `tool_calls` block renders only once answered, so the reply's marginal cost includes the call."""
    if not messages:
        return ""
    latest = messages[-1]
    if str(latest.get("role") or "") != "tool":
        return _blamed_role(latest)
    call_id = latest.get("tool_call_id")
    for message in reversed(messages[:-1]):
        role = str(message.get("role") or "")
        if role != "assistant":
            if role == "tool":
                continue
            break
        if not message.get("tool_calls"):
            break
        if call_id and not any(
            isinstance(call, dict) and str(call.get("id") or "") == str(call_id)
            for call in message.get("tool_calls") or []
        ):
            break
        _call_chars = sum(
            len(str((call.get("function") or {}).get("arguments") or ""))
            for call in message.get("tool_calls") or []
            if isinstance(call, dict)
        )
        _reply_chars = len(str(latest.get("content") or ""))
        if _call_chars > _reply_chars:
            return _blamed_role(message)
        break
    return _blamed_role(latest)


def _latest_turn_count(
    messages: list[dict], count_tokens: Callable[[list[dict]], int]
) -> tuple[int, bool]:
    if not messages:
        return 0, False
    try:
        return int(count_tokens(messages[-1:])), True
    except Exception:
        return int(estimate_messages_tokens(messages[-1:])), False


def _shared_prompt_tokens(count_tokens: Callable[[list[dict]], int]) -> int:
    try:
        return max(0, int(count_tokens([])))
    except Exception:
        return 0


def _marginal_turn_count(
    fitted: list[dict], count_tokens: Callable[[list[dict]], int], irreducible_tokens: int
) -> Optional[int]:
    """`irreducible_tokens` must be the count of `fitted`."""
    try:
        return int(irreducible_tokens) - int(count_tokens(list(fitted)[:-1]))
    except Exception:
        return None


def turn_diagnosis(
    messages: list[dict],
    count_tokens: Callable[[list[dict]], int],
    *,
    irreducible_tokens: int,
    fitted: Optional[list[dict]] = None,
) -> dict[str, Any]:
    """latest_turn_exact False: the two counts use different units; do not compare them."""
    if not messages:
        return {
            "latest_turn_tokens": 0,
            "latest_turn_role": "",
            "shared_prompt_tokens": 0,
            "latest_turn_exact": True,
        }
    latest, exact = _latest_turn_count(messages, count_tokens)
    shared = _shared_prompt_tokens(count_tokens) if exact else 0
    if exact and latest <= shared:
        # Gemma-4 renders a lone tool turn as nothing, so price it by difference.
        marginal = _marginal_turn_count(
            fitted if fitted is not None else messages, count_tokens, irreducible_tokens
        )
        if marginal is not None and marginal > 0:
            latest = marginal + shared
        else:
            latest = int(estimate_messages_tokens(messages[-1:]))
            shared = 0
            exact = False
    # A floor at or above either side would leave no ratio to compare.
    shared = max(0, min(shared, latest - 1, int(irreducible_tokens) - 1))
    return {
        "latest_turn_tokens": latest,
        "latest_turn_role": _blamed_role_for_turn(messages),
        "shared_prompt_tokens": shared,
        "latest_turn_exact": bool(exact),
    }


def clamp_compaction_headroom_ratio(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return None
    if ratio != ratio:  # NaN
        return None
    return max(0.0, min(0.9, ratio))


def estimated_once(messages: list[dict], estimate_message: Callable[[dict], int]) -> Callable:
    """``estimate_message`` that measures each of ``messages`` once; they must stay alive and unchanged."""
    sizes: dict[int, Optional[int]] = {id(message): None for message in messages}

    def estimate(message: dict) -> int:
        if id(message) not in sizes:
            return estimate_message(message)
        size = sizes[id(message)]
        if size is None:
            size = sizes[id(message)] = estimate_message(message)
        return size

    return estimate


def _counted_overflow(
    messages: list[dict],
    target: int,
    count_tokens: Callable[[list[dict]], int],
    estimate_message: Callable[[dict], int],
    protected_message_ids: Optional[set[int]] = None,
) -> Optional[tuple[list[dict], int, int]]:
    """Older turns only add tokens, so this proves overflow without a full render (#21257)."""
    if target <= 0:
        return None
    total = sum(estimate_message(m) for m in messages)
    alive = {id(m) for m in messages}
    span = target * 1.5
    while span < total:
        window, dropped = truncate_oldest_messages(
            messages,
            span / total,
            protected_message_ids = protected_message_ids,
            estimate_message = estimate_message,
        )
        if not dropped or not _renders_as_in_history(messages, window, alive):
            return None
        tokens = count_tokens(window)
        # A filler turn is absent from the history; a whole prompt around one bounds its cost.
        fillers = [m for m in window if id(m) not in alive]
        proven = tokens - (
            len(fillers) * count_tokens([{"role": "user", "content": "."}, fillers[0]])
            if fillers
            else 0
        )
        if proven > target:
            return window, dropped, tokens
        density = tokens / max(1, sum(estimate_message(m) for m in window))
        span = max(span * 1.5, 1.25 * target / max(density, 1e-6))
    return None


def _renders_as_in_history(messages: list[dict], window: list[dict], alive: set[int]) -> bool:
    """An older assistant or tool turn kept without the reply after it can render more (e.g. GPT-OSS analysis)."""
    kept = 0
    while (
        kept < len(window)
        and kept < len(messages)
        and window[len(window) - 1 - kept] is messages[len(messages) - 1 - kept]
    ):
        kept += 1
    return all(
        id(m) not in alive or m.get("role") in ("system", "developer", "user")
        for m in window[: len(window) - kept]
    )


def _calibrated_total(
    total_estimate: int, window: list[dict], window_tokens: int, estimate_message
) -> int:
    return int(total_estimate * window_tokens / max(1, sum(estimate_message(m) for m in window)))


def fit_rolling_context(
    messages: list[dict],
    *,
    context_length: int,
    max_tokens: Optional[int],
    count_tokens: Callable[[list[dict]], int],
    protected_message_ids: Optional[set[int]] = None,
    reserve_tokens: int = 0,
    sticky_dropped: int = 0,
    keeps_boundary: bool = False,
    headroom_ratio: Optional[float] = None,
    estimate_message: Callable[[dict], int] = estimate_message_tokens,
    replay_only: bool = False,
    on_evict: Optional[Callable[[], None]] = None,
) -> tuple[list[dict], Optional[dict[str, Any]]]:
    if context_length <= 1:
        return messages, None

    prompt_target = prompt_budget(context_length, max_tokens)
    estimate_message = estimated_once(messages, estimate_message)
    fitted = list(messages)
    dropped_total = 0
    proof = _counted_overflow(
        fitted, prompt_target, count_tokens, estimate_message, protected_message_ids
    )
    if proof is None:
        initial_tokens = current_tokens = count_tokens(fitted)
    else:
        window, window_dropped, window_tokens = proof
        initial_tokens = current_tokens = max(
            prompt_target + 1,
            _calibrated_total(
                sum(estimate_message(m) for m in fitted), window, window_tokens, estimate_message
            ),
        )

    # A saved boundary is branch-specific: it must not evict a chat that fits.
    if sticky_dropped > 0 and initial_tokens > prompt_target:
        candidate, dropped = truncate_oldest_messages(
            fitted,
            1.0,
            protected_message_ids = protected_message_ids,
            min_dropped = sticky_dropped,
            estimate_message = estimate_message,
        )
        if dropped:
            fitted = candidate
            dropped_total = dropped
            current_tokens = count_tokens(fitted)

    if replay_only:
        return fitted, {
            "dropped_messages": dropped_total,
            "prompt_tokens_before": initial_tokens,
            "prompt_tokens_after": current_tokens,
            "context_length": context_length,
            "fits": current_tokens <= prompt_target,
        }

    adopted = proof is not None and dropped_total == 0
    if adopted:
        fitted, dropped_total, current_tokens = window, window_dropped, window_tokens

    trim_target = prompt_target
    # Keyed on the ratio: `headroom` is also zero when the caller keeps no boundary.
    min_bite = True
    if current_tokens > prompt_target:
        # Summed, not max()'d: the reserve is spent at once on recalled passages.
        ratio = clamp_compaction_headroom_ratio(headroom_ratio)
        if ratio is None:
            ratio = _COMPACTION_HEADROOM_RATIO
        min_bite = ratio > 0
        headroom = int(prompt_target * ratio) if keeps_boundary else 0
        trim_target = max(1, prompt_target - reserve_tokens - headroom)

    def _bite(total: int) -> tuple[list[dict], int]:
        keep_ratio = trim_target / max(1, total)
        return truncate_oldest_messages(
            fitted,
            min(0.95, keep_ratio) if min_bite else keep_ratio,
            protected_message_ids = protected_message_ids,
            estimate_message = estimate_message,
        )

    if on_evict is not None and current_tokens > trim_target:
        on_evict()
    while current_tokens > trim_target:
        candidate, dropped = _bite(current_tokens)
        if dropped == 0:
            break
        fitted = candidate
        dropped_total += dropped
        current_tokens = count_tokens(fitted)
    if adopted and current_tokens <= trim_target:
        # Bites price turns by window density, which over-cuts a mixed history.
        lo, upper = window_dropped, dropped_total
        mid = upper - 1
        while upper - lo > 1:
            candidate, cut = truncate_oldest_messages(
                messages,
                1.0,
                protected_message_ids = protected_message_ids,
                min_dropped = mid,
                estimate_message = estimate_message,
            )
            if cut < dropped_total:
                tokens = count_tokens(candidate)
                if tokens > trim_target:
                    lo = cut
                    mid = (lo + upper) // 2
                    continue
                fitted, dropped_total, current_tokens = candidate, cut, tokens
            upper = mid
            mid = (lo + upper) // 2

    if current_tokens > prompt_target:
        if proof is not None:
            # The rescue below keys on the real total; an extrapolated one can flip it.
            over = _counted_overflow(
                messages, context_length - 1, count_tokens, estimate_message, protected_message_ids
            )
            initial_tokens = max(initial_tokens, over[2]) if over else count_tokens(messages)
        # llama-server refuses at n_ctx, so stay strictly under it.
        reply_floor = min(
            max(1, context_length // _RESCUE_REPLY_FLOOR_DIVISOR),
            context_length - prompt_target,
        )
        rescued = (
            dropped_total > 0
            and initial_tokens >= context_length
            and current_tokens + reply_floor <= context_length
        )
        return (fitted if rescued else messages), {
            "fits": False,
            "dropped_messages": dropped_total if rescued else 0,
            "prompt_tokens_before": initial_tokens,
            "prompt_tokens_after": current_tokens if rescued else initial_tokens,
            "irreducible_tokens": current_tokens,
            **turn_diagnosis(
                messages, count_tokens, irreducible_tokens = current_tokens, fitted = fitted
            ),
            "context_length": context_length,
            "prompt_target": prompt_target,
        }
    if dropped_total == 0:
        return messages, None
    return fitted, {
        "dropped_messages": dropped_total,
        "prompt_tokens_before": initial_tokens,
        "prompt_tokens_after": current_tokens,
        "context_length": context_length,
        "fits": True,
    }


# Must match the note withSandboxAttachmentPaths writes (sandbox-attachments.ts).
_CHANGE_AT = r'(?:edit|save your change to) "(?:[^"\\\n]|\\.)*"(?: in the project)?'
_SANDBOX_ATTACHMENT_NOTE_RE = re.compile(
    r"\[(?P<name>[^\n]*?): its text is below, so answer from it\. For calculations, the python tool has the "
    r'file at path = (?P<path>"(?:[^"\\\n]|\\.)*")(?:;[^\n]*?)??'
    rf"(?P<edit>; to change the file, {_CHANGE_AT}"
    rf"|; only when the user asks to change this file, {_CHANGE_AT}; a new version gets its own file"
    r'|; "(?:[^"\\\n]|\\.)*" only says which file is meant'
    r'; answer a question or a wish for ideas, such as "how about \.\.\.\?", "what if \.\.\.\?", "how would this sound \.\.\.\?", '
    r'"could this be shorter\?" or "suggest \.\.\.", with a suggestion and without changing the file; only when the user tells you '
    r'to change this file, such as "shorten this", "translate this" or "can you make this \.\.\.\?", '
    rf'{_CHANGE_AT}; when in doubt, as with "could this be shorter", only answer; '
    r"a second version gets its own file)?\]\n"
)
_SANDBOX_ATTACHMENT_NOTE_KEY = ": its text is below, so answer from it. For calculations, the python tool has the file at path = "
_ATTACHMENT_OPEN_RE = re.compile(r"<(?P<tag>[A-Za-z_][\w-]*)(?:\s[^\n]*)?>\n")
# The browser parsers' header (runtime-provider.tsx): no closing tag.
_LABELLED_TEXT_RE = re.compile(r"\[[A-Z]+: [^\n]*\]\n")
_TRAILING_NOTES_RE = re.compile(r"(?:\n{1,2}\[[^\n]*\])*")
_ATTACHMENT_FIT_MARGIN = 0.125
# No tokenizer packs more characters into one token, so a longer body cannot fit.
_MAX_CHARS_PER_TOKEN = 16


def _sandbox_attachment_notes(text: str):
    """Linear, unlike the regex's ``finditer``, which retries from every ``[``."""
    found = text.find(_SANDBOX_ATTACHMENT_NOTE_KEY)
    while found >= 0:
        end = text.find("\n", found)
        if end < 0:
            return
        start = text.find("[", text.rfind("\n", 0, found) + 1, end)
        if start >= 0 and text[end - 1] == "]":
            note = _SANDBOX_ATTACHMENT_NOTE_RE.match(text, start, end + 1)
            if note:
                yield note
        found = text.find(_SANDBOX_ATTACHMENT_NOTE_KEY, end)


def _attachment_spans(text: str):
    # A file may quote the note: an attachment needs content after it (#16913).
    notes, openers, fences = [], [], []
    for note in _sandbox_attachment_notes(text):
        fences.append(note.start())
        opened = _ATTACHMENT_OPEN_RE.match(text, note.end())
        if opened or _LABELLED_TEXT_RE.match(text, note.end()):
            notes.append(note)
            openers.append(opened)
    # Wrappers pair like brackets; an unclosed one runs to the next note.
    pending = [i for i, opened in enumerate(openers) if opened]
    ends, open_by_tag, nxt = {}, {}, 0
    tags = {openers[i].group("tag") for i in pending}
    closings = (
        re.compile("\n</(?P<tag>" + "|".join(map(re.escape, sorted(tags))) + ")>") if tags else None
    )
    for closed in closings.finditer(text) if closings else ():
        if nxt == len(pending) and not any(open_by_tag.values()):
            break
        while nxt < len(pending) and openers[pending[nxt]].end() <= closed.start():
            open_by_tag.setdefault(openers[pending[nxt]].group("tag"), []).append(pending[nxt])
            nxt += 1
        if open_by_tag.get(closed.group("tag")):
            ends[open_by_tag[closed.group("tag")].pop()] = closed.end()
    index = 0
    while index < len(notes):
        note, opened, extent = notes[index], openers[index], ends.get(index, -1)
        index += 1
        while index < len(notes) and notes[index].start() < extent:
            index += 1
        body = text[note.end() : notes[index].start() if index < len(notes) else len(text)]
        if extent < 0:
            yield note, "", body, "", ""
            continue
        closing = f"\n</{opened.group('tag')}>"
        # A later note-shaped line fences the search for the close tag.
        fence = bisect.bisect_left(fences, extent)
        limit = fences[fence] if fence < len(fences) else len(text)
        close = text.rfind(closing, opened.end(), min(limit, note.end() + len(body))) - note.end()
        yield (
            note,
            opened.group(0),
            body[opened.end() - note.end() : close],
            closing,
            body[close + len(closing) :],
        )


def _cut_attachment_bodies(text: str, keep_chars: int, *, excerpt: bool) -> str:
    # Split off first: a PDF's text has no closing tag, so they would be cut as part of it.
    files, named = _split_named_lines(text)
    spans = list(_attachment_spans(files))
    if not spans:
        return text
    out = [files[: spans[0][0].start()]]
    for note, opened, inner, close, tail in spans:
        name, path = note.group("name"), note.group("path")
        if len(inner) <= keep_chars:
            out.append(note.group(0) + opened + inner + close + tail)
            continue
        total = inner.count("\n") + (0 if inner.endswith("\n") else 1)
        kept = inner[:keep_chars] if excerpt else ""
        kept = kept[: kept.rindex("\n") + 1] if "\n" in kept else ""
        where = (
            f"The whole file is at path = {path} in the python tool's working directory, so read the part you "
            "need with python"
        )
        if kept:
            out.append(
                f"{note.group(0)}{opened}{kept[:-1]}{close}\n[{name} is too long for the context window: "
                f"only its first {kept.count(chr(10))} of {total} lines are above. {where} instead of answering "
                f"from this excerpt.]{tail}"
            )
        else:
            out.append(
                f"[{name} ({total} lines) is too long for the context window to show. "
                f"{where}{note.group('edit') or ''}.]{tail}"
            )
    return "".join(out) + named


def _cut_content(content: Any, keep_chars: int, *, excerpt: bool) -> Any:
    if isinstance(content, str):
        return _cut_attachment_bodies(content, keep_chars, excerpt = excerpt)
    if isinstance(content, list):
        return [
            {**part, "text": _cut_attachment_bodies(part["text"], keep_chars, excerpt = excerpt)}
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
            else part
            for part in content
        ]
    return content


def _split_named_lines(text: str) -> tuple[str, str]:
    """The frontend (named-lines.ts) ends a turn with ``<attachment_lines>`` blocks."""
    closing, named = "\n</attachment_lines>", ""
    while (end := text.rfind(closing)) >= 0:
        end += len(closing)
        start = text.rfind("\n<attachment_lines name=", 0, end)
        if start < 0 or not _TRAILING_NOTES_RE.fullmatch(text, end):
            break
        text, named = text[:start] + text[end:], text[start:end] + named
    return text, named


def _without_named_lines(content: Any) -> Any:
    if isinstance(content, list):
        return [
            {**part, "text": _without_named_lines(part["text"])}
            if isinstance(part, dict) and isinstance(part.get("text"), str)
            else part
            for part in content
        ]
    return _split_named_lines(content)[0] if isinstance(content, str) else content


def _attachment_body_chars(message: dict) -> int:
    content = message.get("content")
    if isinstance(content, str):
        texts = [content]
    elif isinstance(content, list):
        texts = [
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
    else:
        return 0
    return max(
        (len(span[2]) for text in texts for span in _attachment_spans(_without_named_lines(text))),
        default = 0,
    )


def fit_oversized_attachments(
    messages: list[dict],
    *,
    context_length: int,
    max_tokens: Optional[int],
    count_tokens: Callable[[list[dict]], int],
) -> list[dict]:
    """Rewrites in place: a copy would be archived as evicted."""
    if not context_length or context_length <= 1:
        return messages
    attached = [
        index
        for index, message in enumerate(messages)
        if message.get("role") == "user" and _attachment_body_chars(message)
    ]
    named = [
        (index, bare)
        for index, message in enumerate(messages)
        if message.get("role") == "user"
        and (bare := _without_named_lines(message.get("content"))) != message.get("content")
    ]
    if not attached and not named:
        return messages
    budget = prompt_budget(context_length, max_tokens)
    # The margin sizes a cut; it never decides one, or a file that fits would lose its end.
    target = int(budget * (1 - _ATTACHMENT_FIT_MARGIN))
    if count_tokens(messages) <= budget:
        return messages
    latest = max(index for index, message in enumerate(messages) if message.get("role") == "user")
    base = [message for message in messages if message.get("role") == "system"]
    for index, bare in named:
        message = messages[index]

        def smallest(content: Any) -> int:
            content = _cut_content(content, 0, excerpt = index == latest)
            return count_tokens([*base, {**message, "content": content}])

        if smallest(message["content"]) > budget >= smallest(bare):
            message["content"] = bare
    for index in attached:
        message = messages[index]
        excerpt = index == latest
        longest = _attachment_body_chars(message)

        def fits(keep_chars: int, limit: int = target) -> bool:
            content = _cut_content(message["content"], keep_chars, excerpt = excerpt)
            return count_tokens([*base, {**message, "content": content}]) <= limit

        cap = target * _MAX_CHARS_PER_TOKEN
        if (longest <= budget * _MAX_CHARS_PER_TOKEN and fits(longest, budget)) or (
            excerpt and not fits(0, budget)
        ):
            continue
        low, high = 0, min(longest, cap) if fits(0) else 0
        while high - low > 64:
            middle = (low + high) // 2
            if fits(middle):
                low = middle
            else:
                high = middle
        message["content"] = _cut_content(message["content"], low, excerpt = excerpt)
    return messages
