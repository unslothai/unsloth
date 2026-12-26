# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Message-aware rolling context helpers for local chat inference."""

from __future__ import annotations

import json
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


def _message_without_unpriced_media(message: dict, priced: frozenset = frozenset()) -> dict:
    content = message.get("content")
    if not isinstance(content, list):
        return message
    countable = [
        part
        for part in content
        if not (isinstance(part, dict) and part.get("type") in _UNPRICED_MEDIA_TYPES - priced)
    ]
    if len(countable) == len(content):
        return message
    copy = dict(message)
    copy["content"] = countable or ""
    return copy


_IMAGE_PART_TYPES = frozenset(("image_url", "input_image"))
# One token per repeat on the tokenizers Studio serves, so N repeats count as N tokens (#14968).
_IMAGE_STAND_IN_TOKEN = " the"


def _image_stand_in(tokens: int) -> dict:
    return {"type": "text", "text": _IMAGE_STAND_IN_TOKEN * max(0, int(tokens))}


def _message_with_priced_images(message: dict, price_image: Callable[[dict], int]) -> dict:
    """Counting copy only: replace images and priced audio with token stand-ins."""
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
    """Keep the text and charge media with a known token price."""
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
    """(width, height) of an inline image part, or None when it cannot be read cheaply."""
    # Chat Completions nests {"url": ...}; Responses' input_image carries the string directly.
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


# Base64/hex/minified JSON run 1.1-2.8 chars/token vs 3.3 for English; 64 since base64 wraps at 76.
_DENSE_RUN_CHARS = 64
# Two characters per token, not one: stays below the measured cost of every sample, so no turn is over-priced.
_DENSE_RUN_CHARS_PER_TOKEN = 2
_DENSE_RUN_RE = re.compile(r"\S{%d,}" % _DENSE_RUN_CHARS)


def estimate_messages_tokens_conservative(
    messages: list[dict], *, dense_ascii: bool = False
) -> int:
    """Long unbroken runs are charged as blobs; ``dense_ascii`` charges all ASCII that way."""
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
    """Split messages into the turn groups the rolling window evicts as single units."""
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
    """The user turn Studio writes behind the notes of a cut thought."""
    from core.inference.tool_call_parser import continue_after_length_message
    return (
        message.get("role") == "user" and message.get("content") == continue_after_length_message()
    )


def newest_users_group(groups: list[list[dict]]) -> Optional[int]:
    for at in range(len(groups) - 1, -1, -1):
        if any(m.get("role") == "user" and not goes_on_from_notes(m) for m in groups[at]):
            return at
    return None


def window_groups(messages: list[dict]) -> list[list[dict]]:
    """``group_turns``, with the notes of a cut thought beside the turn that goes on from them."""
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
    """A shorter copy. What tracks messages by identity must not take its ``source`` for dropped."""

    def __init__(self, message: dict, **shown):
        super().__init__(message, **shown)
        self.source = source_of(message)

    def __reduce__(self):
        return dict, (dict(self),)


class WithoutThought(Shortened):
    def __init__(self, message: dict):
        super().__init__(message)
        self.pop("reasoning_content", None)


# Set while a prompt is counted as if the template did not keep the thoughts of earlier turns.
counted_without_thoughts: ContextVar[bool] = ContextVar("counted_without_thoughts", default = False)


# Tokens of the look-ups that left the prompt: a replayed boundary must not fill their place with
# older turns, or the text far before the newest question would change.
left_out_tokens: ContextVar[int] = ContextVar("left_out_tokens", default = 0)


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
    """Drop oldest turns, keeping system messages and the latest. ``min_dropped`` evicts past the
    fit, so a boundary can be re-applied."""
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
    # The newest notes are the only copy of a cut thought: each set is made from the ones before.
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
    """Text-only lower bound: ``/apply-template`` misses tokens the multimodal processor adds later.
    The request still sends every media part. ``priced`` part types are kept: the caller counts them."""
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
    """Prompt tokens left after reply room; exported so recall and client share one formula."""
    if context_length <= 1:
        return context_length
    requested = max_tokens if max_tokens is not None and max_tokens > 0 else context_length
    return context_length - min(requested, max(1, context_length // 4))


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
    """Keeps the real window as context_length when the reply reserve alone moves the trigger (refusal wording reads it)."""
    if not percent or window <= 1:
        return window, max_tokens
    target = prompt_trigger(window, percent)
    reserve = window - target
    if reserve <= max(1, window // 4):
        return window, reserve
    return context_length_for_prompt_budget(target, None), None


_RETRIEVAL_BUDGET_SHARE = 0.5

# Small on purpose: missing the reserve is survivable, so this only rules out the stub-answer end.
_RESCUE_REPLY_FLOOR_DIVISOR = 16


def retrieval_budget(
    context_length: int,
    max_tokens: Optional[int],
    prompt_tokens: int,
    *,
    reply_returns: bool = False,
) -> int:
    """Retrieval room: at most half the budget with reply_returns, as the reply is protected."""
    target = prompt_budget(context_length, max_tokens)
    room = max(0, target - int(prompt_tokens or 0))
    if reply_returns:
        room = min(room, int(target * _RETRIEVAL_BUDGET_SHARE))
    return room


# Headroom for the tokenizer disagreeing with the character-based estimate that sized a result.
_TOOL_RESULT_BUDGET_BUFFER = 0.99

# Charged only when the result is really cut, never up front.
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
    """Whether the next prompt fits given an EMPTY result. `tool_result_budget` clamps at zero,
    which reads as cut-hard rather than as the refusal it is."""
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
    """Least reply room a turn must leave to be worth running. Not `prompt_budget`, which reserves
    all of `max_tokens` and refused 3,504-token turns at a 4096 window; llama-server admits on
    size alone (`n_tokens() >= n_ctx`)."""
    return max(1, context_length // _RESCUE_REPLY_FLOOR_DIVISOR)


# How much must be at stake before a receipt is worth the edit; below this the placeholder is a wash.
_PATH_KEYS = frozenset({"path", "file_path", "filePath"})
_RECEIPT_PATH_MAX_CHARS = 120

_ARG_COMPACTION_FLOOR_CHARS = 1024
# Not zero: a receipt is about 100 characters, so eliding anything shorter grows the call.
_ARG_COMPACTION_AGGREGATE_LEAF_FLOOR = 256
# Matches the per-leaf floor: the same amount of window either way.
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
    """Receipt replacing a completed call's arguments, or None to keep them; names the path, since a
    bare [omitted] reads as failure and draws a retry of the same oversized write."""
    # Not a default: the constant is defined below.
    phrase = phrase or _completed_phrase_for(name, reply)
    if not isinstance(arguments, str):
        return None
    # Refused calls skip the floor (prompt already over); size check still stops growth.
    refused = phrase == _REFUSED_PHRASE
    if not refused and len(arguments) < _ARG_COMPACTION_TOTAL_FLOOR_CHARS:
        return None
    try:
        parsed = json.loads(arguments)
    except Exception:
        # Size-only receipt; worded from phrase so a REFUSED call is not replayed as run.
        _unparseable = json.dumps(
            {"_unsloth_compacted": f"{len(arguments)} chars {phrase.format(where = '')}"},
            ensure_ascii = False,
        )
        # Checked here too: a short refused call could get a receipt longer than it replaces.
        return _unparseable if len(_unparseable) < len(arguments) else None
    if not isinstance(parsed, dict):
        return None
    path = parsed.get("path") or parsed.get("file_path") or parsed.get("filePath")
    elided = 0

    # Chosen from the TOTAL so many medium edits still compact.
    _leaf_floor = (
        # A refused call takes what it can get, floored only where a leaf is shorter than its receipt.
        _REFUSED_LEAF_FLOOR
        if refused
        else _ARG_COMPACTION_AGGREGATE_LEAF_FLOOR
        if _total_leaves(parsed) >= _ARG_COMPACTION_TOTAL_FLOOR_CHARS
        else _ARG_COMPACTION_FLOOR_CHARS
    )

    def _shrink(value: Any, key: str = "") -> Any:
        """Elide every large string at any depth: `edit_file` takes an `edits` ARRAY, so content
        sits at `edits[i].new_string`."""
        nonlocal elided
        # Path keys are never elided: they name the file, and the receipt promises its content.
        if key in _PATH_KEYS:
            return value
        if isinstance(value, str) and len(value) >= _leaf_floor:
            elided += len(value)
            # Path repeats per leaf only when cheaper than its field; always kept as is.
            where = (
                f" to {path}"
                if path and key not in _PATH_KEYS and len(str(path)) <= _RECEIPT_PATH_MAX_CHARS
                else ""
            )
            # `old_string` names text the edit REMOVED; the completed phrasing is true only of `new_string`.
            leaf_phrase = _COMPLETED_NEUTRAL_PHRASE if key == "old_string" else phrase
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
    # Never grow the prompt to describe it: bulk spread over many small fields leaves nothing worth eliding.
    return compacted if len(compacted) < len(arguments) else None


# A leaf shorter than its own receipt costs room to elide.
_REFUSED_LEAF_FLOOR = 110
_REFUSED_PHRASE = (
    "of arguments you sent, elided; this call was refused before it ran and nothing was written"
)
# Must not read as tool OUTPUT: the model concluded its file was mangled.
_COMPLETED_PHRASE = "of arguments you sent, already written{where}; elided to save room. Not tool output; the file on disk holds it."
# Neutral receipt for python, terminal, search, MCP; file wording said code arg was on disk.
_COMPLETED_NEUTRAL_PHRASE = (
    "of arguments you sent, elided to save room; the call already ran. Not tool output"
)
_FILE_WRITING_TOOLS = frozenset({"edit_file"})

# Bracketed = leaf receipt, bare = `_unsloth_compacted` receipt for unparseable arguments.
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


# Failed replies ran but missed the ask; file wording would claim a write that never landed.
_FAILED_REPLY_MARKERS = ("error", "failed", "not found", "no such file", "traceback")

# `_fit_result_to_room` swaps even an `Error: ...` for a stub without the markers above.
_INCONCLUSIVE_REPLY_MARKERS = (
    "no context room left",
    "chars for the model;",
    "edit(s) of this call were not made",
)


def _reply_proves_a_write(name: str, content: object) -> bool:
    """Needs a file tool and a non-failure reply: the name alone misleads, as python can write."""
    if name not in _FILE_WRITING_TOOLS:
        return False
    if not isinstance(content, str):
        return False
    lowered = content.lower()
    if any(marker in lowered for marker in _INCONCLUSIVE_REPLY_MARKERS):
        return False
    head = content[:200].strip().lower()
    return not any(marker in head for marker in _FAILED_REPLY_MARKERS)


def _completed_phrase_for(name: str, reply: object = None) -> str:
    return _COMPLETED_PHRASE if _reply_proves_a_write(name, reply) else _COMPLETED_NEUTRAL_PHRASE


def compact_executed_call_arguments(messages: list[dict], call_id: str) -> list[dict]:
    """Compacts arguments of one just-run call even if protected; None, not the receipt: it is per tool."""
    return _compact_one_call(messages, call_id, None)


_THOUGHT_END_CHARS = 600


def ends_of_own_text(message: dict) -> dict:
    ends = {}
    for key, mark in (("reasoning_content", ""), ("content", "[… omitted …]\n")):
        if not isinstance(message.get(key), str):
            continue
        # A thought written into the answer stays closed.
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
    """Drop declined call's arguments, named as never sent; refusal replies still cost prompt."""
    return _compact_one_call(messages, call_id, _REFUSED_PHRASE)


def _last_index_with_call(messages: list[dict], call_id: str) -> int:
    """Call ids repeat across turns (call_0 each turn), so take only the last match."""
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
    """Receipt worded by phrase; None lets the tool choose, as only file tools may claim disk."""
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


# A `role=tool` reply proves an ANSWER, not an execution: the approval gate answers a declined call with one.
_DID_NOT_RUN_MARKERS = (
    "the user declined to run this tool call",
    "could not be read",
    "nothing ran",
    "nothing was run",
    "nothing was written",
    "this call did not run",
)


def _reply_shows_execution(content: object) -> bool:
    if not isinstance(content, str):
        return True
    head = content[:200].strip().lower()
    return not any(marker in head for marker in _DID_NOT_RUN_MARKERS)


def _executed_call_sites(messages: list[dict]) -> "dict[tuple[int, str], object]":
    """Keyed by site not id: ids restart each turn; an old success vouched for a declined call."""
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
        # Newest pending: a stale older site under the same id would leave the real call uncompactable.
        site = sites.pop()
        if _reply_shows_execution(message.get("content")):
            executed[(site, str(call_id))] = message.get("content")
    return executed


def _compactable_calls(messages: list[dict], protect_last: int) -> list[tuple[int, int, str, int]]:
    """(message index, call position, receipt, chars saved) per answered call, oldest first."""
    answered = _executed_call_sites(messages)
    if not answered:
        return []
    limit = max(0, len(messages) - int(protect_last or 0))
    found: list[tuple[int, int, str, int]] = []
    for index, message in enumerate(messages[:limit]):
        calls = message.get("tool_calls")
        if message.get("role") != "assistant" or not isinstance(calls, list):
            continue
        for position, call in enumerate(calls):
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict) or (index, str(call.get("id") or "")) not in answered:
                continue
            replacement = _compacted_arguments(
                str(function.get("name") or ""),
                function.get("arguments"),
                reply = answered[(index, str(call.get("id") or ""))],
            )
            if replacement is not None:
                saved = len(str(function.get("arguments") or "")) - len(replacement)
                found.append((index, position, replacement, saved))
    return found


def _newest_freeing(calls: list[tuple[int, int, str, int]], free_chars: int) -> int:
    """How many of the newest calls it takes to save `free_chars` characters."""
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
) -> tuple[list[dict], int]:
    """Rewrites only the replayed copy, leaving the stored thread and tool arguments byte-identical;
    `free_chars` compacts newest first, so the cached prefix survives longest (#21522)."""
    calls = _compactable_calls(messages, protect_last)
    if free_chars is not None:
        calls = calls[len(calls) - _newest_freeing(calls, free_chars) :]
    return _with_receipts(messages, calls)


# Chars per token, roughly 3-4 for code and prose; the exact recount catches any shortfall.
_ARG_CHARS_PER_TOKEN = 4


def compact_newest_tool_arguments(
    messages: list[dict],
    *,
    tokens_to_free: int,
    fits: Callable[[list[dict]], bool],
    protect_last: int = 0,
) -> tuple[list[dict], int]:
    """Fewest newest calls that `fits` accepts, from the character estimate up; every call when none
    does or no larger count was verified before a recount raised. No headroom: it moved the change
    back past the checkpoints a hybrid model resumes from."""
    calls = _compactable_calls(messages, protect_last)
    if not calls:
        return messages, 0

    def newest(count: int) -> tuple[list[dict], int]:
        return _with_receipts(messages, calls[len(calls) - count :])

    def accepted(count: int) -> Optional[bool]:
        """None when the recount raised: a failing tokenizer would fail every probe after it, slowly."""
        try:
            return bool(fits(newest(count)[0]))
        except Exception:
            return None

    estimate = _newest_freeing(calls, max(1, int(tokens_to_free)) * _ARG_CHARS_PER_TOKEN)
    verdict = accepted(estimate) if estimate < len(calls) else False
    if verdict:
        return newest(estimate)
    # Bisect above a short estimate; `enough` stays verified or every call, so a raising recount stops there.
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
    """Index of the first replaced message; compactions must keep the rest by identity."""
    for index, (old, new) in enumerate(zip(before, after)):
        if old is not new:
            return index
    return None if len(before) == len(after) else min(len(before), len(after))


def _blamed_role(message: dict) -> str:
    """Advice key is the role, except tool_calls turns, where a new reply is the wrong lever."""
    role = str(message.get("role") or "")
    if role == "assistant" and message.get("tool_calls"):
        # Smaller-file advice only when a FILE dominates; python or MCP payloads cannot shrink.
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
    """Blame the newest TURN, not the newest message: a `tool_calls` block renders only once
    answered, so the reply's marginal cost includes the call's arguments."""
    if not messages:
        return ""
    latest = messages[-1]
    if str(latest.get("role") or "") != "tool":
        return _blamed_role(latest)
    call_id = latest.get("tool_call_id")
    for message in reversed(messages[:-1]):
        role = str(message.get("role") or "")
        if role != "assistant":
            # Anything between the call and this reply means the reply belongs to no call.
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
        # Only when the CALL is the bigger half: a dominant tool result still gets the tool advice.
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
    """Estimated when the template refuses a lone tool result; the floor is for counts only."""
    if not messages:
        return 0, False
    try:
        return int(count_tokens(messages[-1:])), True
    except Exception:
        return int(estimate_messages_tokens(messages[-1:])), False


def _shared_prompt_tokens(count_tokens: Callable[[list[dict]], int]) -> int:
    """Measured token cost of an empty prompt (template, tools), subtracted from blame counts."""
    try:
        return max(0, int(count_tokens([])))
    except Exception:
        return 0


def _marginal_turn_count(
    fitted: list[dict], count_tokens: Callable[[list[dict]], int], irreducible_tokens: int
) -> Optional[int]:
    """What the newest turn ADDED, by difference against the same prompt without it, so the floor
    cancels. `irreducible_tokens` must be the count of `fitted`. None when the prefix cannot be
    priced."""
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
    """latest_turn_exact False means the two counts use different units and must not be compared."""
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
        # Gemma-4 renders a lone tool turn as nothing, so price it by difference, reported floor-inclusive.
        marginal = _marginal_turn_count(
            fitted if fitted is not None else messages, count_tokens, irreducible_tokens
        )
        if marginal is not None and marginal > 0:
            latest = marginal + shared
        else:
            # Nothing countable: price the message JSON, no floor; the estimate carries none.
            latest = int(estimate_messages_tokens(messages[-1:]))
            shared = 0
            # What is REPORTED is now the estimate, and that is what the flag describes.
            exact = False
    # Never all of either side: a floor at or above them would leave no ratio to compare.
    shared = max(0, min(shared, latest - 1, int(irreducible_tokens) - 1))
    return {
        "latest_turn_tokens": latest,
        "latest_turn_role": _blamed_role_for_turn(messages),
        "shared_prompt_tokens": shared,
        "latest_turn_exact": bool(exact),
    }


def clamp_compaction_headroom_ratio(value: Any) -> Optional[float]:
    """Overrides get the same ``[0, 0.9]`` clamp: a UI slider cannot drop the whole prompt."""
    if value is None:
        return None
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return None
    if ratio != ratio:  # NaN
        return None
    return max(0.0, min(0.9, ratio))


def _counted_overflow(
    messages: list[dict],
    target: int,
    count_tokens: Callable[[list[dict]], int],
    estimate_message: Callable[[dict], int],
    protected_message_ids: Optional[set[int]] = None,
) -> Optional[tuple[list[dict], int, int]]:
    """(window, dropped, tokens) for a newest window counted over target, else None.

    Older turns only add tokens, so this proves the whole history overflows without rendering it (#21257);
    a real count, since chars per token is unbounded (whitespace tokens) and templates drop past reasoning.
    """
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
        # A filler turn the cut inserts is absent from the history; a whole prompt around one bounds its cost.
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
    """Whether every kept turn renders as in the whole history: the history's own tail, with only
    system, developer, user or filler turns kept ahead of it. An older assistant or tool turn kept
    without the reply after it can render more (GPT-OSS shows a call's analysis once its final is gone)."""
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
    """Drops oldest turns; reserve_tokens never affects trimming; sticky_dropped replays the boundary."""
    if context_length <= 1:
        return messages, None

    prompt_target = prompt_budget(context_length, max_tokens)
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

    # Over budget: a saved boundary is branch-specific; rollback would evict a fitting chat.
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

    # Phase two: take a chunk out rather than skimming to the brim, so the boundary can stay put.
    trim_target = prompt_target
    # Keyed on the ratio, not `headroom`, which is zeroed for threadless and incognito requests that chose nothing.
    min_bite = True
    if current_tokens > prompt_target:
        # Summed, not max()'d: the reserve is spent at once on recalled passages. Only for callers that can restore
        # the boundary, since a deeper cut pays only if remembered.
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
        # Bites price turns by window density, which over-cuts a mixed history: refill the deepest cut that fits.
        # Cuts snap to whole turns, so `upper` bounds the cut sizes not yet tried.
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
        # Stay strictly under n_ctx (llama-server refuses at it); one token over loses history and answer.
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
            # FluxTransformerBlock / FluxSingleTransformerBlock: modulation goes via AdaLayerNormZero; this fuses the inline norm2 modulation and gated residual adds
            "irreducible_tokens": current_tokens,
            # `fitted` is what `current_tokens` prices, so the turn can be counted by difference rather than estimated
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


# withSandboxAttachmentPaths' note (sandbox-attachments.ts): only these attachments have a copy to point at.
_SANDBOX_ATTACHMENT_NOTE_RE = re.compile(
    r"\[(?P<name>[^\n]*?): its text is below, so answer from it\. For calculations, the python tool has the "
    r'file at path = (?P<path>"(?:[^"\\\n]|\\.)*")(?:;[^\n]*?)??'
    r'(?P<edit>; to change the file, (?:edit|save your change to) "(?:[^"\\\n]|\\.)*" in the project)?\]\n'
)
_SANDBOX_ATTACHMENT_NOTE_KEY = ": its text is below, so answer from it. For calculations, the python tool has the file at path = "
# The frontend's wrapper tag (attachment, pasted_text, document_annotations); the cut goes inside it.
_ATTACHMENT_OPEN_RE = re.compile(r"<(?P<tag>[A-Za-z_][\w-]*)(?:\s[^\n]*)?>\n")
# The browser parsers' header ("[PDF: name]", runtime-provider.tsx): their text has no closing tag.
_LABELLED_TEXT_RE = re.compile(r"\[[A-Z]+: [^\n]*\]\n")
_TRAILING_NOTES_RE = re.compile(r"(?:\n{1,2}\[[^\n]*\])*")
# Room left for the fit's own additions (carried block, recall), so a cut turn is not refused one step later.
_ATTACHMENT_FIT_MARGIN = 0.125
# No tokenizer packs more characters than this into one token, so a longer body cannot fit and is never counted.
_MAX_CHARS_PER_TOKEN = 16


def _sandbox_attachment_notes(text: str):
    """Same matches as ``_SANDBOX_ATTACHMENT_NOTE_RE.finditer``, but linear: finditer retries from every ``[``; at most one match per line."""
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
    """(note, open tag, inner text, close tag, trailing text) per sandbox-backed attachment."""
    # A note starts an attachment only when its content follows; a file quoting the note is text (#16913).
    notes, openers, fences = [], [], []
    for note in _sandbox_attachment_notes(text):
        fences.append(note.start())
        opened = _ATTACHMENT_OPEN_RE.match(text, note.end())
        if opened or _LABELLED_TEXT_RE.match(text, note.end()):
            notes.append(note)
            openers.append(opened)
    # Wrappers pair with closing tags like brackets, so a quoted attachment nests; an unclosed one runs to the next note.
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
        # A later note-shaped line still fences the search, so a stray close tag after it stays in the tail.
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
    """Attachments longer than ``keep_chars`` keep their first whole lines (``excerpt``) or only their path."""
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
    """The text without the ``<attachment_lines>`` blocks the frontend (named-lines.ts) ends a turn with, and those blocks."""
    closing, named = "\n</attachment_lines>", ""
    while (end := text.rfind(closing)) >= 0:
        end += len(closing)
        start = text.rfind("\n<attachment_lines name=", 0, end)
        # Only Studio's own bracketed notes (mcp_image.note_attached_image) may follow.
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
    """Cuts oversized sandbox-backed attachments so later requests render the same (newest keeps its
    start, older the path); rewrites in place, since a copy would be archived as evicted."""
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

        # Named lines only repeat the file, so they never cost the turn its place.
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
