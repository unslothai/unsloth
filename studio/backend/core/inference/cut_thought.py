# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Account-scoped recovery for interrupted local reasoning."""

from __future__ import annotations

import dataclasses
import hashlib
import sys
import threading
import time
from typing import Callable, Optional

# Own role, so recall tells it from live-branch turns; the branch filter never sees thoughts.
THOUGHT_ROLE = "thinking"
THOUGHT_DOCUMENT = f"earlier turn ({THOUGHT_ROLE})"
# Tokens dropped from the end of the cut thought: the window can stop it mid-word.
BACKTRACK_TOKENS = 8

# Long enough for the automatic continuation or a reply typed straight after; a later turn is a new topic.
_TTL_S = 3600.0
_CACHE_BYTES = 32 << 20
_CACHE_ENTRIES = 256
_REASONING_PROBE = "\u2063R\u2063"
_ANSWER_PROBE = "\u2063A\u2063"


@dataclasses.dataclass(frozen = True)
class Cut:
    thought: str
    close_marker: str = ""
    suffix: str = ""
    signatures: tuple[bytes, ...] = ()
    original: str = ""

    @property
    def emitted(self):
        return self.original or self.thought + self.suffix


_lock = threading.Lock()
# Thread ids are client-sent: key by account too, so no account takes another's thought.
_pending: dict[tuple[str, str], tuple[float, Cut]] = {}
_taken: dict[tuple[str, str], tuple[float, Cut]] = {}


def _key(thread_id: str) -> tuple[str, str]:
    from utils.account_context import current_account_id
    return current_account_id(), thread_id


def mark(
    thread_id: Optional[str],
    thought: str,
    close_marker: str = "",
    *,
    original: Optional[str] = None,
    continuing: bool = False,
) -> bool:
    """Records the cut thought; only for Studio-persisted threads, as recovery reads them back."""
    if not thread_id or not thought.strip() or not _persisted(thread_id):
        return False
    key = _key(thread_id)
    thought = thought.strip()
    emitted = original.strip() if original else thought
    # Detokenizing a prefix can split a Unicode character or normalize whitespace.
    exact = emitted.startswith(thought)
    suffix = emitted[len(thought) :] if exact else ""
    tail = " ".join(thought[-512:].split())
    signature = hashlib.blake2s(tail.encode(), digest_size = 16).digest()
    with _lock:
        _prune()
        signatures = ()
        if continuing:
            previous = _taken.get(key)
            if previous is None or signature in previous[1].signatures:
                return False
            signatures = previous[1].signatures
        cut = Cut(
            thought, close_marker, suffix, (*signatures[-2:], signature), "" if exact else emitted
        )
        _pending.pop(key, None)
        size = _size(key, cut)
        if size > _CACHE_BYTES:
            return False
        for cache in (_taken, _pending):
            size += sum(_size(k, entry) for k, (_, entry) in cache.items())
        for cache in (_taken, _pending):
            while cache and (size > _CACHE_BYTES or len(_taken) + len(_pending) >= _CACHE_ENTRIES):
                oldest = next(iter(cache))
                size -= _size(oldest, cache.pop(oldest)[1])
        _pending[key] = (time.monotonic(), cut)
    return True


def _size(key, cut):
    return sum(
        map(
            sys.getsizeof,
            (*key, cut.thought, cut.close_marker, cut.suffix, cut.original, *cut.signatures),
        )
    )


def _prune() -> None:
    """Drops expired entries; held under _lock. Without it every thread that ever cut keeps its thought."""
    now = time.monotonic()
    for cache in (_pending, _taken):
        for key in [key for key, (at, _) in cache.items() if now - at > _TTL_S]:
            del cache[key]


def take(thread_id: Optional[str]) -> Optional[Cut]:
    """The thread's cut thought, once; None when there is none or it is stale."""
    if not thread_id:
        return None
    key = _key(thread_id)
    with _lock:
        entry = _pending.pop(key, None)
        if entry is None or time.monotonic() - entry[0] > _TTL_S:
            return None
        _prune()
        _taken.pop(key, None)
        _taken[key] = (time.monotonic(), entry[1])
    return entry[1]


def recent(thread_id: Optional[str]) -> Optional[Cut]:
    """The cut this thread's recovery took, while its requests still run."""
    if not thread_id:
        return None
    with _lock:
        entry = _taken.get(_key(thread_id))
    if entry is None or time.monotonic() - entry[0] > _TTL_S:
        return None
    return entry[1]


def close_marker_from_template(render: Callable[[list[dict]], Optional[str]]) -> str:
    """The text a chat template writes between a finished thought and the answer, read by rendering
    one probe turn, so no per-model table is needed ("\\n</think>\\n\\n" for Qwen3,
    "\\n<channel|>" for Gemma 4, "<|end_message|><|message_model|><|content_text|>" for Inkling 2).
    Empty when the template does not render the thought."""
    try:
        rendered = render(
            [
                {"role": "user", "content": "x"},
                {
                    "role": "assistant",
                    "content": _ANSWER_PROBE,
                    "reasoning_content": _REASONING_PROBE,
                },
            ]
        )
    except Exception:  # noqa: BLE001 -- the marker is cosmetic: the template closes the thought anyway
        return ""
    if not isinstance(rendered, str):
        return ""
    start = rendered.find(_REASONING_PROBE)
    end = rendered.find(_ANSWER_PROBE, start + 1) if start != -1 else -1
    if start == -1 or end == -1:
        return ""
    return rendered[start + len(_REASONING_PROBE) : end]


def archive(thread_id: str, thought: str) -> bool:
    """Stores the thought where search_conversation looks; True when it is there to be found."""
    try:
        from core.rag import conversation_archive
        conversation_archive.archive_turns(thread_id, [{"role": THOUGHT_ROLE, "content": thought}])
        return bool(conversation_archive.enabled() and conversation_archive.can_archive(thread_id))
    except Exception:  # noqa: BLE001 -- recovery still compacts; only the search goes
        return False


def note(searchable: bool, transcript_path: Optional[str]) -> str:
    message = "The context filled during reasoning. Continue the task and reason further if needed."
    where = []
    if transcript_path:
        where.append(f"read the transcript at {transcript_path}")
    if searchable:
        where.append("use search_conversation")
    if where:
        message += f" To check prior work, {' or '.join(where)}."
    return message


def window_budget(
    context_length: Optional[int],
    prompt_tokens: Optional[int],
    max_tokens: Optional[int] = None,
    requested: Optional[int] = None,
) -> Optional[int]:
    """thinking_budget_tokens that leaves the answer room in the window, so llama-server closes the
    thought with the model's own end tag instead of the window cutting it. None: send nothing."""
    if not context_length or prompt_tokens is None:
        return requested
    room = context_length - prompt_tokens
    # A smaller max_tokens stops the reply first; the window cannot cut the thought then.
    if room <= 0 or (max_tokens is not None and 0 < max_tokens < room):
        return requested
    budget = room - max(room // 4, min(room // 2, 1024))
    return budget if requested is None or requested < 0 else min(budget, requested)


def _persisted(thread_id: str) -> bool:
    try:
        from core.rag import conversation_archive
        return bool(conversation_archive.can_archive(thread_id))
    except Exception:  # noqa: BLE001 -- unknown means "not ours": leave the next request alone
        return False


def _reset_for_tests() -> None:
    with _lock:
        _pending.clear()
        _taken.clear()
