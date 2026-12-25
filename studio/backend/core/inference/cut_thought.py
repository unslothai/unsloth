# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Account-scoped recovery for interrupted local reasoning."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import sys
import threading
import time
from collections import deque
from typing import Callable, Optional

from core.inference.decode_rate import summed_decode_rate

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
    emitted = original or thought
    # Detokenizing a prefix can split a Unicode character or normalize whitespace.
    exact = emitted.startswith(thought)
    suffix = emitted[len(thought) :] if exact else ""
    tail = " ".join(emitted[-1024:].split())[-512:]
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


NOTES_TOKENS = 600
_NOTES = (
    "The context is almost full, so before I go on I write down where I am. What is established so "
    "far (exact values and formulas), what I tried and ruled out, and what is left to do:\n\n"
)
_LAST_PART = "\n\nThe last part of my reasoning before these notes:\n"
_NOT_FOR_NOTES = {"grammar", "logit_bias", "stop", "stream_options", "thinking_budget_tokens"}


def thought_tail(thought: str, limit: int) -> str:
    """The end of a thought, from the start of a word."""
    thought = thought.strip()
    if len(thought) <= limit:
        return thought
    tail = thought[len(thought) - max(0, limit) :]
    return tail[re.match(r"\S*\s*", tail).end() :] or tail


@dataclasses.dataclass(frozen = True)
class CutThought:
    """A thought the window cut: ``written`` characters of it took ``spent`` tokens."""

    text: str
    written: int
    spent: int
    prompt_tokens: int
    window: int

    @property
    def _per_token(self) -> float:
        return max(1, self.written) / max(1, self.spent)

    @property
    def _room(self) -> int:
        carried = int((len(self.text) - self.written) / self._per_token)
        return max(self.window - max(0, self.prompt_tokens - carried), 1)

    def _last(self, tokens: int) -> str:
        return thought_tail(self.text, int(tokens * self._per_token))

    def ask_for_notes(
        self,
        payload: dict,
        before: list[dict],
        shown: bool = True,
    ) -> dict:
        """``shown``: the template keeps a thought beside a message's text; else the thought is text."""
        most = min(NOTES_TOKENS, self._room // 4)
        # Less room for the notes' opening, and for what the size estimate may miss.
        thought = self._last(self._room - most - 64 - self._room // 32)
        own = {"role": "assistant", "content": _NOTES, "reasoning_content": thought}
        if not shown:
            own = {"role": "assistant", "content": f"{thought}\n\n{_NOTES}"}
        asked = {
            **{key: value for key, value in payload.items() if key not in _NOT_FOR_NOTES},
            "messages": [*before, own],
            "max_tokens": most,
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
        return {**asked, "tool_choice": "none"} if "tools" in asked else asked

    def carried_on(self, notes: str) -> str:
        if not notes.strip():
            return f"Where I had got to:\n{self._last(self._room // 2)}"
        return f"{notes.strip()}{_LAST_PART}{self._last(self._room // 4)}"


def half_the_room(
    carried: int, *, written: int, spent: int, prompt_tokens: int, window: int
) -> int:
    """Characters filling half a cut reply's room, at ``written`` characters per ``spent`` tokens."""
    per_token = max(1, written) / max(1, spent)
    room = window - max(0, prompt_tokens - int(carried / per_token))
    return int(max(room, window // 4) // 2 * per_token)


def notes_alone(text: str) -> str:
    return text.partition(_LAST_PART)[0]


def with_newest_notes_alone(messages: list[dict]) -> list[dict]:
    """The newest notes without the thought's last part, once the model went on from them: what a
    compaction drops first. The same list where nothing goes."""
    from core.inference.context_window import Shortened, goes_on_from_notes

    for at in range(len(messages) - 2, 0, -1):
        if goes_on_from_notes(messages[at]):
            notes = messages[at - 1]
            text = notes.get("content")
            if isinstance(text, str) and _LAST_PART in text:
                notes = Shortened(notes, content = notes_alone(text))
                return [*messages[: at - 1], notes, *messages[at:]]
            break
    return messages


class ReplyRoom:
    """Room kept for the reply: a quarter of the window; after a cut, the last two replies up to half."""

    def __init__(self, window: Optional[int]):
        self.window = window or 0
        self._sizes: deque = deque(maxlen = 2)
        self._cut = False

    def replied(
        self,
        tokens: int,
        cut: bool = False,
    ) -> None:
        self._cut = self._cut or cut
        self._sizes.append(int(tokens * (2 if cut else 1.25)))

    @property
    def tokens(self) -> int:
        needed = max(self._sizes) if self._cut else 0
        return max(self.window // 4, min(self.window // 2, needed))

    def percent(self, asked: Optional[int]) -> Optional[int]:
        if self.tokens <= self.window // 4:
            return asked
        return min(asked or 100, 100 * (self.window - self.tokens) // self.window)


_NEXT_PART = 'data: {"choices": [{"index": 0, "delta": {"reasoning_content": "\\n\\n"}}]}\n'


def stream_event(line: str) -> dict:
    try:
        return json.loads(line[6:]) if line.startswith("data: {") else {}
    except ValueError:
        return {}


def read_on(chunks, reopen: Callable):
    """One reply across its cuts: ``reopen(thought, said, usage)`` gives the next stream and the
    tokens spent on the way to it, or None."""
    earlier, passes, begins, answering = {}, [], False, False
    while True:
        thought, said, buffer, finish, usage, own, ending = "", "", "", None, {}, {}, []
        for chunk in chunks:
            *complete, buffer = (buffer + chunk).split("\n")
            for line in complete:
                event = stream_event(line)
                usage, own = event.get("usage") or usage, event.get("timings") or own
                for choice in event.get("choices") or ():
                    delta = choice.get("delta") or {}
                    thought += delta.get("reasoning_content") or ""
                    said += delta.get("content") or ""
                    finish = choice.get("finish_reason") or finish
                if finish:
                    ending.append((line, event))
                    continue
                if begins and thought:
                    begins = False
                    yield _NEXT_PART
                yield f"{line}\n"
        spent = usage.get("completion_tokens") or own.get("predicted_n") or 0
        written, more = (thought + said).strip(), None
        if finish == "length" and spent and written:
            more = reopen(thought, said, {**usage, "completion_tokens": spent})
        if more is None:
            for line, event in ending:
                if earlier and event:
                    if last := event.get("usage"):
                        # Only the last part is in the window, whatever the whole reply came to.
                        last["context_tokens"] = (last.get("prompt_tokens") or 0) + spent
                    timings = event.get("timings") or {}
                    if timings and (rate := summed_decode_rate([*passes, timings])):
                        timings["predicted_per_second"] = rate
                        timings["predicted_per_token_ms"] = 1000.0 / rate
                    for counts in (event.get("usage") or {}, timings):
                        for key in earlier.keys() & counts:
                            counts[key] = (counts[key] or 0) + earlier[key]
                    for choice in event.get("choices") or ():
                        if answering and not written and choice.get("finish_reason") == "length":
                            # The model added nothing a reader sees: the answer was complete.
                            choice["finish_reason"] = "stop"
                    line = f"data: {json.dumps(event, ensure_ascii = False)}"
                yield f"{line}\n"
            if buffer:
                yield f"{buffer}\n"
            return
        passes.append(own)
        begins, answering = not said, bool(said)
        chunks, notes = more
        for key, value in {
            "completion_tokens": spent + notes,
            "total_tokens": spent + notes,
            "predicted_n": own.get("predicted_n") or 0,
            "predicted_ms": own.get("predicted_ms") or 0,
        }.items():
            earlier[key] = earlier.get(key, 0) + value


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
