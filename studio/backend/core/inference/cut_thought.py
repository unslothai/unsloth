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


# Of the room a thought had, a quarter goes to what the model writes down of it, up to these many
# tokens, and a quarter to the last part of the thought itself.
NOTES_TOKENS = 600
_NOTES = (
    "The context is almost full, so before I go on I write down where I am. What is established so "
    "far (exact values and formulas), what I tried and ruled out, and what is left to do:\n\n"
)
_LAST_PART = "The last part of my reasoning before these notes:\n"
# Of the request that was cut, what would shape or stop the notes.
_NOT_FOR_NOTES = (
    "grammar",
    "json_schema",
    "logit_bias",
    "response_format",
    "stop",
    "stream_options",
)


def thought_tail(thought: str, limit: int) -> str:
    """The end of a thought, from the start of a word."""
    thought = thought.strip()
    if len(thought) <= limit:
        return thought
    tail = thought[-limit:]
    return tail[re.match(r"\S*\s*", tail).end() :] or tail


def half_the_room(
    carried: int, *, written: int, spent: int, prompt_tokens: int, window: int
) -> int:
    """Characters that fill half the room a cut reply had, for what stays of it. ``written``
    characters took ``spent`` tokens, and ``carried`` more stood in the prompt already."""
    per_token = max(1, written) / max(1, spent)
    room = window - max(0, prompt_tokens - int(carried / per_token))
    return int(max(room, window // 4) // 2 * per_token)


class ReplyRoom:
    """Tokens to keep free for the reply once the window has cut one off in this request.

    The usual share is a quarter of the window. After a cut it follows the size of the last two
    replies, up to half the window, and falls back when they get short again."""

    def __init__(self, window: int):
        self.window = window or 0
        self._sizes: deque = deque(maxlen = 2)
        self._cut = False

    def replied(
        self,
        tokens: int,
        cut: bool = False,
    ) -> None:
        self._cut = self._cut or cut
        self._sizes.append(max(0, tokens) * (2 if cut else 1.25))

    @property
    def tokens(self) -> int:
        usual = self.window // 4
        if not self._cut or not self._sizes:
            return usual
        return max(usual, min(self.window // 2, int(max(self._sizes))))

    def percent(self, asked: Optional[int]) -> Optional[int]:
        """The share of the window a prompt may fill, as the "Auto-compact at" setting has it."""
        if self.window <= 1 or self.tokens <= self.window // 4:
            return asked
        ours = 100 * (self.window - self.tokens) // self.window
        return min(asked, ours) if asked else ours


@dataclasses.dataclass(frozen = True)
class CutThought:
    """A thought the window cut. ``written`` characters of it took ``spent`` tokens, after a prompt
    of ``prompt_tokens``; what stands before them came with the prompt."""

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
        """Tokens the whole thought had."""
        carried = int((len(self.text) - self.written) / self._per_token)
        return max(self.window - max(0, self.prompt_tokens - carried), 1)

    @property
    def notes_tokens(self) -> int:
        return min(NOTES_TOKENS, self._room // 4)

    def _last(self, tokens: int) -> str:
        return thought_tail(self.text, int(max(0, tokens) * self._per_token))

    def ask_for_notes(
        self,
        payload: dict,
        before: list[dict],
        shown: bool = True,
    ) -> dict:
        """The request in which the model writes them, at the end of its own reply. ``shown``: its
        template keeps the thought of a message that also has text; without that it is text here."""
        # The opening above, the end of the thought, and what the estimate of its size may miss.
        spare = 64 + self._room // 32
        asked = {key: value for key, value in payload.items() if key not in _NOT_FOR_NOTES}
        asked.pop("thinking_budget_tokens", None)
        thought = self._last(self._room - self.notes_tokens - spare)
        asked.update(
            messages = [
                *before,
                {"role": "assistant", "content": _NOTES, "reasoning_content": thought}
                if shown
                else {"role": "assistant", "content": f"{thought}\n\n{_NOTES}"},
            ],
            max_tokens = self.notes_tokens,
            continue_final_message = True,
            add_generation_prompt = False,
        )
        if "tools" in asked:
            asked["tool_choice"] = "none"
        return asked

    def carried_on(self, notes: str) -> str:
        """What stands for the thought in the next prompt."""
        if not notes.strip():
            return f"Where I had got to:\n{self._last(self._room // 2)}"
        return f"{notes.strip()}\n\n{_LAST_PART}{self._last(self._room // 4)}"


def notes_alone(text: str) -> str:
    """Without the last part of the thought, which is there only to go on from."""
    return text.partition(f"\n\n{_LAST_PART}")[0]


def with_newest_notes_alone(messages: list[dict]) -> list[dict]:
    """The same list when there is nothing to leave out."""
    from core.inference.context_window import goes_on_from_notes

    for at in range(len(messages) - 1, 0, -1):
        if goes_on_from_notes(messages[at]):
            notes = messages[at - 1]
            text = notes.get("content")
            short = notes_alone(text) if isinstance(text, str) else text
            if short == text:
                break
            return [*messages[: at - 1], {**notes, "content": short}, *messages[at:]]
    return messages


_ENDS = re.compile(r'"finish_reason"\s*:\s*"')
_CUT_FINISH = re.compile(r'("finish_reason"\s*:\s*)"length"')
_THINKS = re.compile(r'"reasoning_content"\s*:\s*"[^"]')
_NEXT_PART = 'data: {"choices": [{"index": 0, "delta": {"reasoning_content": "\\n\\n"}}]}'


def _events(lines):
    for line in lines:
        if line.startswith("data: {"):
            try:
                yield json.loads(line[6:])
            except ValueError:
                continue


def _with_earlier(line: str, tokens: int, timings: dict) -> str:
    """The closing line of the last request, counting what the ones before it wrote."""
    for event in _events([line]):
        usage, own = event.get("usage"), event.get("timings")
        if usage:
            for key in {"completion_tokens", "total_tokens"} & set(usage):
                usage[key] = (usage[key] or 0) + tokens
        if own:
            own.update({key: (own.get(key) or 0) + value for key, value in timings.items()})
        if usage or own:
            return f"data: {json.dumps(event, ensure_ascii = False)}"
    return line


def read_on(
    chunks,
    reopen: Callable,
    *,
    thoughts: bool = True,
):
    """The stream of one reply that goes on where the window cuts it: ``reopen(thought, said,
    usage)`` gives the stream of the request that takes it up and the tokens spent on the way
    there, or None. The caller reads one reply; the lines that end a cut stream are held back, and
    the last ones count all of it."""
    tokens, timings, begins, answering = 0, {}, False, False
    while True:
        lines, ending, buffer = [], [], ""
        for chunk in chunks:
            *complete, buffer = (buffer + chunk).split("\n")
            for line in complete:
                if ending or _ENDS.search(line):
                    ending.append(line)
                    continue
                lines.append(line)
                if begins and _THINKS.search(line):
                    begins = False
                    yield f"{_NEXT_PART}\n"
                yield f"{line}\n"
        if buffer:
            ending.append(buffer)
        thought, said, finish, usage, own = "", "", None, {}, {}
        cut = any('"length"' in line for line in ending)
        for event in _events(lines + ending if cut else ()):
            usage, own = event.get("usage") or usage, event.get("timings") or own
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                thought += delta.get("reasoning_content") or ""
                said += delta.get("content") or ""
                finish = choice.get("finish_reason") or finish
        spent = usage.get("completion_tokens") or own.get("predicted_n") or 0
        if answering and finish == "length" and not (thought + said).strip():
            # Asked to go on, the model added nothing a reader sees: the answer was complete.
            ending = [_CUT_FINISH.sub(r'\1"stop"', line) for line in ending]
        more = None
        if finish == "length" and spent and (said.strip() or (thoughts and thought.strip())):
            more = reopen(thought, said, {**usage, "completion_tokens": spent})
        if more is None:
            for line in ending:
                yield f"{_with_earlier(line, tokens, timings) if tokens else line}\n"
            return
        begins, answering = not said, bool(said)
        chunks, notes = more
        tokens += spent + notes
        for key in ("predicted_n", "predicted_ms"):
            timings[key] = timings.get(key, 0) + (own.get(key) or 0)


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
