# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""When the passages Studio looked up for an earlier question leave the prompt.

Once: at the next question, if that brings its own or the room gets short. Later only a compaction
drops them. So nothing before the last question changes, and no request reads more than it again."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Callable, Iterable, Optional, Sequence

from core.inference.context_window import estimate_message_tokens, left_out_tokens, source_of

logger = logging.getLogger(__name__)

PREFIX = "conv_recall_"
# The saved record of a reply: the look-ups that were out of its prompt, with the tokens they had.
RECORD = "left_recalls"


def _card_ids(message: Any) -> list[str]:
    """The ids of a message that holds nothing but an automatic look-up or its result."""
    if not isinstance(message, dict):
        return []
    if message.get("role") == "tool":
        ids = [message.get("tool_call_id")]
    elif message.get("role") == "assistant" and not message.get("content"):
        ids = [(call or {}).get("id") for call in message.get("tool_calls") or []]
    else:
        return []
    ids = [str(i or "") for i in ids]
    return ids if ids and all(i.startswith(PREFIX) for i in ids) else []


def _later(ids: Sequence[str]) -> bool:
    from core.rag.conversation_archive import LATER_RECALL_PREFIX
    return bool(ids) and all(i.startswith(LATER_RECALL_PREFIX) for i in ids)


def recorded(thread_id: Optional[str], messages: Sequence[dict]) -> dict[str, int]:
    """The look-ups that already left this branch."""
    if not thread_id or not any(map(_card_ids, messages)):
        return {}
    from core.inference.llama_cpp import _compaction_branch_states
    from storage import studio_db

    try:
        states = _compaction_branch_states(
            list(studio_db.list_chat_messages(thread_id) or []), messages
        )
    except Exception:
        logger.warning("Reading which look-ups left the prompt failed", exc_info = True)
        return {}
    record = ((states[0].truncation or {}) if states else {}).get(RECORD)
    if not isinstance(record, dict):
        return {}
    return {str(i): n if type(n) is int and n > 0 else 0 for i, n in record.items()}


class EarlierRecalls:
    """The look-ups of the last question, held back until the new one is fitted."""

    def __init__(self, thread_id: Optional[str], messages: Sequence[dict]):
        self.left = recorded(thread_id, messages)
        self.held: list[tuple[Optional[dict], dict]] = []
        self.tokens: dict[str, int] = {}
        users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        last, newest = (users[-2], users[-1]) if len(users) > 1 else (0, 0)
        self.messages: list[dict] = []
        before = None
        for index, message in enumerate(messages):
            ids = _card_ids(message)
            if ids and self.left.keys() >= set(ids):
                continue
            if ids and last < index < newest:
                self.held.append((before, message))
            else:
                self.messages.append(message)
            before = message

    @contextmanager
    def left_out(self, count: Callable[[list[dict]], int]):
        """The fit in here leaves the place of a compaction's own look-up empty when that is out or held
        back. One for a later question came after the fit, so its place was never offered."""
        cards = [m for _, m in self.held if not _later(_card_ids(m))]
        if cards and not self.tokens:
            ask = [{"role": "user", "content": "."}]
            try:
                size = count([*ask, *cards]) - count(ask)
            except Exception:
                size = sum(map(estimate_message_tokens, cards))
            self.tokens[_card_ids(cards[-1])[0]] = max(0, size)
        token = left_out_tokens.set(sum(self.left.values()) + sum(self.tokens.values()))
        try:
            yield
        finally:
            left_out_tokens.reset(token)

    @property
    def matched(self) -> bool:
        """Held back is a look-up that a question matched, not one a compaction forced."""
        return any(_later(_card_ids(message)) for _, message in self.held)

    def _with_held(self, messages: Sequence[dict]) -> Optional[list[dict]]:
        out = list(messages)
        for before, message in self.held:
            at = next((i for i, m in enumerate(out) if source_of(m) is before), None)
            if at is None:
                return None
            out.insert(at + 1, message)
        return out

    def settle(
        self,
        messages: list[dict],
        branches: Iterable[list[dict]],
        fits: Callable[[list[dict]], bool],
        own: bool,
    ) -> list[dict]:
        """``messages`` with the held look-ups, or with them gone for good."""
        import os

        if os.environ.get("J_FORM") == "beside" and self.matched:
            beside = [*messages, *(message for _, message in self.held)]
            for _, message in self.held:
                self.left.update((i, 0) for i in _card_ids(message))
            self.held, self.tokens = [], {}
            return beside if not own and fits(beside) else messages
        whole = None if own or not self.held else self._with_held(messages)
        if whole is not None and fits(whole):
            for branch in (*branches, self.messages):
                branch[:] = self._with_held(branch) or branch
        else:
            for _, message in self.held:
                self.left.update((i, self.tokens.get(i, 0)) for i in _card_ids(message))
            whole = messages
        self.held, self.tokens = [], {}
        return whole

    def drop(self, messages: list[dict], branches: Iterable[list[dict]]) -> list[dict]:
        """A compaction wrote the prompt anew: what is kept of earlier questions has no look-ups, and
        their place is not kept empty."""
        self.left = dict.fromkeys(self.left, 0)
        newest = max((i for i, m in enumerate(self.messages) if m.get("role") == "user"), default = 0)
        earlier = {i for m in self.messages[:newest] for i in _card_ids(m)}
        gone = earlier.intersection(i for m in messages for i in _card_ids(m))
        if not gone:
            return messages
        self.left |= dict.fromkeys(gone, 0)
        for branch in branches:
            branch[:] = [m for m in branch if gone.isdisjoint(_card_ids(m))]
        return [m for m in messages if gone.isdisjoint(_card_ids(m))]


def without_left_recalls(thread_id: Optional[str], messages: list[dict]) -> list[dict]:
    """``messages`` as the next prompt starts from them, for a count."""
    left = recorded(thread_id, messages)
    return [m for m in messages if not _card_ids(m) or not left.keys() >= set(_card_ids(m))]


def room_line(budget: int, headroom_ratio: Optional[float]) -> int:
    """The prompt a compaction would leave at most."""
    from core.inference.llama_cpp import _effective_headroom_ratio
    return budget - int(budget * _effective_headroom_ratio(headroom_ratio))


def without_later_recalls(messages: Sequence[Any]) -> list[Any]:
    """For a prompt without Studio's tools: the look-ups made for later questions are not in it."""
    from core.rag.conversation_archive import LATER_RECALL_PREFIX

    newest = max(
        (i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"),
        default = -1,
    )
    return [
        message
        for index, message in enumerate(messages)
        if index > newest or not any(i.startswith(LATER_RECALL_PREFIX) for i in _card_ids(message))
    ]
