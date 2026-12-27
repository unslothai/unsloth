# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Earlier look-ups leave the prompt once: at the next question, if it brings its own or overflows."""

from __future__ import annotations

import logging
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Callable, Iterable, Optional, Sequence

from core.inference.context_window import estimate_message_tokens, left_out, source_of

logger = logging.getLogger(__name__)

PREFIX = "conv_recall_"
# Saved with a reply: {id: tokens} of the look-ups that were out of its prompt.
RECORD = "left_recalls"
_sizes: "OrderedDict[tuple, int]" = OrderedDict()
_SIZES_MAX = 64


def _card_ids(message: Any) -> list[str]:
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


def branch_states(thread_id: Optional[str], messages: Sequence[dict]) -> Optional[list]:
    if not thread_id or not any(map(_card_ids, messages)):
        return None
    from core.inference.llama_cpp import _compaction_branch_states
    from storage import studio_db

    try:
        return _compaction_branch_states(
            list(studio_db.list_chat_messages(thread_id) or []), messages
        )
    except Exception:
        logger.warning("Reading which look-ups left the prompt failed", exc_info = True)
        return None


def recorded(states: Optional[list]) -> tuple[dict[str, int], Optional[int]]:
    last = (states[0].truncation or {}) if states else {}
    record, turns = last.get(RECORD), last.get("kept_turns")
    if not isinstance(record, dict):
        record = {}
    left = {str(i): n if type(n) is int and n > 0 else 0 for i, n in record.items()}
    return left, turns if type(turns) is int else None


class EarlierRecalls:
    def __init__(
        self,
        thread_id: Optional[str],
        messages: Sequence[dict],
        model: Optional[str] = None,
        sent_at: Optional[int] = None,
    ):
        """``sent_at``: the request of a run whose prompt goes on as sent, with its look-ups."""
        self.model = model
        self.states = branch_states(thread_id, messages)
        self.left, self.turns = recorded(self.states)
        self.held: list[tuple[Optional[dict], dict]] = []
        self.tokens: dict[str, int] = {}
        users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        last, newest = (users[-2], users[-1]) if len(users) > 1 else (0, 0)
        stays = last == sent_at
        if sent_at is not None and not stays:
            # What stands after a look-up is read again when it leaves: not for less than that.
            size = {True: 0, False: 0}
            for message in messages[last + 1 : newest]:
                size[bool(_card_ids(message))] += estimate_message_tokens(message)
            stays = size[False] > size[True]
        self.messages: list[dict] = []
        before = None
        for index, message in enumerate(messages):
            ids = _card_ids(message)
            if ids and self.left.keys() >= set(ids):
                continue
            if ids and last < index < newest and not stays:
                self.held.append((before, message))
            else:
                self.messages.append(message)
            before = message

    @contextmanager
    def left_out(self, messages: Sequence[dict], count: Callable[[list[dict]], int]):
        """The place of the look-ups that left stays empty in the fit; a later look-up fills part of it."""

        def size(cards: list[dict]) -> int:
            key = (self.model, *((*_card_ids(m), len(str(m.get("content")))) for m in cards))
            tokens = _sizes.get(key)
            if tokens is None:
                ask = [{"role": "user", "content": "."}]
                try:
                    tokens = max(0, count([*ask, *cards]) - count(ask))
                except Exception:
                    return sum(map(estimate_message_tokens, cards))
                if tokens:
                    _sizes[key] = tokens
                    while len(_sizes) > _SIZES_MAX:
                        _sizes.popitem(last = False)
            return tokens

        cards = [m for _, m in self.held if not _later(_card_ids(m))]
        if cards and not self.tokens:
            self.tokens[_card_ids(cards[-1])[0]] = size(cards)
        empty = sum(self.left.values()) + sum(self.tokens.values())
        later = [m for m in messages if _later(_card_ids(m))] if empty else []
        if later:
            empty = max(0, empty - size(later))
        token = left_out.set((empty, self.turns))
        try:
            yield
        finally:
            left_out.reset(token)

    @property
    def matched(self) -> bool:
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
        self.left, self.turns = dict.fromkeys(self.left, 0), None
        self.tokens = {}
        newest = max((i for i, m in enumerate(self.messages) if m.get("role") == "user"), default = 0)
        earlier = {i for m in self.messages[:newest] for i in _card_ids(m)}
        gone = earlier.intersection(i for m in messages for i in _card_ids(m))
        if not gone:
            return messages
        self.left |= dict.fromkeys(gone, 0)
        for branch in branches:
            branch[:] = [m for m in branch if gone.isdisjoint(_card_ids(m))]
        return [m for m in messages if gone.isdisjoint(_card_ids(m))]


def without_left_recalls(messages: list[dict], states: Optional[list]) -> list[dict]:
    left, _ = recorded(states)
    return [m for m in messages if not _card_ids(m) or not left.keys() >= set(_card_ids(m))]


def room_line(budget: int, headroom_ratio: Optional[float]) -> int:
    from core.inference.llama_cpp import _effective_headroom_ratio
    return budget - int(budget * _effective_headroom_ratio(headroom_ratio))


def without_later_recalls(messages: Sequence[Any]) -> list[Any]:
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
