# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""--reasoning-budget for MLX: after budget tokens, force the budget message and end reasoning."""

from __future__ import annotations

from typing import Optional

from core.inference.chat_template_helpers import (
    _ATEM_REASONING_RECIPIENT,
    prompt_opens_reasoning_channel,
)

THINK_MARKERS = ("<think>", "</think>")


def _encode(tokenizer, text: str) -> list[int]:
    if not text:
        return []
    try:
        return list(tokenizer.encode(text, add_special_tokens = False))
    except TypeError:
        return list(tokenizer.encode(text))


def _ends_with(history: list[int], ids: list[int]) -> bool:
    return bool(ids) and history[-len(ids) :] == ids


def make_reasoning_budget_processor(
    tokenizer,
    budget: int,
    message: str,
    markers: Optional[tuple[str, ...]],
    prompt: Optional[str],
    close: str = "",
    resumed: bool = False,
):
    """A logits processor, or None when no budget applies. ``markers`` are the template's native
    reasoning channel, else ``<think>`` tags. ``close`` is what the template writes after a thought.
    ``resumed``: the prompt ends in a partial thought, charged against the budget as llama-server does."""
    if budget is None or budget < 0:
        return None
    if markers and markers[0] == _ATEM_REASONING_RECIPIENT:
        # Recipient-addressed blocks end by framing, not a closing tag there is to force.
        return None
    opener, closer = tuple(markers[:2]) if markers and len(markers) >= 2 else THINK_MARKERS
    open_ids, close_ids = _encode(tokenizer, opener), _encode(tokenizer, closer)
    if not open_ids or not close_ids:
        return None
    # The whole marker, not the bare closer: a small model left to write the separator often ends the turn.
    forced = _encode(tokenizer, message) + (
        _encode(tokenizer, close) if closer in close else close_ids
    )
    width = max(len(open_ids), len(close_ids))
    initial = ((), prompt_opens_reasoning_channel(prompt, (opener, closer)), 0, None, False)
    opened_at = prompt.rfind(opener) if resumed and prompt else -1
    if opened_at >= 0:
        # With the opener: one that strips whitespace absorbs the partial's leading newline.
        spent = len(_encode(tokenizer, prompt[opened_at:])) - len(open_ids)
        initial = ((), True, spent, None, False)

    def _due(state):
        tail, inside, spent, forcing, done = state
        if forcing is None and inside and spent >= budget:
            return tail, inside, spent, 0, done
        return state

    def _advance(state, token_ids):
        for token_id in token_ids:
            tail, inside, spent, forcing, done = _due(state)
            tail = (*tail, int(token_id))[-width:]
            if forcing is not None:
                # Another token where one is forced: a grammar forbade it, or a draft verify rejects.
                forcing = forcing + 1 if int(token_id) == forced[forcing] else len(forced)
                if forcing >= len(forced):
                    forcing, inside, done = None, False, True
            elif inside:
                if _ends_with(list(tail), close_ids):
                    inside, done = False, True
                else:
                    spent += 1
            elif not done and _ends_with(list(tail), open_ids):
                inside, spent = True, 0
            state = tail, inside, spent, forcing, done
        return state

    def _may_act(state, unread):
        _tail, _inside, spent, forcing, done = state
        if forcing is not None:
            return True
        # ``spent`` grows by at most one a token, so short of the budget no token needs reading.
        return not done and spent + unread >= budget

    # Once ``settle`` is called, only it commits a look-ahead; reads are host syncs, deferred to _may_act.
    held = {"read": None, "committed": None, "settled": False, "state": initial}

    def _processor(tokens, logits):
        n = int(tokens.shape[0])
        if not held["settled"]:
            if held["read"] is None:
                held["read"] = n
            held["committed"] = n
        read, state = held["read"], held["state"]
        if not _may_act(state, n - read):
            return logits
        ids = tokens[read:].tolist()
        upto = max(0, min(held["committed"], n) - read)
        held["state"] = state = _advance(state, ids[:upto])
        held["read"] = read + upto
        state = _advance(state, ids[upto:])
        forcing = _due(state)[3]
        if forcing is None:
            return logits
        import mlx.core as mx

        wanted = forced[forcing]
        if logits[..., wanted].max().item() == -float("inf"):
            # An earlier processor, a grammar at its own reasoning cap, forbids it and ends the block.
            return logits
        keep = mx.arange(logits.shape[-1]) == wanted
        return mx.where(keep, logits, mx.array(-float("inf"), dtype = logits.dtype))

    def settle(tokens):
        if held["read"] is None:
            held["read"] = 0
        held["committed"], held["settled"] = int(tokens.shape[0]), True

    _processor.settle = settle
    return _processor
