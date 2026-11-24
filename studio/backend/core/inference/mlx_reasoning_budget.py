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
):
    """A logits processor, or None when no budget applies. ``markers`` are the template's native
    reasoning channel; without one the model reasons in ``<think>`` tags. ``close`` is what the
    template writes after a finished thought (``cut_thought.close_marker_from_template``)."""
    if budget is None or budget < 0:
        return None
    if markers and markers[0] == _ATEM_REASONING_RECIPIENT:
        # Recipient-addressed blocks end by framing, not a closing tag there is to force.
        return None
    opener, closer = tuple(markers[:2]) if markers and len(markers) >= 2 else THINK_MARKERS
    open_ids, close_ids = _encode(tokenizer, opener), _encode(tokenizer, closer)
    if not open_ids or not close_ids:
        return None
    # The whole marker, not the bare closer: cut off mid-thought, a small model left to write the
    # separator itself often ends the turn instead of answering.
    forced = _encode(tokenizer, message) + (
        _encode(tokenizer, close) if closer in close else close_ids
    )
    width = max(len(open_ids), len(close_ids))
    # (recent tokens, inside, spent, forced so far or None, done)
    initial = ((), prompt_opens_reasoning_channel(prompt, (opener, closer)), 0, None, False)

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

    # The grammar processor's contract: once ``settle`` is called, only it commits a look-ahead.
    held = {"seen": None, "committed": None, "state": initial}

    def _processor(tokens, logits):
        if held["committed"] is None:
            if held["seen"] is not None:
                held["state"] = _advance(held["state"], tokens[held["seen"] :].tolist())
            held["seen"] = int(tokens.shape[0])
            state = held["state"]
        else:
            state = _advance(held["state"], tokens[held["committed"] :].tolist())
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
        start = held["seen"] if held["committed"] is None else held["committed"]
        held["state"] = _advance(held["state"], tokens[start:].tolist())
        held["committed"] = int(tokens.shape[0])

    _processor.settle = settle
    return _processor
