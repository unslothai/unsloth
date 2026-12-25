# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The decode rate of a reply made of several passes, in llama-server's terms."""

from typing import Iterable


def summed_decode_rate(passes: Iterable[dict]) -> float:
    """Tokens per second over ``passes`` (llama-server ``timings``), 0.0 when none can be rated.

    Each pass's first token comes from its prompt, before its ``predicted_ms`` starts, so the pass counts the
    tokens after it. Summed tokens over summed time would count every pass's first token."""
    steps = seconds = 0.0
    for timings in passes:
        ms = timings.get("predicted_ms") or 0
        decoded = (timings.get("predicted_per_second") or 0) * ms / 1000.0
        # No rate sent: the token count, less the first.
        decoded = decoded or (timings.get("predicted_n") or 0) - 1
        if ms > 0 and decoded > 0:
            steps += decoded
            seconds += ms / 1000.0
    return steps / seconds if seconds else 0.0
