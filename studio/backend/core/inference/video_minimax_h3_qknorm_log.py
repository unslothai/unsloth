# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Log line for the MiniMax-H3 Q/K-norm kernel a card runs. Its own file: the stored races are keyed by the source of
``video_minimax_h3_qknorm``, and a log line must not make a card race again."""

from __future__ import annotations

import sys
from typing import Any

_LOGGED: dict = {}


def log_choice(logger: Any) -> None:
    """After a render: one line per card and layout, one more when a re-timed race changed the entry. The times are the
    stored ones, from an earlier run where this process did not race."""
    mod = sys.modules.get(f"{__package__}.video_minimax_h3_qknorm")
    if mod is None or logger is None:
        return
    try:
        for key, found in list(mod._VERDICTS.items()):
            if not found or _LOGGED.get(key) is found:
                continue
            _LOGGED[key] = found
            index, dtype, dim, _rot, rounding = key
            order, ms = found.get("order") or [], found.get("ms") or {}
            logger.info(
                "video.h3_qknorm: cuda:%s %s head_dim=%s rounding=%s runs the %s kernel (%s%s)",
                index,
                str(dtype).replace("torch.", ""),
                dim,
                rounding,
                order[0] if order else "stock",
                " / ".join(f"{k} {v}" for k, v in sorted(ms.items())) + " ms when timed"
                if ms
                else "no times",
                "; to be timed again" if found.get("recheck") else "",
            )
    except Exception:  # noqa: BLE001 - a log line never fails a render
        pass
