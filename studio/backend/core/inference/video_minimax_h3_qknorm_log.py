# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""H3 Q/K-norm log line, in its own file so that editing it does not make cards re-run the stored kernel race."""

from __future__ import annotations

import sys
from typing import Any

_LOGGED: dict = {}


def log_choice(logger: Any) -> None:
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
