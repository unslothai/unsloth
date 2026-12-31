# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import json
import math
from contextlib import aclosing
from typing import Any, AsyncIterator, Optional

# Integers, so a tool loop can add them up like tokens.
FIELD = "cost_nano_usd"
_NANO = 1_000_000_000
_XAI_TICKS_PER_NANO = 10


def _nano(usd: Any) -> Optional[int]:
    if isinstance(usd, bool):
        return None
    try:
        value = float(usd)
    except (TypeError, ValueError):
        return None
    return round(value * _NANO) if math.isfinite(value) and value >= 0 else None


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _openrouter(chunk: dict[str, Any]) -> Optional[int]:
    usage = _dict(chunk.get("usage"))
    charged = _nano(usage.get("cost"))
    if charged is None or usage.get("is_byok") is not True:
        return charged
    # With your own key, `cost` is only OpenRouter's fee.
    upstream = _nano(_dict(usage.get("cost_details")).get("upstream_inference_cost"))
    return None if upstream is None else charged + upstream


def _vercel(chunk: dict[str, Any]) -> Optional[int]:
    choices = chunk.get("choices")
    for choice in choices if isinstance(choices, list) else ():
        for part in ("delta", "message"):
            metadata = _dict(_dict(_dict(choice).get(part)).get("provider_metadata"))
            gateway = _dict(metadata.get("gateway"))
            for field in ("gatewayCost", "cost"):
                if (charged := _nano(gateway.get(field))) is not None:
                    return charged
    return _nano(_dict(chunk.get("usage")).get("cost"))


def _xai(chunk: dict[str, Any]) -> Optional[int]:
    ticks = _dict(chunk.get("usage")).get("cost_in_usd_ticks")
    return round(ticks / _XAI_TICKS_PER_NANO) if type(ticks) is int and ticks >= 0 else None


_READERS = {"openrouter": _openrouter, "vercel": _vercel, "xai": _xai}


async def with_reported_cost(kind: str, lines: AsyncIterator[str]) -> AsyncIterator[str]:
    read, charged = _READERS[kind], None
    async with aclosing(lines):
        async for line in lines:
            # A non-streaming reply is one bare JSON line.
            prefix = "data: " if line.startswith("data:") else ""
            if (prefix or line.startswith("{")) and (
                '"usage"' in line or '"provider_metadata"' in line
            ):
                try:
                    chunk = json.loads(line.removeprefix("data:"))
                except ValueError:
                    chunk = None
                if isinstance(chunk, dict):
                    # Vercel names the charge on the finish chunk, before the usage one.
                    found = read(chunk)
                    charged = charged if found is None else found
                    if charged is not None and isinstance(chunk.get("usage"), dict):
                        chunk["usage"][FIELD] = charged
                        line = prefix + json.dumps(chunk)
            yield line


def notes_reported_cost(method):
    @functools.wraps(method)
    def stream(self, *args, **kwargs):
        lines = method(self, *args, **kwargs)
        kind = self.provider_type
        return with_reported_cost(kind, lines) if kind in _READERS else lines

    return stream


def reported_cost(usage: Any) -> Optional[int]:
    value = _dict(usage).get(FIELD)
    return value if type(value) is int and 0 <= value < 1 << 62 else None
