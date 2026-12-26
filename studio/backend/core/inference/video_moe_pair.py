# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Wan2.2-A14B experts: high noise is transformer, low noise is transformer_2."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

_EXPERT_RE = re.compile(r"(high|low)([_\- ]?noise)", re.IGNORECASE)


def _swap_case(word: str, like: str) -> str:
    if like.isupper():
        return word.upper()
    if like[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def moe_expert_of(filename: Optional[str]) -> Optional[str]:
    if not filename:
        return None
    kinds = {m.group(1).lower() for m in _EXPERT_RE.finditer(str(filename))}
    return kinds.pop() if len(kinds) == 1 else None


def moe_partner_filename(filename: Optional[str]) -> Optional[str]:
    expert = moe_expert_of(filename)
    if expert is None:
        return None
    other = "low" if expert == "high" else "high"
    return _EXPERT_RE.sub(lambda m: _swap_case(other, m.group(1)) + m.group(2), str(filename))


def moe_expert_pair(filename: Optional[str]) -> Optional[tuple[str, str]]:
    partner = moe_partner_filename(filename)
    if partner is None:
        return None
    return (
        (str(filename), partner) if moe_expert_of(filename) == "high" else (partner, str(filename))
    )


def moe_pick_pairs(fam: Any, *names: Optional[str]) -> bool:
    if not getattr(fam, "is_moe", False):
        return True
    return any(moe_partner_filename(Path(str(n)).name if n else None) for n in names if n)
