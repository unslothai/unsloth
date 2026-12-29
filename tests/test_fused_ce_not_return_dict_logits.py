# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import re
from pathlib import Path

import pytest


_REPO = Path(__file__).resolve().parent.parent


def _fused_ce_not_return_dict_return(source: str) -> str:
    """Anchored on the fused-CE call so the match targets the fused branch."""
    fused = re.search(r"unsloth_fused_ce_loss\s*\(", source)
    if fused is None:
        raise ValueError("unsloth_fused_ce_loss( call not found")
    guard = re.search(r"if\s+not\s+return_dict\s*:", source[fused.end() :])
    if guard is None:
        raise ValueError("`if not return_dict:` guard not found after fused-CE call")
    guard_start = fused.end() + guard.start()
    out = re.search(r"output\s*=\s*\(.*?outputs\s*\[\s*1\s*:\s*\]", source[guard_start:], re.DOTALL)
    if out is None:
        raise ValueError("`output = (...) + outputs[1:]` assignment not found")
    return out.group(0)


@pytest.mark.parametrize("rel", ["unsloth/models/llama.py", "unsloth/models/mistral.py"])
def test_fused_ce_not_return_dict_uses_empty_logits(rel):
    path = _REPO / rel
    source = path.read_text(encoding = "utf-8")
    assert "unsloth_fused_ce_loss(" in source, f"{rel}: fused-CE call vanished"

    ret = _fused_ce_not_return_dict_return(source)
    assert "EMPTY_LOGITS" in ret, (
        f"DRIFT (#2068): {rel} fused-CE `not return_dict` returns {ret!r}; it must "
        f"use EMPTY_LOGITS since `logits` is never assigned on the fused-CE path."
    )
    assert "(logits,)" not in ret, (
        f"DRIFT (#2068): {rel} fused-CE `not return_dict` references the unassigned "
        f"`logits` ({ret!r}) -> UnboundLocalError at runtime."
    )
