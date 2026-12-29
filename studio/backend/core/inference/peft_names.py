# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Adapter names that PEFT and torch accept."""

from __future__ import annotations

from typing import Iterable


def adapter_name(raw: str) -> str:
    """PEFT keeps adapters in torch's ModuleDict, which refuses its own attributes as keys: ``half``, ``to``, ``train``."""
    from torch import nn

    if any(hasattr(held, raw) for held in (nn.ModuleDict(), nn.ParameterDict())):
        return f"{raw}_lora"
    return raw


def adapter_names(aliases: Iterable[str]) -> list[str]:
    """One distinct name per LoRA, in order."""
    out: list[str] = []
    for alias in aliases:
        name = base = adapter_name(alias)
        n = 1
        while name in out:
            n += 1
            name = f"{base}_{n}"
        out.append(name)
    return out
