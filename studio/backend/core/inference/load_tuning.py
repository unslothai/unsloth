# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Micro-batch settings timed on one card with one spilled MoE model.

A setup says where a setting was timed. ``load_model`` uses each setting by name at one place, and
checks there what depends on the load, such as the context, the chats or the drafter.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

PCIE_3_X16_GBPS = 15.76
PCIE_4_X8_GBPS = 15.7
_LINK_SLACK_GBPS = 1e-6


@dataclass(frozen = True)
class SetupFacts:
    """One card and model. Probes are callables, so a setup that fails earlier runs none."""

    architecture: Optional[str]
    file_name: str
    # (index, free MiB) of every card the model may use.
    cards: Sequence[tuple[int, int]]
    picked_cards: Optional[Sequence[int]]
    tensor_parallel: bool
    switched_off: Callable[[str], bool]
    backend: Callable[[], Optional[str]]
    linux_x86: Callable[[], bool]
    link_gbps: Callable[[], Optional[float]]
    card_named: Callable[[re.Pattern], bool]


@dataclass(frozen = True)
class TimedSetup:
    """The single card and model that a setting was timed on. Unset fields accept every load."""

    architecture: str
    quant: str
    # Environment variable that turns the setting off.
    switch: str
    backend: str = ""
    linux_x86: bool = False
    card: Optional[re.Pattern] = None
    # Free MiB, low exclusive and high inclusive.
    free_mib: Optional[tuple[int, int]] = None
    min_link_gbps: float = 0.0
    max_link_gbps: float = 0.0

    def matches(self, facts: SetupFacts) -> bool:
        """An unreadable card or link does not match."""
        if (
            facts.architecture != self.architecture
            or self.quant not in facts.file_name
            or facts.tensor_parallel
            or len(facts.cards) != 1
        ):
            return False
        index, free_mib = facts.cards[0]
        if tuple(facts.picked_cards or ()) not in ((), (index,)):
            return False
        if self.free_mib and not self.free_mib[0] < (free_mib or 0) <= self.free_mib[1]:
            return False
        if facts.switched_off(self.switch) or (self.linux_x86 and not facts.linux_x86()):
            return False
        if self.backend and facts.backend() != self.backend:
            return False
        if self.card and not facts.card_named(self.card):
            return False
        if not (self.min_link_gbps or self.max_link_gbps):
            return True
        link = facts.link_gbps()
        return (
            link is not None
            and link >= self.min_link_gbps
            and (not self.max_link_gbps or link <= self.max_link_gbps + _LINK_SLACK_GBPS)
        )


# A 10 GB PCIe 3 x16 card prefills slower at 1536 than at 1024.
QWEN4_10GB = TimedSetup(
    architecture = "qwen4exp",
    quant = "ud-q4_k_xl",
    switch = "UNSLOTH_QWEN4_10GB_UBATCH",
    free_mib = (0, 11263),
    max_link_gbps = PCIE_3_X16_GBPS,
)
QWEN4_10GB_SKIP_UBATCH = 1536

# Desktop-driving 4090: the longer context takes 2048 to 0.885 of the experts, just under 0.9.
# Timed at 23,200 and 23,500 MiB free vs 1536: 8K prompts 1.22x and 1.20x, writing the same (2026-12-27).
QWEN4_4090 = TimedSetup(
    architecture = "qwen4exp",
    quant = "ud-q4_k_xl",
    switch = "UNSLOTH_QWEN4_4090_UBATCH",
    backend = "cuda",
    linux_x86 = True,
    # Not by compute capability: an RTX 4500 Ada shares it and was not timed.
    card = re.compile(r"\brtx 4090$"),
    free_mib = (22 * 1024, 23552),
    min_link_gbps = PCIE_4_X8_GBPS,
)
QWEN4_4090_MIN_KEPT = 0.88

# At 233,728 tokens 8-bit K/V takes 2048 to 0.870 of the experts.
QWEN4_PICKED_Q8 = TimedSetup(
    architecture = "qwen4exp",
    quant = "ud-q4_k_xl",
    switch = "UNSLOTH_QWEN4_4090_UBATCH",
    backend = "cuda",
    linux_x86 = True,
    card = re.compile(r"\brtx (?:3090|4090)$"),
    free_mib = (23552, 24200),
    min_link_gbps = PCIE_4_X8_GBPS,
)
QWEN4_PICKED_Q8_MIN_KEPT = 0.86

# Against Gemma 4 26B spills on 10-12 GB at long context: 896-token target passes, one-row assistant.
GEMMA_PAIR = TimedSetup(
    architecture = "gemma4",
    quant = "ud-q4_k_xl",
    switch = "UNSLOTH_GEMMA_PREFILL_PAIR",
    backend = "cuda",
)
GEMMA_PAIR_UBATCH = 896
# A 2048 batch would force a third 256-token pass through the host experts.
GEMMA_PAIR_BATCH = 2 * GEMMA_PAIR_UBATCH

# One chat with lent chat memory. Studio plans a 2048 micro-batch here, but its expert cache looks too small without
# the lent part. The experts of a prompt go over the link once per 4096 tokens instead of 512. Timed on an RTX 4060:
# 8K to 60K prompts 1.8x to 2.2x, writing the same (2027-01-01, llama.cpp b13749). Other 8 GB cards get the same plan.
INKLING_8GB = TimedSetup(
    architecture = "inkling2_loop",
    quant = "ud-q3_k_xl",
    switch = "UNSLOTH_INKLING_8GB_UBATCH",
    backend = "cuda",
    linux_x86 = True,
    card = re.compile(r"\brtx (30(60 ti|70|70 ti)|[45]060( ti)?)$"),
    free_mib = (7424, 8192),
    min_link_gbps = PCIE_4_X8_GBPS,
)
