# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Measured micro-batch settings for spilled MoE models: one row per card and model."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

PCIE_3_X16_GBPS = 15.76
PCIE_4_X8_GBPS = 15.7
_LINK_SLACK_GBPS = 1e-6
QWEN4_SPILL_CTX_CAP = 65536

QWEN4_10GB_SWITCH = "UNSLOTH_QWEN4_10GB_UBATCH"
QWEN4_4090_SWITCH = "UNSLOTH_QWEN4_4090_UBATCH"
GEMMA_PAIR_SWITCH = "UNSLOTH_GEMMA_PREFILL_PAIR"


@dataclass(frozen = True)
class SpillFacts:
    """What a row may ask about one load. Probes are callables, so a row that fails earlier runs none.

    No defaults: a lookup that left a fact out would silently never match the rows that ask for it.
    """

    architecture: Optional[str]
    file_name: str
    # (index, free MiB) of every card the model may use.
    cards: Sequence[tuple[int, int]]
    picked_cards: Optional[Sequence[int]]
    tensor_parallel: bool
    ctx: int
    slots: int
    kv_type: Optional[str]
    # 8-bit K/V picked by hand on a card and model that were timed with it.
    picked_q8: bool
    block_drafter: bool
    experts: tuple[Optional[int], Optional[int]]
    resident_share: Optional[float]
    switched_off: Callable[[str], bool]
    # One chat with Gemma's MTP assistant and the expert cache, all as Studio sets them.
    shared_assistant: Callable[[], bool]
    backend: Callable[[], Optional[str]]
    linux_x86: Callable[[], bool]
    link_gbps: Callable[[], Optional[float]]
    card_named: Callable[[re.Pattern], bool]


@dataclass(frozen = True)
class SpillTuning:
    """Unset match fields accept every load. The last group is what a matching row changes."""

    name: str
    architecture: str
    switch: str = ""
    quant: str = ""
    backend: str = ""
    linux_x86: bool = False
    # Neither tensor-split nor placed on a second card.
    whole_card: bool = True
    card: Optional[re.Pattern] = None
    # Free MiB, low exclusive and high inclusive.
    free_mib: Optional[tuple[int, int]] = None
    min_link_gbps: float = 0.0
    max_link_gbps: float = 0.0
    above_ctx: int = -1
    kv_type: str = ""
    max_slots: int = 0
    picked_q8: bool = False
    block_drafter: bool = False
    shared_assistant: bool = False
    experts: Optional[tuple[int, int]] = None
    # Low inclusive, high exclusive.
    resident_share: Optional[tuple[float, float]] = None

    # Share of the resident experts that the full 2048 step must keep.
    min_kept: Optional[float] = None
    skip_ubatches: tuple[int, ...] = ()
    # Take only micro-batches that divide this.
    divides: int = 0
    # Tried beside the smaller steps while the expert cache is planned.
    add_ubatches: tuple[int, ...] = ()
    # The batch of an added step, in micro-batches. 0 keeps the batch of the raise.
    batch_ubatches: int = 0

    def matches(
        self,
        facts: SpillFacts,
        settled: bool = False,
    ) -> bool:
        """``settled``: the card already matched in this load, and a failed probe now must not undo it."""
        return self._load_matches(facts) and (
            settled or (self._card_matches(facts) and self._probes_match(facts))
        )

    def _load_matches(self, facts: SpillFacts) -> bool:
        share = facts.resident_share
        return all(
            (
                facts.architecture == self.architecture,
                self.quant in facts.file_name,
                facts.ctx > self.above_ctx,
                not self.kv_type or facts.kv_type == self.kv_type,
                not self.max_slots or facts.slots <= self.max_slots,
                not self.picked_q8 or facts.picked_q8,
                not self.block_drafter or facts.block_drafter,
                not self.experts or facts.experts == self.experts,
                not self.resident_share
                or (share is not None and self.resident_share[0] <= share < self.resident_share[1]),
            )
        )

    def _card_matches(self, facts: SpillFacts) -> bool:
        if len(facts.cards) != 1:
            return False
        index, free_mib = facts.cards[0]
        picked = tuple(facts.picked_cards or ())
        if self.whole_card and (facts.tensor_parallel or picked not in ((), (index,))):
            return False
        return not self.free_mib or self.free_mib[0] < (free_mib or 0) <= self.free_mib[1]

    def _probes_match(self, facts: SpillFacts) -> bool:
        if self.switch and facts.switched_off(self.switch):
            return False
        if self.shared_assistant and not facts.shared_assistant():
            return False
        if self.linux_x86 and not facts.linux_x86():
            return False
        if self.backend and facts.backend() != self.backend:
            return False
        if self.card and not facts.card_named(self.card):
            return False
        if self.min_link_gbps and (facts.link_gbps() or 0) < self.min_link_gbps:
            return False
        if self.max_link_gbps:
            link = facts.link_gbps()
            return link is not None and link <= self.max_link_gbps + _LINK_SLACK_GBPS
        return True


# UD-Q4_K_XL on a 10 GB PCIe 3 x16 card prefills slower at 1536 than at 1024.
QWEN4_10GB = SpillTuning(
    name = "Qwen4 spill on a 10 GB PCIe 3 card",
    architecture = "qwen4exp",
    switch = QWEN4_10GB_SWITCH,
    quant = "ud-q4_k_xl",
    free_mib = (0, 11263),
    max_link_gbps = PCIE_3_X16_GBPS,
    skip_ubatches = (1536,),
)

# Desktop-driving 4090: the longer context takes 2048 to 0.885 of the experts, just under 0.9.
# Timed at 23,200 and 23,500 MiB free vs 1536: 8K prompts 1.22x and 1.20x, writing the same (2026-12-27).
QWEN4_4090 = SpillTuning(
    name = "Qwen4 on an RTX 4090 with a desktop",
    architecture = "qwen4exp",
    switch = QWEN4_4090_SWITCH,
    quant = "ud-q4_k_xl",
    backend = "cuda",
    linux_x86 = True,
    # Not by compute capability: an RTX 4500 Ada shares it and was not timed.
    card = re.compile(r"\brtx 4090$"),
    free_mib = (22 * 1024, 23552),
    min_link_gbps = PCIE_4_X8_GBPS,
    block_drafter = True,
    min_kept = 0.88,
)

# At 233,728 tokens 8-bit K/V takes 2048 to 0.870 of the experts. Only timed with up to two chats.
QWEN4_PICKED_Q8 = SpillTuning(
    name = "Qwen4 with 8-bit K/V picked on an RTX 3090 or 4090",
    architecture = "qwen4exp",
    switch = QWEN4_4090_SWITCH,
    quant = "ud-q4_k_xl",
    backend = "cuda",
    linux_x86 = True,
    card = re.compile(r"\brtx (?:3090|4090)$"),
    free_mib = (23552, 24200),
    min_link_gbps = PCIE_4_X8_GBPS,
    max_slots = 2,
    picked_q8 = True,
    block_drafter = True,
    min_kept = 0.86,
)

# 1536 does not divide llama.cpp's batch of 2048, so ROCm reads prompts ungrouped.
QWEN4_ROCM_LONG_CTX = SpillTuning(
    name = "Qwen4 on ROCm past the spilled context cap",
    architecture = "qwen4exp",
    backend = "rocm",
    whole_card = False,
    above_ctx = QWEN4_SPILL_CTX_CAP,
    divides = 2048,
)

GEMMA_PAIR = SpillTuning(
    name = "Gemma 4 26B prefill pair",
    architecture = "gemma4",
    switch = GEMMA_PAIR_SWITCH,
    quant = "ud-q4_k_xl",
    backend = "cuda",
    above_ctx = 169_999,
    kv_type = "q8_0",
    max_slots = 1,
    shared_assistant = True,
    experts = (128, 8),
    resident_share = (0.25, 0.50),
    add_ubatches = (896,),
    # A 2048 batch would force a third 256-token pass through the host experts.
    batch_ubatches = 2,
)

SPILL_TUNING = (QWEN4_10GB, QWEN4_PICKED_Q8, QWEN4_4090, QWEN4_ROCM_LONG_CTX, GEMMA_PAIR)
FULL_STEP_TUNING = tuple(row for row in SPILL_TUNING if row.min_kept is not None)
SMALLER_STEP_TUNING = tuple(row for row in SPILL_TUNING if row.skip_ubatches or row.divides)
ADDED_STEP_TUNING = tuple(row for row in SPILL_TUNING if row.add_ubatches)
# Looked up before the context is planned, so these rows cannot ask for a context or a resident share.
PICKED_Q8_TUNING = tuple(row for row in SPILL_TUNING if row.picked_q8)


def matching(
    facts: SpillFacts,
    rows: Sequence[SpillTuning],
    settled: Sequence[SpillTuning] = (),
) -> tuple[SpillTuning, ...]:
    """The rows that describe this load. Ask only for rows the decision can use: a failed probe is not kept."""
    return tuple(row for row in rows if row.matches(facts, settled = row in settled))
