# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Muon optim_args Studio adds on its own."""

from typing import Optional

# Measured on 2x T4 DDP, Qwen3-0.6B, 3 repeats: full finetuning 2.342 s -> 2.050 s per step (-12.5%, spread
# <= 0.011 s), same losses and peak memory. LoRA showed no gain (1.222 s vs 1.225 s, spread 0.21 s), so it is left alone.
DISTRIBUTED_NS = "distributed_ns=true"


def muon_ddp_optim_args(
    optim: Optional[str], optim_args: Optional[str], full_finetuning: bool, ddp_ranks: int
) -> Optional[str]:
    """optim_args with Muon's Newton-Schulz split across DDP ranks (Core's distributed_ns) for a plain-Muon full
    finetune on more than one data-parallel rank; else optim_args unchanged. muon_8bit keeps its local step
    (Core ignores distributed_ns with 8-bit momentum), and an explicit distributed_ns is never overridden."""
    if str(optim or "").strip().lower() != "muon" or not full_finetuning or ddp_ranks < 2:
        return optim_args
    items = [i for i in str(optim_args or "").replace(" ", "").split(",") if i]
    if any(i.partition("=")[0] == "distributed_ns" for i in items):
        return optim_args
    return ",".join(items + [DISTRIBUTED_NS])
