# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Muon optim_args Studio adds on its own."""

from typing import Optional

DISTRIBUTED_NS = "distributed_ns=true"


def muon_ddp_optim_args(
    optim: Optional[str], optim_args: Optional[str], full_finetuning: bool, ddp_ranks: int
) -> Optional[str]:
    """Adds distributed_ns=true for a plain-Muon full finetune on 2+ DDP ranks (LoRA measured no gain).
    muon_8bit is skipped (Core ignores distributed_ns with 8-bit momentum); an explicit distributed_ns wins."""
    if str(optim or "").strip().lower() != "muon" or not full_finetuning or ddp_ranks < 2:
        return optim_args
    items = [i for i in str(optim_args or "").replace(" ", "").split(",") if i]
    if any(i.partition("=")[0] == "distributed_ns" for i in items):
        return optim_args
    return ",".join(items + [DISTRIBUTED_NS])
