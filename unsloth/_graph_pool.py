# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Torch counts the memory of recorded CUDA graphs as reserved but, between two replays, not as allocated."""

import sys

__all__ = ["idle_reserved_bytes"]


def idle_reserved_bytes(device, reserved, allocated):
    """Reserved bytes that new tensors can use: not those of the graph pool, which only a replay may touch."""
    graphs = sys.modules.get("unsloth.models._block_compile")
    pool = 0 if graphs is None else graphs.graph_pool_bytes(device)
    return max(reserved - allocated - pool, 0)
