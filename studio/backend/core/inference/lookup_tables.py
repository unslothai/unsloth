# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Mapping, Optional

PLE_TABLE_TENSOR = "per_layer_token_embd.weight"
LAZY_READ_TENSORS: dict[str, tuple[str, ...]] = {
    "gemma4": (PLE_TABLE_TENSOR,),
    "qwen4exp": (PLE_TABLE_TENSOR,),
    "deepseek41": (PLE_TABLE_TENSOR,),
}
LAZY_READ_AUTO_MIN_BYTES = 4 * 1024**3
# Builds with this marker keep these archs' table on the host whatever -ot says.
HOST_FORCED_TABLE_ARCHS = frozenset({"deepseek41"})
HOST_FORCED_TABLE_MARKER = b"must stay in host memory; ignoring placement on"
PER_LAYER_EMBD_PREFIX = "per_layer_token_embd"


def is_per_layer_embedding(name: str) -> bool:
    return str(name).startswith(PER_LAYER_EMBD_PREFIX)


def lazy_read_bytes(
    architecture: Optional[str],
    tensor_bytes: Mapping[str, int],
    mode: str = "auto",
) -> int:
    if mode not in ("auto", "on", "on-direct"):
        return 0
    names = LAZY_READ_TENSORS.get(architecture or "", ())
    return sum(
        int(size)
        for name, size in tensor_bytes.items()
        if name in names and (mode in ("on", "on-direct") or int(size) > LAZY_READ_AUTO_MIN_BYTES)
    )
