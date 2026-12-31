# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``video._measured_floor_mib`` of the released models: measuring one imports diffusers, which takes seconds."""

from __future__ import annotations

from typing import Any, Optional

# configs_digest -> dtype -> MiB of (pipeline in full size, pipeline, GGUF). Another commit's configs are measured.
_FLOORS: dict[str, dict[str, tuple[int, int, int]]] = {
    # cosmos3-edge
    "e4dad966caea5fba9891901d79f5429120b8e6b4d3d49958c12096df4a1027fb": {
        "bfloat16": (2778, 2003, 1344),
        "float32": (5557, 2688, 2688),
    },
    # cosmos3-nano
    "f321b2917bce3d50d071b179aa0130c44835b51251b0dee78c9f7c6c1e37c786": {
        "bfloat16": (6359, 4337, 3999),
        "float32": (12719, 7999, 5906),
    },
    # hunyuanvideo-1.5
    "062a55956df92b6363eadba098984ab0201796e6f6492a1d47941d775f62d5c2": {
        "bfloat16": (3443, 3443, 2404),
        "float16": (3443, 3443, 2404),
    },
    # hunyuanvideo-1.5-720p
    "c8869abbbb6b1ec5322f703d5aa6d249db161391cee809be6233ac9801a8badb": {
        "bfloat16": (3443, 3443, 2404),
        "float16": (3443, 3443, 2404),
    },
    # ltx-2
    "c0354db2d1078a8eee1fc8c2a51a39585cc77e39ca24483ae4a3190c75a9574d": {
        "bfloat16": (3239, 1642, 1376),
        "float32": (6478, 2753, 2486),
    },
    # ltx-2.5
    "c85a51860ee3066438b95823116802ba00f7f400f30549742c1650e74cce9397": {
        "bfloat16": (3168, 1451, 1165),
        "float32": (6337, 2330, 2044),
    },
    # wan2.1-t2v-1.3b
    "1cfa97f351d5b2fc73a61cc6e91fabfc1d3424661d921cf218dfd7a4d7a7278d": {
        "bfloat16": (2487, 2003, 2003),
        "float16": (2487, 2003, 2003),
    },
    # wan2.1-t2v-14b
    "c690fe28ccfd6e4e07f3ed5cb7a0e13d7f1712baa8c1df10c618b01c3a210a4e": {
        "bfloat16": (2487, 2487, 2487),
        "float16": (2487, 2487, 2487),
    },
    # wan2.2-t2v-a14b
    "e792725170ceade034f8d3973c35d4c57347aafb1be2730ac4c7f45f24ef5861": {
        "bfloat16": (2487, 2487, 2487),
        "float16": (2487, 2487, 2487),
    },
    # wan2.2-ti2v-5b
    "4d6a975d360a1c5047341796aedc4770fc79b2100b70b76042a3ea7b6f478c74": {
        "bfloat16": (4691, 2688, 2688),
        "float16": (4691, 2688, 2688),
    },
}


def stored_floor_mib(configs: str, *, kind: str, dtype: Any, dense: bool) -> Optional[int]:
    floors = _FLOORS.get(configs, {}).get(str(dtype).removeprefix("torch."))
    return floors and floors[2 if kind != "pipeline" else 0 if dense else 1]
