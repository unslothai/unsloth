# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

TOTAL = 64 << 30
AVAILABLE = 48 << 30


def pin_roomy_host(monkeypatch) -> None:
    import unsloth_zoo.block_swap as block_swap

    monkeypatch.setattr(block_swap, "_host_memory", lambda: (TOTAL, AVAILABLE))
    total, free = block_swap._host_free()
    assert total == TOTAL and free > AVAILABLE // 2, (total, free)
