# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Size host RAM as a roomy machine's for tests whose subject is not the host's free memory.

unsloth_zoo budgets host RAM from the free memory it reads now, less a system reserve (``block_swap._host_free``):
four GiB or 15 % of the host, plus headroom on an 8 to 24 GiB host (unsloth_zoo #3545). A 16 GiB CI runner under
four pytest workers often has less free than that, so its "free after the reserve" reads as 0 and merged QAT-LoRA
refuses host masters and the disk tier takes every offloaded layer, whatever the test set out to check. Tests that
are about the host budget set it themselves (``_host_room``, ``host_offload_budget_bytes``,
``UNSLOTH_OFFLOAD_HOST_LIMIT``), which this pin leaves in force.
"""

TOTAL = 64 << 30
AVAILABLE = 48 << 30


def pin_roomy_host(monkeypatch) -> None:
    import unsloth_zoo.block_swap as block_swap

    monkeypatch.setattr(block_swap, "_host_memory", lambda: (TOTAL, AVAILABLE))
    total, free = block_swap._host_free()
    # A zoo that stops reading host RAM through _host_memory would leave the runner's own RAM in charge: fail here.
    assert total == TOTAL and free > AVAILABLE // 2, (total, free)
