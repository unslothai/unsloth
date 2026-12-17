# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""load_in_8bit's automatic int8 base loads the 16-bit model first: the fit check must see the
torch.cuda.set_per_process_memory_fraction budget (Studio's VRAM budget), not card-wide free memory."""

import pytest
import torch

onthefly_quant = pytest.importorskip("unsloth.models.onthefly_quant")

GiB = 1 << 30


def _cuda(monkeypatch, *, free, total, allocated, fraction):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free, total))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: allocated)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: allocated)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda device = None: fraction, raising = False
    )


def test_16bit_first_load_respects_the_process_memory_fraction(monkeypatch):
    monkeypatch.setattr(
        onthefly_quant, "_checkpoint_16bit_bytes", lambda arguments, extra: 12 * GiB
    )
    # 24 GiB card, 20 GiB free card-wide, but this process may only use 10 GiB (1 GiB already allocated).
    _cuda(monkeypatch, free = 20 * GiB, total = 24 * GiB, allocated = 1 * GiB, fraction = 10 / 24)
    reason = onthefly_quant._int8_auto_memory_reason({}, {}, device = 0)
    assert reason is not None and "(9.0 GB)" in reason, reason


def test_uncapped_process_keeps_the_card_wide_check(monkeypatch):
    monkeypatch.setattr(
        onthefly_quant, "_checkpoint_16bit_bytes", lambda arguments, extra: 12 * GiB
    )
    _cuda(monkeypatch, free = 20 * GiB, total = 24 * GiB, allocated = 1 * GiB, fraction = 1.0)
    assert onthefly_quant._int8_auto_memory_reason({}, {}, device = 0) is None
    _cuda(monkeypatch, free = 14 * GiB, total = 24 * GiB, allocated = 1 * GiB, fraction = 1.0)
    assert "(14.0 GB)" in onthefly_quant._int8_auto_memory_reason({}, {}, device = 0)
