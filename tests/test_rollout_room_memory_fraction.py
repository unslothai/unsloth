# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

f8t = pytest.importorskip("unsloth.models.float8_training")

GiB = 1 << 30


def _cuda(monkeypatch, *, free, total, allocated, fraction):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free, total))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: allocated)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: allocated)
    monkeypatch.setattr(
        torch.cuda, "get_per_process_memory_fraction", lambda device = None: fraction, raising = False
    )


def _base():
    base = torch.nn.Linear(16, 16, bias = False)
    base.__dict__["_unsloth_fp8_lora"] = types.SimpleNamespace(device = torch.device("cuda", 0))
    return base


def test_rollout_room_respects_the_process_memory_fraction(monkeypatch):
    # The 10 GiB cap leaves 6 GiB free, too little after 3 GiB of masters.
    _cuda(monkeypatch, free = 20 * GiB, total = 24 * GiB, allocated = 4 * GiB, fraction = 10 / 24)
    assert f8t._rollout_room_for_codes([_base()], lambda m: 3 * GiB) is False


def test_uncapped_process_keeps_the_card_wide_check(monkeypatch):
    _cuda(monkeypatch, free = 20 * GiB, total = 24 * GiB, allocated = 4 * GiB, fraction = 1.0)
    assert f8t._rollout_room_for_codes([_base()], lambda m: 3 * GiB) is True
    _cuda(monkeypatch, free = 6 * GiB, total = 24 * GiB, allocated = 4 * GiB, fraction = 1.0)
    assert f8t._rollout_room_for_codes([_base()], lambda m: 3 * GiB) is False
