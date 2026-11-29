# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Image request batching recheck: the card a verdict is read for, the configuration it was measured on, and the
seeded-size rule through the engine's OOM backoff and the race."""

from __future__ import annotations

import types

import pytest
import torch

from core.inference import diffusion_batch_quality as quality

G4 = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
L4 = "NVIDIA L4"


def _two_cards(monkeypatch):
    monkeypatch.setattr(quality, "_DEVICE_CLASS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: [G4, L4][int(i)])


def _pipe(devices, execution = None):
    params = [types.SimpleNamespace(device = torch.device(d)) for d in devices]
    return types.SimpleNamespace(
        transformer = types.SimpleNamespace(parameters = lambda: iter(params)),
        _execution_device = execution,
    )


def test_a_host_first_weight_does_not_pick_the_current_card(monkeypatch):
    _two_cards(monkeypatch)
    assert quality.pipe_device_class(_pipe(["cpu", "cuda:1"])) == L4


def test_a_streamed_denoiser_reads_its_execution_device(monkeypatch):
    _two_cards(monkeypatch)
    assert quality.pipe_device_class(_pipe(["cpu", "cpu"], torch.device("cuda:1"))) == L4
    # Nothing on CUDA and no execution device: the current card, as before.
    assert quality.pipe_device_class(_pipe(["cpu"])) == G4
