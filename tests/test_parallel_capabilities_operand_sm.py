# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The capability a parallel plan is gated on is the model's card, not whichever card is current."""

import os
import types

import torch

import unsloth.parallel_capabilities as PC


def test_imports_this_tree():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(PC.__file__).startswith(here)


def _mixed_host(monkeypatch):
    # Current card 0 is a T4 (sm75); card 1 an H100 (sm90).
    def capability(device = None):
        index = torch.cuda.current_device() if device is None else torch.device(device).index
        return (9, 0) if index == 1 else (7, 5)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(torch.version, "cuda", "13.0", raising = False)


class _Model:
    def __init__(self, *devices):
        self._params = [types.SimpleNamespace(device = torch.device(d)) for d in devices]

    def parameters(self):
        return iter(self._params)


def test_sm_reads_the_models_card(monkeypatch):
    _mixed_host(monkeypatch)
    assert PC._sm(_Model("cpu", "cuda:1")) == 9
    assert PC.query_from(model = _Model("cuda:1")).sm == 9


def test_sm_falls_back_to_the_current_card(monkeypatch):
    _mixed_host(monkeypatch)
    assert PC._sm() == 7
    assert PC._sm(_Model("cpu", "meta")) == 7
