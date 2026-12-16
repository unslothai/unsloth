# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An epoch-sized run learns its step count at train start, so target_captures bounds its snapshots."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

_SRC = Path(__file__).resolve().parents[1] / "unsloth" / "activation_capture.py"
_spec = importlib.util.spec_from_file_location("activation_capture_interval_under_test", _SRC)
ac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ac)

H = 4


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size = H, intermediate_size = H, _name_or_path = "tiny")
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Linear(H, H), torch.nn.Linear(H, H)])

    def forward(self, x):
        for layer in self.model.layers:
            x = layer(x)
        return x


def _callback(tmp_path, **cfg):
    model = _Model()
    config = ac.ActivationCaptureConfig(
        output_dir = str(tmp_path), capture_lora_norms = False, capture_gradients = False, **cfg
    )
    return model, ac.ActivationCaptureCallback(ac.ActivationCapture(model, config))


def _begin(cb, max_steps):
    cb.on_train_begin(None, SimpleNamespace(global_step = 0, max_steps = max_steps), None)


@pytest.mark.parametrize("full_coverage", [True, False])
def test_an_epoch_sized_run_is_sized_at_train_start(tmp_path, full_coverage):
    model, cb = _callback(
        tmp_path, capture_interval = 20, target_captures = 30, full_coverage = full_coverage
    )
    _begin(cb, max_steps = 3000)
    assert cb.capture.config.capture_interval == 100
    model(torch.ones(1, 2, H))
    cb.capture.flush()
    cb.capture.detach()
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["capture_interval"] == 100
    assert len((tmp_path / "activation_log.jsonl").read_text().splitlines()) == 1


def test_an_unknown_step_count_keeps_the_fallback(tmp_path):
    _, cb = _callback(tmp_path, capture_interval = 20, target_captures = 30)
    _begin(cb, max_steps = 0)
    cb.capture.detach()
    assert cb.capture.config.capture_interval == 20


def test_without_a_target_the_interval_is_left_alone(tmp_path):
    _, cb = _callback(tmp_path, capture_interval = 7)
    _begin(cb, max_steps = 3000)
    cb.capture.detach()
    assert cb.capture.config.capture_interval == 7


def test_a_short_run_still_captures_every_step(tmp_path):
    _, cb = _callback(tmp_path, capture_interval = 20, target_captures = 30)
    _begin(cb, max_steps = 12)
    cb.capture.detach()
    assert cb.capture.config.capture_interval == 1
