# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import math
import os
import sys

import pytest

_BACKEND = os.path.join(os.path.dirname(__file__), "..")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from core.training.training import TrainingBackend


def _make_backend() -> TrainingBackend:
    return TrainingBackend()


def _progress_event(
    step: int,
    loss: float,
    lr: float = 1e-4,
) -> dict:
    return {
        "type": "progress",
        "step": step,
        "loss": loss,
        "learning_rate": lr,
        "epoch": 0.0,
        "total_steps": 100,
    }


class TestNonfiniteLossSoftHandling:
    def test_finite_loss_updates_progress_normally(self):
        b = _make_backend()
        b._handle_event(_progress_event(step = 1, loss = 0.97))
        assert b._progress.loss == pytest.approx(0.97)
        assert b._progress.error is None
        assert b._should_stop is False
        assert getattr(b._progress, "_nonfinite_loss_warned", False) is False

    def test_nan_loss_clears_progress_loss(self):
        b = _make_backend()
        b._handle_event(_progress_event(step = 1, loss = 0.97))
        assert b._progress.loss == pytest.approx(0.97)
        b._handle_event(_progress_event(step = 2, loss = float("nan")))
        assert b._progress.loss is None
        assert b._progress.error is None
        assert b._should_stop is False
        # The flag stops re-logging on every later NaN step.
        assert b._progress._nonfinite_loss_warned is True

    def test_inf_loss_clears_progress_loss(self):
        b = _make_backend()
        b._handle_event(_progress_event(step = 1, loss = float("inf")))
        assert b._progress.loss is None
        assert b._progress.error is None
        assert b._should_stop is False
        assert b._progress._nonfinite_loss_warned is True

    def test_negative_inf_loss_clears_progress_loss(self):
        b = _make_backend()
        b._handle_event(_progress_event(step = 1, loss = float("-inf")))
        assert b._progress.loss is None
        assert b._progress.error is None
        assert b._should_stop is False
        assert b._progress._nonfinite_loss_warned is True

    def test_repeated_nan_only_warns_once(self):
        b = _make_backend()
        b._handle_event(_progress_event(step = 1, loss = 0.97))
        b._handle_event(_progress_event(step = 2, loss = float("nan")))
        assert b._progress._nonfinite_loss_warned is True
        b._handle_event(_progress_event(step = 3, loss = float("nan")))
        b._handle_event(_progress_event(step = 4, loss = float("nan")))
        assert b._progress._nonfinite_loss_warned is True
        assert b._progress.loss is None
        assert b._progress.error is None
        assert b._should_stop is False

    def test_recovery_updates_loss_when_finite_again(self):
        b = _make_backend()
        b._handle_event(_progress_event(step = 1, loss = 0.97))
        b._handle_event(_progress_event(step = 2, loss = float("nan")))
        assert b._progress.loss is None
        b._handle_event(_progress_event(step = 3, loss = 0.85))
        assert b._progress.loss == pytest.approx(0.85)
        assert b._progress._nonfinite_loss_warned is True
