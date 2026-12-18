# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The training ETA times the steps after a session's first one: that step carries the one-time compile."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.training.resume import SessionEta, session_eta_seconds

BACKEND = Path(__file__).resolve().parents[1]


def test_first_step_compile_is_left_out_once_a_second_step_is_logged():
    # Qwen4-35B-A3B GGUF on an RTX 5090: about 400 s to step 1, then about 30 s a step, 60 steps.
    eta = SessionEta()
    assert eta(400.0, 1, 0, 60) == pytest.approx(400.0 * 59)  # nothing better yet
    assert eta(430.0, 2, 0, 60) == pytest.approx(30.0 * 58)
    assert eta(520.0, 5, 0, 60) == pytest.approx(30.0 * 55)
    # The plain session average read 1h 44m here, about 4x too long.
    assert session_eta_seconds(520.0, 5, 0, 60) == pytest.approx(104.0 * 55)


def test_logging_every_n_steps_and_a_resumed_session():
    eta = SessionEta()
    assert eta(None, 10, 0, 100) is None
    eta(300.0, 10, 0, 100)
    assert eta(400.0, 20, 0, 100) == pytest.approx(10.0 * 80)
    assert eta(500.0, 100, 0, 100) is None
    # Resumed at step 900: the first step of the new session anchors again.
    resumed = SessionEta()
    assert resumed(60.0, 900, 900, 1000) is None
    assert resumed(200.0, 901, 900, 1000) == pytest.approx(200.0 * 99)
    assert resumed(210.0, 902, 900, 1000) == pytest.approx(10.0 * 98)


def test_a_reused_object_drops_an_anchor_from_another_session():
    eta = SessionEta()
    eta(400.0, 50, 0, 100)
    # A restarted clock or an earlier step: a new session that was not reset.
    assert eta(100.0, 5, 0, 100) == pytest.approx(session_eta_seconds(100.0, 5, 0, 100))
    assert eta(130.0, 6, 0, 100) == pytest.approx(30.0 * 94)
    eta.reset()
    assert eta(10.0, 7, 0, 100) == pytest.approx(session_eta_seconds(10.0, 7, 0, 100))


@pytest.mark.parametrize(
    "relpath",
    [
        "core/training/trainer.py",
        "core/training/worker.py",
        "core/training/multi_lora_trainer.py",
    ],
)
def test_progress_paths_use_the_steady_eta(relpath):
    tree = ast.parse((BACKEND / relpath).read_text(encoding = "utf-8"))
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "session_eta_seconds" not in called
    assert "SessionEta" in called
