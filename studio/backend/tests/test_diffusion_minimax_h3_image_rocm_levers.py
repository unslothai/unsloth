# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3-Image's own load path sets MIOpen immediate mode on ROCm, as the generic image load does (CPU, ROCm
faked); NVIDIA and CPU loads are untouched and the reported levers do not change."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")

from core.inference import diffusion_minimax_h3_image_speed as S  # noqa: E402
from core.inference import diffusion_speed as speed  # noqa: E402
from core.inference import rocm_bf16  # noqa: E402


@pytest.fixture
def calls(monkeypatch):
    got = {"miopen": 0}

    def fake_miopen(logger):
        got["miopen"] += 1
        return True

    monkeypatch.setattr(speed, "_enable_miopen_immediate", fake_miopen)
    # the CUDA levers need a real card: only the ROCm addition is under test here
    monkeypatch.setattr(S, "_install", lambda *a, **k: ["attention=sdpa"])
    monkeypatch.delenv(S.SPEED_ENV, raising = False)
    return got


def _fake_gpu(monkeypatch, rocm: bool):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(rocm_bf16, "is_rocm_torch", lambda t: rocm)


def _pipe():
    pipe = types.SimpleNamespace()
    pipe.transformer = torch.nn.Linear(4, 4)
    return pipe


@pytest.mark.parametrize("placement", ["resident", "dit_resident", "stream", "sequential"])
def test_rocm_loads_set_miopen_immediate_on_every_tier(monkeypatch, calls, placement):
    _fake_gpu(monkeypatch, rocm = True)
    levers = S.install_h3_image_speed(_pipe(), types.SimpleNamespace(placement = placement), "cuda")
    assert levers == ("attention=sdpa",)
    assert calls["miopen"] == 1


def test_the_speed_umbrella_keeps_miopen_immediate(monkeypatch, calls):
    """Process-global and set before the generic load's `off` return too: not under UNSLOTH_H3_IMAGE_SPEED."""
    _fake_gpu(monkeypatch, rocm = True)
    monkeypatch.setenv(S.SPEED_ENV, "0")
    S.install_h3_image_speed(_pipe(), types.SimpleNamespace(placement = "resident"), "cuda")
    assert calls["miopen"] == 1


def test_nvidia_and_cpu_loads_are_untouched(monkeypatch, calls):
    _fake_gpu(monkeypatch, rocm = False)
    plan = types.SimpleNamespace(placement = "resident")
    assert S.install_h3_image_speed(_pipe(), plan, "cuda") == ("attention=sdpa",)
    _fake_gpu(monkeypatch, rocm = True)
    assert S.install_h3_image_speed(_pipe(), plan, "cpu") == ("attention=sdpa",)
    assert calls["miopen"] == 0


def test_a_miopen_failure_keeps_the_levers(monkeypatch, calls):
    _fake_gpu(monkeypatch, rocm = True)

    def boom(logger):
        raise RuntimeError("no miopen")

    monkeypatch.setattr(speed, "_enable_miopen_immediate", boom)
    levers = S.install_h3_image_speed(_pipe(), types.SimpleNamespace(placement = "resident"), "cuda")
    assert levers == ("attention=sdpa",)


def test_the_real_switch_honours_the_users_find_mode(monkeypatch):
    """Unpatched: MIOPEN_FIND_MODE set by the user keeps Find (no change on any torch)."""
    monkeypatch.setenv("MIOPEN_FIND_MODE", "NORMAL")
    assert speed._enable_miopen_immediate(None) is False
