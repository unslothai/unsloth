# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A copy of an INT8 image model on the second card gets the INT8 kernels of that card.

Studio picks them per card number and sets up the cards a load runs on. On two RTX 3060 the second card then needed
2.33 s for work that took 1.26 s with its kernels, and its pictures differed from one card's."""

from __future__ import annotations

import contextlib
import copy

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_int8_gemm as gemm  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402

CARD = torch.device("cuda", 1)


@pytest.fixture
def installed(monkeypatch):
    """build_replica without a second card: the copy stays on the CPU, only the kernel set-up is recorded."""
    calls = []
    monkeypatch.setattr(mg, "_copy_module", lambda module, device: copy.deepcopy(module))
    monkeypatch.setattr(mg, "_device_context", lambda device: contextlib.nullcontext())

    def install(
        transformer,
        logger = None,
        offload_active = False,
        device = None,
        exact = False,
    ):
        calls.append((transformer, device, exact))
        return 1

    monkeypatch.setattr(gemm, "install", install)
    return calls


def _model(**marks):
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
    model[1].__dict__.update(marks)
    return model


@pytest.mark.parametrize("exact", [False, True])
def test_the_copy_is_set_up_for_its_own_card(installed, exact):
    marks = {gemm._REC: ("v2", None, False, None, True)}
    if exact:
        marks[gemm._EXACT] = True
    model = _model(**marks)
    replica = mg.build_replica(model, CARD)
    assert installed == [(replica, CARD, exact)] and replica is not model


def test_nothing_to_set_up(installed):
    mg.build_replica(_model(), CARD)
    mg.build_replica(_model(**{gemm._REC: ("v2", None, False, None, True)}), "cpu")
    assert installed == []


def test_a_failed_set_up_keeps_the_copy(installed, monkeypatch):
    def fails(*args, **kwargs):
        raise RuntimeError("no kernel for this card")

    monkeypatch.setattr(gemm, "install", fails)
    model = _model(**{gemm._REC: ("v2", None, False, None, True)})
    assert mg.build_replica(model, CARD) is not None
