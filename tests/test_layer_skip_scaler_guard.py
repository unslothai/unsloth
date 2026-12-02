# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""float16 GradScaler on a layer-skipping model: an optimizer step whose micro-batches dropped every trainable
layer has no gradient, and GradScaler.step / update assert ("No inf checks were recorded for this optimizer").
The guard records a finite inf check so the step runs like the bfloat16 / float32 one. CPU GradScaler."""

from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import pytest
import torch

HELPER = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_ddp_defaults.py"


def _helper():
    spec = importlib.util.spec_from_file_location("_unsloth_ddp_defaults_scaler", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scaler():
    try:
        return torch.amp.GradScaler("cpu", init_scale = 2.0**8)
    except Exception as e:  # torch without CPU grad scaling
        pytest.skip(f"no CPU GradScaler ({e})")


def _setup(
    layerdrop = 0.5,
    guard = True,
    monkeypatch = None,
):
    torch.manual_seed(0)
    layer = torch.nn.Linear(4, 4)
    optimizer = torch.optim.AdamW(layer.parameters(), lr = 0.1)
    scaler = _scaler()
    config = types.SimpleNamespace(layerdrop = layerdrop)
    trainer = types.SimpleNamespace(
        accelerator = types.SimpleNamespace(scaler = scaler),
        model = types.SimpleNamespace(config = config),
    )
    module = _helper()
    installed = module.install_layer_skip_scaler_guard(trainer) if guard else False
    return module, layer, optimizer, scaler, installed


def _step(
    layer,
    optimizer,
    scaler,
    skip,
    clip = True,
    inf = False,
):
    x = torch.randn(2, 4, requires_grad = True)  # checkpointed inputs require grad
    hidden = x if skip else layer(x)
    loss = hidden.float().pow(2).mean()
    if inf:
        loss = loss * float("inf")
    scaler.scale(loss).backward()
    if clip:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none = True)


@pytest.mark.parametrize("clip", [True, False])
def test_step_with_no_gradient_runs(clip):
    module, layer, optimizer, scaler, installed = _setup()
    assert installed
    before = [p.detach().clone() for p in layer.parameters()]
    scale = scaler.get_scale()
    _step(layer, optimizer, scaler, skip = True, clip = clip)
    assert module.LAYER_SKIP_SCALER_STATS["empty_steps"] == 1
    for p, b in zip(layer.parameters(), before):
        assert torch.equal(p, b)  # nothing to update, like bfloat16 / float32
    assert scaler.get_scale() == scale  # a finite step, not an overflow
    assert not optimizer.state  # AdamW never saw a gradient
    _step(layer, optimizer, scaler, skip = False, clip = clip)  # the next real step trains
    assert any(not torch.equal(p, b) for p, b in zip(layer.parameters(), before))
    assert module.LAYER_SKIP_SCALER_STATS["empty_steps"] == 1


def test_overflow_still_skips_and_backs_off():
    module, layer, optimizer, scaler, _ = _setup()
    before = [p.detach().clone() for p in layer.parameters()]
    scale = scaler.get_scale()
    _step(layer, optimizer, scaler, skip = False, inf = True)
    assert scaler.get_scale() < scale
    for p, b in zip(layer.parameters(), before):
        assert torch.equal(p, b)
    assert module.LAYER_SKIP_SCALER_STATS["empty_steps"] == 0


def test_without_guard_the_step_asserts():
    _, layer, optimizer, scaler, installed = _setup(guard = False)
    assert not installed
    with pytest.raises(AssertionError, match = "No inf checks"):
        _step(layer, optimizer, scaler, skip = True)


def test_kill_switch_and_gate(monkeypatch):
    monkeypatch.setenv("UNSLOTH_LAYER_SKIP_SCALER_GUARD", "0")
    _, layer, optimizer, scaler, installed = _setup()
    assert not installed
    with pytest.raises(AssertionError, match = "No inf checks"):
        _step(layer, optimizer, scaler, skip = True)
    monkeypatch.delenv("UNSLOTH_LAYER_SKIP_SCALER_GUARD")
    assert not _setup(layerdrop = 0.0)[4]  # a model that never skips layers is left alone
    module = _helper()
    no_scaler = types.SimpleNamespace(accelerator = types.SimpleNamespace(scaler = None), model = None)
    assert not module.install_layer_skip_scaler_guard(no_scaler)
