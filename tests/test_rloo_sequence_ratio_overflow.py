# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""RLOO's sequence ratio exp(sum of token log-ratios) must not overflow into NaN loss or gradients."""

from __future__ import annotations

import ast
import os
import textwrap
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
import unsloth  # noqa: F401,E402
from unsloth.models.rl_replacements import RL_FUNCTIONS  # noqa: E402

rloo = pytest.importorskip("trl.trainer.rloo_trainer")

EPS_LOW, EPS_HIGH = 0.2, 0.28


def _ppo_lines(source):
    lines = textwrap.dedent(source).splitlines()
    start = next(
        n for n, line in enumerate(lines) if line.strip() == "log_ratio = logps - old_logps"
    )
    end = next(
        n for n, line in enumerate(lines) if line.strip() == "loss = per_sequence_loss.mean()"
    )
    return textwrap.dedent("\n".join(lines[start : end + 1]))


def _trl_source():
    # Importing unsloth may swap RLOOTrainer for the generated class: read TRL's own file.
    text = open(rloo.__file__, encoding = "utf-8").read()
    cls = next(
        n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "RLOOTrainer"
    )
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_compute_loss")
    return "\n".join(text.split("\n")[fn.lineno - 1 : fn.end_lineno]) + "\n"


def _rewritten():
    source = _trl_source()
    if "log_ratio = logps - old_logps" not in source or "per_sequence_loss" not in source:
        pytest.skip("this TRL's RLOO has no sequence-level PPO loss")
    for edit in RL_FUNCTIONS["rloo_trainer"]:
        source = edit("_compute_loss", source)
    return _ppo_lines(source)


def _run(code, log_ratio, advantages, dtype):
    logps = torch.zeros(len(log_ratio), dtype = dtype, requires_grad = True)
    scope = {
        "torch": torch,
        "self": SimpleNamespace(epsilon_low = EPS_LOW, epsilon_high = EPS_HIGH),
        "logps": logps,
        "old_logps": -torch.tensor(log_ratio, dtype = dtype),
        "inputs": {"advantages": torch.tensor(advantages, dtype = dtype)},
    }
    exec(code, scope)
    scope["loss"].backward()
    return scope["loss"].detach(), logps.grad


def _reference(log_ratio, advantages):
    lr = torch.tensor(log_ratio, dtype = torch.float64, requires_grad = True)
    a = torch.tensor(advantages, dtype = torch.float64)
    r = torch.exp(lr)
    loss = (-torch.min(r * a, torch.clamp(r, 1 - EPS_LOW, 1 + EPS_HIGH) * a)).mean()
    loss.backward()
    return loss.detach(), lr.grad


ORDINARY = [-30.0, -5.0, -0.5, -0.1, 0.0, 0.05, 0.2, 0.3, 1.0, 5.0, 30.0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ordinary_ratios_match_trl_and_float64(dtype):
    code = _rewritten()
    stock = _ppo_lines(_trl_source())
    for adv in (-1.0, -0.3, 0.0, 0.4, 1.0):
        lr = ORDINARY
        a = [adv] * len(lr)
        got_loss, got_grad = _run(code, lr, a, dtype)
        trl_loss, trl_grad = _run(stock, lr, a, dtype)
        ref_loss, ref_grad = _reference(lr, a)
        torch.testing.assert_close(got_loss, trl_loss, rtol = 0, atol = 0)
        torch.testing.assert_close(got_grad, trl_grad, rtol = 0, atol = 0)
        # d loss / d logps == d loss / d log_ratio.
        torch.testing.assert_close(got_loss.double(), ref_loss, rtol = 1e-6, atol = 0)
        torch.testing.assert_close(got_grad.double(), ref_grad, rtol = 1e-6, atol = 1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("big", [89.0, 119.0, 1000.0])
def test_overflowing_ratio_stays_finite(dtype, big):
    code = _rewritten()
    # One normal row next to one row whose sequence log-ratio overflows exp in float32.
    for adv in (1.0, 0.0, -1.0):
        loss, grad = _run(code, [0.1, big], [0.5, adv], dtype)
        assert torch.isfinite(loss), (big, adv, loss)
        assert torch.isfinite(grad).all(), (big, adv, grad)
        ref_loss, ref_grad = _reference([0.1], [0.5])
        # The normal row's gradient is untouched by its neighbour.
        torch.testing.assert_close(grad[0].double(), ref_grad[0] / 2, rtol = 1e-2, atol = 0)
        assert grad[1].item() == 0.0
        if adv > 0:
            # TRL's min picks the clipped constant for this row: -(1 + eps_high) * A.
            expected = (ref_loss.item() - (1 + EPS_HIGH) * adv) / 2
            assert abs(loss.item() - expected) <= 1e-2 * abs(expected)
        elif adv == 0:
            assert abs(loss.item() - ref_loss.item() / 2) <= 1e-2 * abs(ref_loss.item())
