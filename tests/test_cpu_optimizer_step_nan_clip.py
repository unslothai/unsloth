# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A NaN gradient norm gives a NaN clip coefficient, which torch's clip_grad_norm_ (the Trainer's GPU route)
multiplies into every gradient. The CPU optimizer step must do the same on its gradient accumulation path (a
Python min(1.0, nan) is 1.0) and its 4-bit moment path (which ignores the 1 / coef scale), not apply a full
unclipped step to the weights whose own gradients are finite."""

import math
import os
import sys
import threading

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_cpu_offload_q8_blockwise_load import _load_step  # noqa: E402

NAN = float("nan")


def _hp():
    return dict(kind = "adamw", lr = 1e-2, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0)


def _torch_reference():
    # Trainer's GPU route: one weight's gradient is NaN, the other's finite.
    bad = torch.nn.Parameter(torch.zeros(8))
    good = torch.nn.Parameter(torch.zeros(8))
    bad.grad = torch.full((8,), NAN)
    good.grad = torch.full((8,), 2.0)
    norm = torch.nn.utils.clip_grad_norm_([bad, good], 1.0)
    return norm, good.grad


def test_accumulated_clip_coefficient_keeps_nan():
    _, m = _load_step()
    norm, good = _torch_reference()
    assert math.isnan(float(norm)) and bool(good.isnan().all())

    w = object.__new__(m.CpuOptimizerStep)
    w.max_grad_norm = 1.0
    w._acc_cur_sq, w._acc_seen = {}, 0.0
    w._acc_prev_total, w._acc_prev_seen, w._acc_prev_sq = 4.0, 0.0, {}
    coef = w._acc_policy("bad", NAN)
    # The GA = 1 in-backward path's coefficient, for comparison.
    in_backward = float(w._coef(torch.tensor(NAN), 1.0))
    assert math.isnan(in_backward)
    assert math.isnan(
        coef
    ), f"accumulated clip coefficient {coef} for a NaN norm (in-backward path: {in_backward})"
    # Finite norms are unchanged: clipped below the limit, 1.0 at or under it.
    w._acc_cur_sq, w._acc_seen = {}, 0.0
    assert w._acc_policy("a", 16.0) == pytest.approx(1.0 / (4.0 + 1e-6), rel = 1e-12)
    w._acc_cur_sq, w._acc_seen = {}, 0.0
    assert w._acc_policy("a", 0.25) == 1.0


class _Engine:
    def __init__(self):
        self.slots, self.stepped = {}, []
        self.device = torch.device("cpu")

    def wait_all(self):
        pass

    def step_accumulated_async(self, p, hp, coef):
        self.stepped.append(coef)


def test_flush_accumulated_scales_small_gradients_by_nan():
    _, m = _load_step()
    _, reference = _torch_reference()
    small = torch.nn.Parameter(torch.zeros(8))
    small.grad = torch.full((8,), 2.0)
    w = object.__new__(m.CpuOptimizerStep)
    w.engine, w.owned = _Engine(), {}
    w.optimizer = torch.optim.AdamW([small])
    w._dispatched, w._acc_cur_sq = set(), {}
    w._acc_seen = NAN  # an owned weight's accumulated gradient was NaN
    w.steps = 0
    norm = w._flush_accumulated(1.0, True)
    assert math.isnan(float(norm))
    nan_count = int(small.grad.isnan().sum())
    assert nan_count == 8, (
        f"{nan_count} / 8 elements of a GPU weight's gradient are NaN after a NaN-norm clip "
        f"(torch clip_grad_norm_: {int(reference.isnan().sum())} / 8); first element {float(small.grad[0])}"
    )


def _q4_engine(m):
    e = object.__new__(m.CpuStepEngine)
    e.slots, e._cond, e._error = {}, threading.Condition(), None
    e.seed, e.updates = 0, 0
    return e


def _q4_slot(m, shape):
    s = m._Slot()
    s.master = torch.ones(shape, dtype = torch.bfloat16)
    s.exp_avg, s.exp_avg_sq = m._new_moments(shape, m.Q4)
    s.step = torch.zeros((), dtype = torch.float32)
    s.index = 0
    return s


def test_4bit_step_applies_a_nan_coefficient():
    _, m = _load_step()
    shape = (4, 128)
    torch.manual_seed(0)
    grad = torch.randn(shape, dtype = torch.bfloat16)

    engine = _q4_engine(m)
    s = _q4_slot(m, shape)
    assert isinstance(s.exp_avg, m._Q4)
    engine._step_grad(s, grad.clone(), _hp(), NAN, None)
    # Reference: the same step with the NaN coefficient multiplied in first (what clip_grad_norm_ hands AdamW).
    ref_engine = _q4_engine(m)
    ref = _q4_slot(m, shape)
    ref_engine._step_grad(ref, grad.clone().mul_(NAN), _hp(), None, None)
    got, want = int(s.master.isnan().sum()), int(ref.master.isnan().sum())
    assert got == want, (
        f"NaN coefficient: {got} / {s.master.numel()} NaN master elements, NaN gradient: {want}; "
        f"master[0, 0] {float(s.master[0, 0])} vs {float(ref.master[0, 0])}"
    )
    assert torch.equal(s.master.isnan(), ref.master.isnan())
    assert engine.q4_updates == 1


@pytest.mark.parametrize("c", [1.0, 0.5, 0.0])
def test_4bit_step_finite_coefficients_unchanged(c):
    # 1.0 leaves the gradient, 0.5 is applied by _q4_step, 0.0 by _step_grad (1 / c would overflow).
    _, m = _load_step()
    shape = (4, 128)
    torch.manual_seed(0)
    grad = torch.randn(shape, dtype = torch.bfloat16)
    engine, s = _q4_engine(m), _q4_slot(m, shape)
    engine._step_grad(s, grad.clone(), _hp(), c, None)
    ref_engine, ref = _q4_engine(m), _q4_slot(m, shape)
    ref_engine._step_grad(ref, grad.clone().mul_(c), _hp(), None, None)
    assert torch.equal(s.master, ref.master), float(
        (s.master.float() - ref.master.float()).abs().max()
    )
