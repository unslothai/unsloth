# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_CPU_OPTIMIZER_STEP=1 resumed from a run that used optim = "adamw_8bit" (or torchao's 8-bit AdamW): the
large weights lost their moments in silence (step kept, moments zero) and the first step failed with
KeyError: 'exp_avg' on the small ones. CPU: the engine's host slots without its CUDA worker."""

import copy
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_cpu_offload_q8_blockwise_load import _engine, _load_step, _saved_8bit, _slot  # noqa: E402

WRAPPED = "__bnb_optimizer_quant_state__"
BIG, EMBED, NORM = (37, 300), (64, 128), (32,)


def _step(m, params, owned, dtype):
    """CpuOptimizerStep around torch AdamW with the host slots only."""
    step = object.__new__(m.CpuOptimizerStep)
    step.optimizer = torch.optim.AdamW(params, lr = 1e-3)
    step.owned = {id(p): p for p in owned}
    step.engine = engine = _engine(m, dtype)
    engine.slots = {id(p): _slot(m, tuple(p.shape), dtype) for p in owned}
    engine.slot = lambda p: engine.slots[id(p)]
    engine.wait_all = lambda *a: None
    engine.resync_master = lambda p: None
    step._group = lambda p: step.optimizer.param_groups[0]
    return step


def _load(m, state, dtype):
    params = [torch.nn.Parameter(torch.randn(s, dtype = torch.bfloat16)) for s in (BIG, EMBED, NORM)]
    step = _step(m, params, params[:2], dtype)
    groups = copy.deepcopy(step.optimizer.state_dict()["param_groups"])
    step._load(step.optimizer.load_state_dict, {"state": state, "param_groups": groups})
    return step, params


def _moments(m, step, p):
    s = step.engine.slots[id(p)]
    if isinstance(s.exp_avg, tuple):
        return [
            m._q8_values(*x, signed).view(p.shape)
            for x, signed in ((s.exp_avg, True), (s.exp_avg_sq, False))
        ]
    return [s.exp_avg, s.exp_avg_sq]


@pytest.mark.parametrize("target", ["q8", "float32"])
@pytest.mark.parametrize("nested", [True, False])
def test_bitsandbytes_moments_survive(nested, target):
    A, m = _load_step()
    codes = _saved_8bit(A, BIG)
    codes.pop("step")
    dense = [(torch.randn(s), torch.rand(s)) for s in (EMBED, NORM)]
    entries = [codes, *({"state1": a.clone(), "state2": b.clone()} for a, b in dense)]
    # bitsandbytes >= 0.48 nests each entry; its step is a Python int.
    state = {i: {"step": 7, **({WRAPPED: e} if nested else e)} for i, e in enumerate(entries)}
    step, params = _load(m, state, m.Q8 if target == "q8" else torch.float32)

    want = m._q8_blockwise_dense(dict(codes), torch.Size(BIG))
    tolerance = dict(rtol = 0.0, atol = 0.05 if target == "q8" else 0.0)
    for p, moments in (
        (params[0], (want["exp_avg"], want["exp_avg_sq"])),
        (params[1], dense[0]),
    ):
        assert float(step.engine.slots[id(p)].step) == 7
        for got, expected in zip(_moments(m, step, p), moments):
            assert expected.abs().max() > 0
            torch.testing.assert_close(got.float(), expected.float(), **tolerance)

    params[2].grad = torch.ones_like(params[2])
    step.optimizer.step()  # the weight torch's AdamW still steps
    s = step.optimizer.state[params[2]]
    assert float(s["step"]) == 8
    torch.testing.assert_close(s["exp_avg"].float(), dense[1][0] * 0.9 + 0.1, rtol = 0, atol = 0.02)


def test_torchao_moments_survive():
    low_bit = pytest.importorskip("torchao.optim")
    A, m = _load_step()
    params = [torch.nn.Parameter(torch.randn(s)) for s in (BIG, EMBED, NORM)]
    saved = low_bit.AdamW8bit(params, lr = 1e-3)
    for p in params:
        p.grad = torch.randn_like(p)
    try:
        saved.step()
    except Exception as e:
        pytest.skip(f"torchao's AdamW8bit does not step on CPU here: {e}")
    state = saved.state_dict()["state"]
    want = [state[i]["exp_avg"].dequantize() for i in (0, 1)]
    step, params = _load(m, state, torch.float32)
    for p, expected in zip(params, want):
        torch.testing.assert_close(_moments(m, step, p)[0].float(), expected.float().view(p.shape))


def test_own_and_torch_entries_load_as_before():
    A, m = _load_step()
    dense = [(torch.randn(s), torch.rand(s)) for s in (BIG, EMBED, NORM)]
    state = {
        i: {"step": torch.tensor(3.0), "exp_avg": a, "exp_avg_sq": b}
        for i, (a, b) in enumerate(dense)
    }
    step, params = _load(m, state, torch.float32)
    for p, (a, b) in zip(params[:2], dense):
        got = _moments(m, step, p)
        assert torch.equal(got[0], a) and torch.equal(got[1], b)
