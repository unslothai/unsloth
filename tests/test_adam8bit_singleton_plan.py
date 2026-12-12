# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A one-weight 8-bit MultiTensorPlan (the embedding step builds one every step) derives each program's
(weight, chunk) from the program id instead of building repeat_interleave tables, which cost a device to
host sync per build; multi-weight plans keep the tables, and the update bits do not change."""

import contextlib

import pytest

torch = pytest.importorskip("torch")
from real_accelerator import has_real_cuda  # noqa: E402

from unsloth.kernels import adam8bit_blockwise as K  # noqa: E402


def _state(p):
    blocks = -(p.numel() // -256)
    signed = torch.linspace(-1, 1, 256, device = p.device)
    return dict(
        step = 0,
        state1 = torch.zeros(p.shape, dtype = torch.uint8, device = p.device),
        state2 = torch.zeros(p.shape, dtype = torch.uint8, device = p.device),
        absmax1 = torch.zeros(blocks, device = p.device),
        absmax2 = torch.zeros(blocks, device = p.device),
        qmap1 = signed,
        qmap2 = signed.abs().sort().values,
    )


def _count_repeats(monkeypatch):
    # Plans enter torch.cuda.device(device); a host plan needs no device context.
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    calls = []
    real = torch.repeat_interleave

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "repeat_interleave", counting)
    return calls


@pytest.mark.parametrize("numel", [0, 1, 1025, 3079, 600_000])
def test_singleton_8bit_plan_builds_no_tables(monkeypatch, numel):
    p = torch.zeros(numel)
    calls = _count_repeats(monkeypatch)
    plan = K.MultiTensorPlan([p], [_state(p)], [0], True)
    assert calls == []
    assert plan.T == 1 and plan.blocks == -(numel // -plan.block)
    assert plan.block_t.dtype == torch.int32 and plan.block_j.dtype == torch.int32


def test_multi_weight_and_32bit_plans_keep_their_tables(monkeypatch):
    ps = [torch.zeros(3079), torch.zeros(1)]
    calls = _count_repeats(monkeypatch)
    plan = K.MultiTensorPlan(ps, [_state(p) for p in ps], [0, 0], True)
    assert len(calls) == 2
    per = [-(p.numel() // -plan.block) for p in ps]
    assert plan.block_t.tolist() == [0] * per[0] + [1] * per[1]
    assert plan.block_j.tolist() == list(range(per[0])) + list(range(per[1]))
    calls.clear()
    st32 = [dict(step = 0, state1 = torch.zeros(3079), state2 = torch.zeros(3079))]
    K.MultiTensorPlan([torch.zeros(3079)], st32, [0], False)
    assert len(calls) == 2


@pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("own", [True, False])
def test_singleton_launch_matches_the_table_launch_bitwise(dtype, own):
    if dtype is torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip(
            reason = "bfloat16 8-bit Adam kernels need sm80+; fp32 / fp16 cover the branch here"
        )
    torch.manual_seed(0)
    p0 = (torch.randn(1001, 129, device = "cuda") * 0.05).to(dtype)
    other0 = (torch.randn(3079, device = "cuda") * 0.05).to(dtype)
    grads = [(torch.randn_like(p0, dtype = torch.float32) * 0.01).to(dtype) for _ in range(3)]
    other_g = (torch.randn_like(other0, dtype = torch.float32) * 0.01).to(dtype)

    def run(with_other):
        p, st = p0.clone(), _state(p0)
        params, states = [p], [st]
        if with_other:
            params.append(other0.clone())
            states.append(_state(other0))
        for k, g in enumerate(grads):
            plan = K.MultiTensorPlan(
                params, [{**s, "step": k} for s in states], [0] * len(params), True
            )
            plan.set_grads([g] + ([other_g] if with_other else []))
            plan.set_seeds([11 + k] * len(params) if dtype is torch.bfloat16 else None)
            plan.launch([(1e-3, 0.9, 0.999, 1e-8, 0.01)], decay_before = True, own = own)
        torch.cuda.synchronize()
        return [p] + [st[n] for n in ("state1", "state2", "absmax1", "absmax2")]

    alone, shared = run(False), run(True)
    for a, b in zip(alone, shared):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))
