# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Server distillation with a trainable 16-bit head scores the K support ids of a row in one vocabulary pass
(unsloth_zoo fused_linear_logprobs score_ids), not one pass per id. No TRL needed."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
import unsloth  # noqa: F401,E402

fused_linear = pytest.importorskip("unsloth_zoo.fused_losses.fused_linear")
from unsloth.models import _server_distillation as usd  # noqa: E402

H, V = 16, 48


def _dense(h, w, b, ids, temperature, multiply, divide, softcap):
    z = h @ w.t() + b
    if multiply:
        z = z * multiply
    if divide:
        z = z / divide
    if softcap:
        z = softcap * torch.tanh(z / softcap)
    lp = torch.log_softmax(z / temperature, dim = -1)
    valid = (ids >= 0) & (ids < V)
    out = lp.gather(-1, torch.where(valid, ids, 0))
    return torch.where(valid, out, torch.zeros_like(out))


def _case(
    K,
    B = 3,
    T = 7,
    seed = 0,
):
    gen = torch.Generator().manual_seed(seed)
    d = torch.float64
    h = torch.randn(B, T, H, generator = gen, dtype = d)
    w = torch.randn(V, H, generator = gen, dtype = d) / 2
    b = torch.randn(V, generator = gen, dtype = d) * 3
    ids = torch.randint(0, V, (B, T, K), generator = gen)
    ids[..., -1] = ids[..., 0]  # repeated id
    ids[0, 2, -1] = -1  # pad
    ids[1, 1, 0] = V + 3  # out of range
    return h, w, b, ids


def _score(h, w, b, ids, transform, multi, monkeypatch):
    temperature, multiply, divide, softcap = transform
    monkeypatch.setenv("UNSLOTH_SERVER_DISTILLATION_MULTI_SCORE", multi)
    head = torch.nn.Linear(H, V, dtype = torch.bfloat16)
    head.weight.data = w.to(torch.bfloat16)
    head.bias.data = b.to(torch.bfloat16)
    hh = h.to(torch.bfloat16).requires_grad_(True)
    t = type("T", (), {})()
    t.temperature = temperature
    out = usd._student_support_logps(t, (None, head, (multiply, divide, softcap)), hh, ids)
    return out, hh, head, t


@pytest.mark.parametrize("K", [2, 8, 32])
@pytest.mark.parametrize("transform", [(1.0, 0.0, 0.0, 0.0), (0.7, 0.0, 4.0, 2.5)])
def test_trainable_half_head_one_pass_matches_oracle_and_per_id(monkeypatch, K, transform):
    if not usd._kernel_takes_score_ids():
        pytest.skip(
            reason = "installed unsloth_zoo predates fused_linear_logprobs score_ids (unslothai/unsloth-zoo#3192)"
        )
    h, w, b, ids = _case(K)
    upstream = torch.randn(
        ids.shape, generator = torch.Generator().manual_seed(5), dtype = torch.float64
    )
    ref_h, ref_w, ref_b = (x.clone().requires_grad_(True) for x in (h, w, b))
    ref = _dense(ref_h, ref_w, ref_b, ids, *transform)
    (ref * upstream).sum().backward()
    res = {}
    for multi in ("1", "0"):
        n0 = fused_linear.CALLS.get("score_logprobs", 0)
        out, hh, head, t = _score(h, w, b, ids, transform, multi, monkeypatch)
        (out.double() * upstream).sum().backward()
        res[multi] = (
            out,
            hh.grad,
            head.weight.grad,
            head.bias.grad,
            t.__dict__,
            fused_linear.CALLS.get("score_logprobs", 0) - n0,
        )
    B, T = ids.shape[:2]
    # Engagement: one kernel row per position (not per id), one multi-target op call.
    assert res["1"][4]["_unsloth_server_distillation_kernel_rows"] == B * T
    assert res["1"][4]["_unsloth_server_distillation_multi_score_calls"] == 1 and res["1"][5] == 1
    assert res["0"][4]["_unsloth_server_distillation_kernel_rows"] == B * T * K and res["0"][5] == 0

    def err(a, r):
        return ((a.double() - r).abs().max() / r.abs().max()).item()

    def nerr(a, r):
        return ((a.double() - r).norm() / r.norm()).item()

    for i, r in enumerate((ref, ref_h.grad, ref_w.grad, ref_b.grad)):
        e1, e0 = err(res["1"][i], r), err(res["0"][i], r)
        n1, n0 = nerr(res["1"][i], r), nerr(res["0"][i], r)
        print("K", K, "out", i, "max", e1, e0, "norm", n1, n0)
        assert e1 < 3e-2, (i, e1, e0)
        # bf16 noise: the worst element may differ by a few ulps either way; as a whole the one pass is no further
        # from the float64 oracle than K bf16 passes.
        assert e1 <= 3.0 * e0 + 1e-3, (i, e1, e0)
        assert n1 <= 1.25 * n0 + 1e-4, (i, n1, n0)


def test_frozen_or_float32_head_keeps_its_route(monkeypatch):
    h, w, b, ids = _case(8)
    head = torch.nn.Linear(H, V, dtype = torch.bfloat16).requires_grad_(False)
    t = type("T", (), {})()
    t.temperature = 1.0
    usd._student_support_logps(t, (None, head, (0.0, 0.0, 0.0)), h.to(torch.bfloat16), ids)
    assert "_unsloth_server_distillation_multi_score_calls" not in t.__dict__
    head = torch.nn.Linear(H, V, dtype = torch.float32)
    t = type("T", (), {})()
    t.temperature = 1.0
    usd._student_support_logps(t, (None, head, (0.0, 0.0, 0.0)), h.float(), ids)
    assert "_unsloth_server_distillation_multi_score_calls" not in t.__dict__
