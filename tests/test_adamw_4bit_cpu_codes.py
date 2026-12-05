# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""adamw_4bit_unsloth on CPU: the level codes come from a log2 estimate plus exact comparisons and a per-row
searchsorted instead of 15 full-size compares. They must equal the compare loops bit for bit."""

import pytest
import torch

from unsloth.optimizers import adamw_4bit as A


def _sr_loop(s, n, lv):
    k = torch.zeros(s.shape, dtype = torch.int64)
    for c in range(1, 16):
        k += (s >= n * lv[c]).to(torch.int64)
    return torch.where(n > 0, k, torch.zeros_like(k))


def _nf4_loop(r, rmax, mids):
    c = torch.zeros(r.shape, dtype = torch.int64)
    for k in range(15):
        c += (r > rmax * mids[k]).to(torch.int64)
    return c


def _levels(s, n, lv):
    return torch.where(n > 0, A._sr_level(s, n, lv), torch.zeros(s.shape, dtype = torch.int64))


def test_v_level_equals_the_compare_loop_on_level_boundaries():
    lv = A._table()[32:48]
    g = torch.Generator().manual_seed(0)
    N = 300_000
    n = torch.exp2(torch.empty(N).uniform_(-100, 100, generator = g))
    exact = n * lv[torch.randint(0, 16, (N,), generator = g)]
    up = torch.nextafter(exact, torch.tensor(float("inf")))
    down = torch.nextafter(exact, torch.tensor(0.0))
    wide = n * torch.exp2(torch.empty(N).uniform_(-20, 4, generator = g))
    for s in (exact, up, down, wide, torch.zeros(N)):
        assert torch.equal(_levels(s, n, lv), _sr_loop(s, n, lv))


def test_v_level_zero_s_keeps_the_fast_path(monkeypatch):
    lv = A._table()[32:48]
    s = torch.rand(4096).sqrt_()
    s[::3] = 0.0  # zero-grad rows
    n = s.view(-1, 128).amax(1).repeat_interleave(128)
    want = _sr_loop(s, n, lv)
    monkeypatch.setattr(A, "_sr_code_loop", lambda *a: pytest.fail("fell back to the loop"))
    assert torch.equal(_levels(s, n, lv), want)


def test_v_level_subnormal_products():
    lv = A._table()[32:48]
    ulp = 2.0**-149
    n = (torch.arange(1, 400).float() * ulp).repeat_interleave(400)
    s = (torch.arange(0, 400).float() * ulp).repeat(399)
    assert torch.equal(_levels(s, n, lv), _sr_loop(s, n, lv))


@pytest.mark.parametrize("n_value", [0.0, 1e-38, 1.0, float("inf"), float("nan")])
@pytest.mark.parametrize("s_value", [0.0, 1e-45, 1.0, 3e38, float("inf"), float("nan")])
def test_v_level_edge_values(n_value, s_value):
    lv = A._table()[32:48]
    n = torch.full((5,), n_value)
    s = torch.full((5,), s_value)
    assert torch.equal(_levels(s, n, lv), _sr_loop(s, n, lv))


def test_m_code_equals_the_compare_loop_with_ties_and_zero_rows():
    mids = A._table()[16:31]
    g = torch.Generator().manual_seed(1)
    r = torch.randn(5000, A.BLOCK, generator = g)
    rmax = r.abs().amax(1)
    r[::5, 3] = rmax[::5] * mids[4]  # exactly on a bound
    r[::7, 9] = torch.nextafter(rmax[::7] * mids[10], torch.tensor(float("inf")))
    r[2] = 0.0
    rmax[2] = 0.0
    assert torch.equal(A._nf4_code(r, rmax[:, None], mids), _nf4_loop(r, rmax[:, None], mids))
    rmax[4] = float("nan")  # a non-finite block keeps the loop
    assert torch.equal(A._nf4_code(r, rmax[:, None], mids), _nf4_loop(r, rmax[:, None], mids))


def test_level_codes_compile_as_one_graph_and_match_the_loops():
    # The CPU fast paths read tensor values (range / finite checks); a compiled call keeps the compare loops' one
    # graph instead of a graph break per chunk.
    lv, mids = A._table()[32:48], A._table()[16:31]
    g = torch.Generator().manual_seed(2)
    r = torch.randn(64, A.BLOCK, generator = g)
    rmax = r.abs().amax(1)[:, None]
    s = torch.rand(64 * A.BLOCK, generator = g)
    n = s.view(-1, A.BLOCK).amax(1).repeat_interleave(A.BLOCK)

    def codes(s, n, r, rmax):
        return A._sr_level(s, n, lv), A._nf4_code(r, rmax, mids)

    torch._dynamo.reset()
    try:
        explain = torch._dynamo.explain(codes)(s, n, r, rmax)
        got = torch.compile(codes, fullgraph = True, backend = "eager")(s, n, r, rmax)
    finally:
        torch._dynamo.reset()
    assert explain.graph_break_count == 0, explain.break_reasons
    assert torch.equal(torch.where(n > 0, got[0], torch.zeros_like(got[0])), _sr_loop(s, n, lv))
    assert torch.equal(got[1], _nf4_loop(r, rmax, mids))


def _native_available():
    try:
        from unsloth_zoo.cpu import stochastic_rounding_native as native
    except Exception:
        return False
    return hasattr(native, "native_adamw4bit_step") and native.native_sr_available()


@pytest.mark.skipif(not _native_available(), reason = "unsloth_zoo native CPU step not built here")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_step_uses_the_native_step_and_matches_the_torch_path(monkeypatch, dtype):
    """torch's vectorized sqrt is not always correctly rounded (AVX-512); unsloth_zoo tests bit equality."""
    torch.manual_seed(0)
    w0 = torch.randn(256, 512).to(dtype)
    out = {}
    for arm in ("native", "torch"):
        monkeypatch.setenv("UNSLOTH_CPU_ADAMW4BIT_NATIVE", "1" if arm == "native" else "0")
        p = torch.nn.Parameter(w0.clone())
        opt = A.AdamW4bit([p], lr = 1e-3)
        for t in range(4):
            torch.manual_seed(10 + t)
            p.grad = (torch.randn(256, 512) * 1e-3).to(dtype)
            opt.step()
        out[arm] = (p.detach().float(), opt.native_cpu_calls)
    assert out["native"][1] == 4 and out["torch"][1] == 0
    diff = (out["native"][0] - out["torch"][0]).abs()
    # A 1-ulp sqrt difference can move a level code at a boundary: rare, and less than one lr step.
    assert float(diff.max()) < 1e-3
    assert float((diff > 0).float().mean()) < 0.02
